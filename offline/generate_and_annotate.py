import argparse
import gc
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from sps.config import load_config, model_config, output_dir
from sps.io import read_json, read_jsonl, write_json, write_jsonl
from sps.judge import CandidateJudge


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/sps.yaml")
    p.add_argument("--model", required=True)
    p.add_argument("--annotate-only", action="store_true", help="Reuse saved deduplicated candidates")
    return p.parse_args()


def generate_candidates(cfg, mc, root):
    import torch
    from vllm import LLM

    from sps.dedup import CandidateDeduplicator, load_thresholds
    from sps.modeling import vllm_sampling_params

    prefixes = read_jsonl(root / "uncertain_prefixes.jsonl")
    llm = LLM(
        model=mc["name"],
        dtype=mc["dtype"],
        tensor_parallel_size=int(mc["tensor_parallel_size"]),
        trust_remote_code=True,
    )
    c = cfg["candidate"]
    g = cfg["generation"]
    prompts = [r["full_prefix"] for r in prefixes]
    params = vllm_sampling_params(
        llm.get_tokenizer(), prompts, mc, int(c["max_new_tokens"]),
        n=int(c["num_candidates"]),
        temperature=float(c["temperature"]),
        top_p=float(g["top_p"]),
        top_k=int(g["top_k"]),
        stop=[cfg["runtime"]["step_delimiter"]],
        seed=int(cfg["runtime"]["seed"]),
    )
    generated = llm.generate(prompts, params)
    raw_by_prefix = [
        (prefix, [o.text for o in result.outputs])
        for prefix, result in zip(prefixes, generated, strict=True)
    ]
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    dc = cfg["dedup"]
    if bool(dc["enabled"]):
        thresholds = load_thresholds(dc["thresholds_path"])
        deduplicator = CandidateDeduplicator(
            dc["embedding_model"],
            thresholds["lexical_threshold"],
            thresholds["semantic_threshold"],
            int(dc["batch_size"]),
        )
    else:
        thresholds = None
        deduplicator = None
    candidate_rows = []
    before_total = 0
    for prefix, raw in raw_by_prefix:
        before_total += len(raw)
        unique = (
            deduplicator.deduplicate(raw) if deduplicator is not None
            else [text.strip() for text in raw if text.strip()]
        )
        for candidate_index, text in enumerate(unique):
            candidate_rows.append({
                "prefix_id": prefix["prefix_id"],
                "candidate_index": candidate_index,
                "problem": prefix["problem"],
                "rendered_prompt": prefix["rendered_prompt"],
                "reasoning_prefix": prefix["reasoning_prefix"],
                "full_prefix": prefix["full_prefix"],
                "boundary_entropy": prefix["boundary_entropy"],
                "candidate_step": text,
                "raw_candidate_count": len(raw),
                "deduplicated_candidate_count": len(unique),
            })
    if deduplicator is not None:
        del deduplicator
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return candidate_rows, {
        "num_uncertain_prefixes": len(prefixes),
        "num_candidates_before_dedup": before_total,
        "dedup_thresholds": thresholds,
    }


def annotate_candidates(rows, judge, judge_cfg, root):
    positions_by_prefix = defaultdict(list)
    for pos, row in enumerate(rows):
        positions_by_prefix[row["prefix_id"]].append(pos)
    group_positions = []
    groups = []
    for prefix_id, positions in positions_by_prefix.items():
        positions.sort(key=lambda pos: rows[pos]["candidate_index"])
        candidates = [rows[pos] for pos in positions]
        problem = candidates[0]["problem"]
        prefix = candidates[0]["reasoning_prefix"]
        if any((row["problem"], row["reasoning_prefix"]) != (problem, prefix) for row in candidates):
            raise ValueError(f"Inconsistent problem or reasoning prefix for prefix_id {prefix_id}")
        if [row["candidate_index"] for row in candidates] != list(range(len(candidates))):
            raise ValueError(f"Missing or duplicate candidate_index for prefix_id {prefix_id}")
        group_positions.append(positions)
        groups.append((problem, prefix, [row["candidate_step"] for row in candidates]))
    if not groups:
        return [], 0
    if judge_cfg.get("mode") == "batch":
        judged = judge.annotate_batch(groups, root / "judge_batches")
    else:
        with ThreadPoolExecutor(max_workers=int(judge_cfg.get("workers", 12))) as pool:
            judged = list(pool.map(lambda group: judge.annotate(*group), groups))
    annotations = list(rows)
    for positions, labels in zip(group_positions, judged, strict=True):
        for pos, label in zip(positions, labels, strict=True):
            annotations[pos] = {**rows[pos], **label}
    return annotations, len(groups)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    mc = model_config(cfg, args.model)
    root = output_dir(cfg, args.model)
    judge_cfg = cfg["judge"]
    judge_mode = judge_cfg.get("mode", "realtime")
    if judge_mode not in {"batch", "realtime"}:
        raise ValueError(f"Unknown judge mode: {judge_mode!r}")
    candidates_path = root / "candidate_steps_deduplicated.jsonl"
    generation_summary_path = root / "candidate_generation_summary.json"
    if args.annotate_only:
        candidate_rows = read_jsonl(candidates_path)
        # Earlier runs wrote their generation counts in the annotation summary.
        summary_path = generation_summary_path
        if not summary_path.exists():
            summary_path = root / "annotation_summary.json"
        generation_summary = read_json(summary_path)
    else:
        candidate_rows, generation_summary = generate_candidates(cfg, mc, root)
        write_jsonl(candidates_path, candidate_rows)
        write_json(generation_summary_path, generation_summary)
    judge_model = str(judge_cfg.get("model", "gpt-5.6"))
    reasoning_effort = str(judge_cfg.get("reasoning_effort", "medium"))
    judge = CandidateJudge(judge_model, reasoning_effort) if candidate_rows else None
    annotations, num_groups = annotate_candidates(candidate_rows, judge, judge_cfg, root)
    write_jsonl(root / "candidate_annotations.jsonl", annotations)
    write_json(root / "annotation_summary.json", {
        "judge_model": judge_model,
        "judge_mode": judge_mode,
        "reasoning_effort": reasoning_effort,
        "num_uncertain_prefixes": generation_summary["num_uncertain_prefixes"],
        "num_candidates_before_dedup": generation_summary["num_candidates_before_dedup"],
        "num_candidates_after_dedup": len(candidate_rows),
        "num_annotated_candidates": len(annotations),
        "num_judge_groups": num_groups,
        "dedup_thresholds": generation_summary["dedup_thresholds"],
        "label_counts": {
            label: sum(1 for r in annotations if r["label"] == label)
            for label in ("positive", "neutral", "negative")
        },
    })


if __name__ == "__main__":
    main()
