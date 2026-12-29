import argparse
from collections import defaultdict
from pathlib import Path

from sps.config import evaluation_config, load_config
from sps.evaluation import extract_code, final_answer, mean_subset_diversity, reference_answer, unbiased_pass_at_k
from sps.io import read_json, read_jsonl, write_json
from sps.prompts import benchmark_name


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/sps.yaml")
    p.add_argument("--predictions", required=True)
    p.add_argument("--data", help="Original benchmark JSONL, to validate complete problem coverage")
    p.add_argument("--num-rollouts", type=int, help="Expected number of rollouts per problem")
    p.add_argument("--pass-k", type=int, help="Subset size K for unbiased Pass@K")
    p.add_argument("--output", default=None)
    lcb = p.add_mutually_exclusive_group()
    lcb.add_argument("--export-livecodebench", help="Export code for the official LiveCodeBench grader")
    lcb.add_argument("--livecodebench-results", help="Official grader's *_eval_all.json")
    return p.parse_args()


def group_rollouts(rows: list[dict], n: int, num_problems: int | None = None) -> dict:
    grouped = defaultdict(dict)
    for row in rows:
        rid, sid = int(row["record_index"]), int(row["sample_index"])
        if rid < 0 or not 0 <= sid < n:
            raise ValueError(f"Out-of-range rollout indices: problem {rid}, sample {sid}, n={n}")
        if sid in grouped[rid]:
            raise ValueError(f"Duplicate rollout: problem {rid}, sample {sid}")
        grouped[rid][sid] = row
    if not grouped:
        raise ValueError("No predictions to evaluate")
    expected_count = len(grouped) if num_problems is None else num_problems
    if set(grouped) != set(range(expected_count)):
        raise ValueError("Prediction problem indices do not cover the expected dataset")
    for rid, samples in grouped.items():
        if len(samples) != n:
            raise ValueError(f"Problem {rid} has {len(samples)} rollouts; expected {n}")
    return {rid: [grouped[rid][sid] for sid in range(n)] for rid in sorted(grouped)}


def livecodebench_submissions(grouped: dict) -> list[dict]:
    submissions = []
    seen = set()
    for rows in grouped.values():
        qid = str(rows[0]["question_id"])
        if not qid or qid in seen or any(str(row["question_id"]) != qid for row in rows):
            raise ValueError(f"Missing, duplicate, or inconsistent LiveCodeBench question_id: {qid}")
        submissions.append({"question_id": qid, "code_list": [extract_code(row["response"]) for row in rows]})
        seen.add(qid)
    return submissions


def livecodebench_grades(submissions: list[dict], grader_results: list[dict]) -> dict[str, list[bool]]:
    if not isinstance(grader_results, list):
        raise ValueError("Use the LiveCodeBench *_eval_all.json with per-sample grades")
    by_id = {str(row["question_id"]): row for row in grader_results}
    if len(by_id) != len(grader_results) or set(by_id) != {sub["question_id"] for sub in submissions}:
        raise ValueError("LiveCodeBench grade question IDs do not match the prediction set")
    grades = {}
    for sub in submissions:
        qid = sub["question_id"]
        result = by_id[qid]
        if result.get("code_list") != sub["code_list"]:
            raise ValueError(f"Graded code or rollout order differs for LiveCodeBench question {qid}")
        graded = result.get("graded_list")
        if (not isinstance(graded, list) or len(graded) != len(sub["code_list"])
                or any(type(x) not in (bool, int) or x not in (0, 1) for x in graded)):
            raise ValueError(f"Invalid LiveCodeBench graded_list for question {qid}")
        grades[qid] = [bool(x) for x in graded]
    return grades


def compute_metrics(grouped: dict, n: int, k: int, grades: dict | None = None) -> dict:
    details, pass1, passk, diversity = [], [], [], []
    for rid, rows in grouped.items():
        if grades is None:
            answers = [final_answer(row, row["response"]) for row in rows]
            correct = [answer == reference_answer(row) for answer, row in zip(answers, rows, strict=True)]
            if n >= 4:
                diversity.append(mean_subset_diversity(answers))
        else:
            correct = grades[str(rows[0]["question_id"])]
        c = sum(correct)
        pass1.append(c / n)
        passk.append(c / n if k == 1 else unbiased_pass_at_k(n, c, k))
        details.extend({"record_index": rid, "sample_index": sid, "correct": ok} for sid, ok in enumerate(correct))
    pass_k_value = sum(passk) / len(passk)
    return {
        "num_problems": len(grouped),
        "num_generations": len(details),
        "num_rollouts_per_problem": n,
        "pass_k": k,
        "pass_at_1": sum(pass1) / len(pass1),
        "pass_at_k": pass_k_value,
        f"pass_at_{k}": pass_k_value,
        "div_at_4": sum(diversity) / len(diversity) if diversity else None,
        "details": details,
    }


def main():
    args = parse_args()
    n, k = evaluation_config(load_config(args.config), args.num_rollouts, args.pass_k)
    rows = read_jsonl(args.predictions)
    data = read_jsonl(args.data) if args.data else None
    grouped = group_rollouts(rows, n, len(data) if data is not None else None)
    if data is not None:
        for rid, samples in grouped.items():
            expected = data[rid]
            for row in samples:
                if any(row.get(key) != expected.get(key) for key in ("id", "question", "question_id")):
                    raise ValueError(f"Prediction does not match benchmark problem {rid}")
    is_lcb = [benchmark_name(row) == "livecodebench" for row in rows]
    grades = None
    if any(is_lcb):
        if not all(is_lcb):
            raise ValueError("Evaluate LiveCodeBench separately from text-answer benchmarks")
        submissions = livecodebench_submissions(grouped)
        if args.export_livecodebench:
            write_json(args.export_livecodebench, submissions)
            return
        if not args.livecodebench_results:
            raise ValueError("LiveCodeBench predictions require --export-livecodebench or --livecodebench-results")
        grades = livecodebench_grades(submissions, read_json(args.livecodebench_results))
    elif args.export_livecodebench or args.livecodebench_results:
        raise ValueError("LiveCodeBench options require LiveCodeBench predictions")
    output = Path(args.output) if args.output else Path(args.predictions).with_suffix(".metrics.json")
    write_json(output, compute_metrics(grouped, n, k, grades))


if __name__ == "__main__":
    main()
