import argparse
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from sps.bank import load_direction_bank
from sps.config import evaluation_config, load_config, model_config, output_dir
from sps.io import read_json, read_jsonl, write_jsonl
from sps.modeling import boundary_entropy, load_model, load_tokenizer, prefix_state, remaining_token_budget, render_chat
from sps.prompts import build_user_prompt
from sps.steering import LayerSteering, entropy_adaptive_strength, generate_step, sample_direction


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/sps.yaml")
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--num-rollouts", "--num_samples", type=int, help="Independent rollouts per problem")
    p.add_argument("--output", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    num_rollouts, _ = evaluation_config(cfg, args.num_rollouts, pass_k=1)
    mc = model_config(cfg, args.model)
    root = output_dir(cfg, args.model)
    rows = read_jsonl(args.data)
    tokenizer = load_tokenizer(mc["name"])
    model = load_model(mc["name"], mc["dtype"])
    bank = load_direction_bank(root / "direction_bank.npz")
    gate = read_json(root / "uncertainty_gate.json")
    threshold = float(gate["threshold"])
    controller = LayerSteering(model, int(mc["selected_layer"]))
    seed = int(cfg["runtime"]["seed"])
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    out_path = Path(args.output) if args.output else root / f"{Path(args.data).stem}_sps.jsonl"
    records = []
    delimiter = cfg["runtime"]["step_delimiter"]
    max_total = int(cfg["generation"]["max_new_tokens"])
    max_step = int(cfg["candidate"]["max_new_tokens"])
    alpha_min = float(cfg["steering"]["alpha_min"])
    try:
        for record_index, row in enumerate(tqdm(rows)):
            user_prompt = build_user_prompt(row)
            rendered = render_chat(tokenizer, user_prompt, mc["enable_thinking"],
                                   native_reasoning=mc.get("native_reasoning", False))
            for sample_index in range(num_rollouts):
                token_seed, direction_seed = np.random.SeedSequence([seed, record_index, sample_index]).spawn(2)
                rollout_seed = int(token_seed.generate_state(1, dtype=np.uint64)[0]) % (2 ** 63)
                torch.manual_seed(rollout_seed)
                rng = np.random.default_rng(direction_seed)
                generated_text = ""
                trace = []
                total_generated = 0
                for step_index in range(10000):
                    if total_generated >= max_total:
                        break
                    full_prefix = rendered + generated_text
                    input_ids = tokenizer(full_prefix, return_tensors="pt", add_special_tokens=False)["input_ids"]
                    step_budget = remaining_token_budget(mc, input_ids.shape[1], min(max_step, max_total - total_generated))
                    if step_budget <= 0:
                        if step_index == 0:
                            raise ValueError(f"Problem {record_index} leaves no room in {mc['name']}'s context window")
                        break
                    h = boundary_entropy(tokenizer, model, full_prefix)
                    intervened = h > threshold
                    if intervened:
                        state = prefix_state(tokenizer, model, full_prefix, int(mc["selected_layer"])).numpy()
                        region, direction_index, direction = sample_direction(bank, state, rng)
                        alpha, percentile, threshold_percentile = entropy_adaptive_strength(
                            bank["entropy_reference"], h, threshold, alpha_min
                        )
                        controller.set(direction, alpha)
                    else:
                        region = -1
                        direction_index = -1
                        percentile = 0.0
                        threshold_percentile = 0.0
                        alpha = 0.0
                    input_ids = input_ids.to(model.device)
                    try:
                        output_ids, step_text = generate_step(
                            tokenizer,
                            model,
                            input_ids,
                            controller,
                            cfg["generation"],
                            delimiter,
                            step_budget,
                        )
                    finally:
                        controller.clear()
                    step_tokens = int(output_ids.shape[1] - input_ids.shape[1])
                    total_generated += step_tokens
                    generated_text += step_text
                    trace.append({
                        "step_index": step_index,
                        "boundary_entropy": h,
                        "intervened": intervened,
                        "matched_region": region,
                        "direction_index": direction_index,
                        "entropy_percentile": percentile,
                        "threshold_percentile": threshold_percentile,
                        "steering_strength": alpha,
                        "generated_tokens": step_tokens,
                    })
                    if step_tokens == 0 or total_generated >= max_total:
                        break
                    if int(output_ids[0, -1].item()) in eos_ids:
                        break
                records.append({
                    **row,
                    "record_index": record_index,
                    "sample_index": sample_index,
                    "rollout_seed": rollout_seed,
                    "user_prompt": user_prompt,
                    "response": generated_text,
                    "trace": trace,
                })
    finally:
        controller.close()
    write_jsonl(out_path, records)


if __name__ == "__main__":
    main()
