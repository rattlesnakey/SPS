# 🧭 SPS: State-conditioned Progress-guided Steering

This is the official implementation of **SPS**, a training-free latent steering framework for improving reasoning exploration under limited rollout budgets.

SPS first builds a **state-conditioned Direction Bank** from a small calibration set. During inference, it intervenes only at high-uncertainty reasoning transitions, matches the current reasoning prefix to a state region, samples a progress-guided steering vector from the corresponding Direction Bank, and applies entropy-adaptive steering while generating the next reasoning step.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="SPS overview">
</p>


---

## ⚙️ Setup

We recommend Python 3.10+ and a CUDA environment compatible with the installed PyTorch and vLLM versions. Run the commands below from the repository root.

1. **Create the environment and install dependencies**

   ```bash
   bash scripts/setup.sh
   source .venv/bin/activate
   ```

2. **Set the OpenAI API key for candidate annotation**


   ```bash
   export OPENAI_API_KEY=YOUR_KEY
   ```

3. **Check the default SPS configuration**

   The main hyperparameters are defined in `configs/sps.yaml`.

   ```yaml
   generation:
     temperature: 0.6
     top_p: 0.95
     top_k: 20
     max_new_tokens: 32768

   evaluation:
     num_rollouts: 16
     pass_k: 4

   candidate:
     temperature: 1.2
     num_candidates: 32

   uncertainty:
     entropy_quantile: 0.8

   judge:
     model: gpt-5.6
     reasoning_effort: medium
     mode: batch
   ```

The repository currently supports:

```text
qwen3_1.7b
qwen3_4b
mimo_7b_rl
qwen3_8b
qwen3_14b
```

`mimo_7b_rl` loads `XiaomiMiMo/MiMo-7B-RL`. Substitute this key for `qwen3_4b` in the commands below to build and evaluate its own Direction Bank. MiMo uses its checkpoint's native reasoning/chat template; the generation limit is capped at the checkpoint's 32,768-token context window, including the prompt.

---

## 📦 Data Preparation

### Calibration data

The offline SPS pipeline uses **DAPO-Math-17K** as the calibration source. The preparation script downloads the dataset automatically and randomly samples 200 prompts according to the default configuration.

```bash
python -m offline.prepare_calibration \
    --config configs/sps.yaml \
    --model qwen3_4b
```

The sampled prompts and generated calibration trajectories are saved under:

```text
outputs/qwen3_4b/
```

### Evaluation data
```text
data/
├── math500.jsonl
├── Minerva-Math-272.jsonl
├── olym.jsonl
├── aime24.jsonl
├── aime25.jsonl
├── hmmt25.jsonl
├── gpqa_diamond.jsonl
├── livecodebench_release_v5_2024_08_01.jsonl
└── strategyqa.jsonl
```

A mathematical benchmark record follows the format:

```json
{"data_source": "AIME25", "question": "Find ...", "ref_answer": "70"}
```

Cross-domain records may contain additional fields such as `starter_code`, answer choices, executable tests, or supplied facts. Benchmark-specific generation prompts are implemented in `sps/prompts.py`, with the exact prompt templates collected in `prompts/templates.md`.

---

## 🏗️ Offline Direction Bank Construction

The offline stage consists of three main parts: calibration and uncertainty extraction, candidate generation and annotation, and Direction Bank construction.

### 🔹 Calibration Rollouts and Uncertain Prefixes

Run:

```bash
python -m offline.prepare_calibration \
    --config configs/sps.yaml \
    --model qwen3_4b
```

For each sampled calibration prompt, SPS generates a reasoning trajectory in thinking mode and splits it into reasoning steps using `\n\n`. At every reasoning-step boundary, the script computes next-token entropy for the first token of the next step. The 80th percentile of the calibration entropy distribution is used as the **Uncertainty Gate**, and prefixes above this threshold are retained for candidate generation.

Outputs:

```text
outputs/qwen3_4b/calibration_prompts.jsonl
outputs/qwen3_4b/calibration_rollouts.jsonl
outputs/qwen3_4b/prefix_steps.jsonl
outputs/qwen3_4b/uncertain_prefixes.jsonl
outputs/qwen3_4b/boundary_entropies.npy
outputs/qwen3_4b/uncertainty_gate.json
```

### 🔹 Candidate Generation and Annotation

For each uncertain prefix, SPS samples 32 candidate next steps with proposal temperature 1.2. By default, candidates are deduplicated with ROUGE-L F1 and Qwen3-Embedding-8B cosine similarity. Supply the threshold JSON at `dedup.thresholds_path`, or put manually selected similar pairs at `dedup.manual_pairs_path` as JSONL records with `candidate_a` and `candidate_b` and run `bash scripts/calibrate_dedup.sh`. The release does not include these paper-specific pairs or thresholds; turning deduplication off is for smoke tests, not reproduction.

After deduplication, the judge gets one request per prefix. It assesses validity and local progress, assigns a final label, and returns a top-level JSON array in candidate order, with one object per candidate. See `prompts/templates.md` for the V4 prompt and output format.

Run candidate generation and LLM-as-Judge annotation:

```bash
python -m offline.generate_and_annotate \
    --config configs/sps.yaml \
    --model qwen3_4b
```

The default `judge.mode: batch` submits the grouped requests to the OpenAI Batch API and waits for results before continuing. The completion window is 24 hours. Set `judge.mode: realtime` to send the same grouped requests synchronously, with up to `judge.workers` requests in flight.

To resume an interrupted batch or annotate saved candidates without loading the generation model, add `--annotate-only` to the command above. Local checkpoints in `outputs/<model>/judge_batches/` record the Batch IDs. When retrying a partially failed batch, SPS submits only groups that have no valid result yet. Checkpoints from the old prompt are not reused; reannotate saved candidates and rebuild the Direction Bank before running V4 evaluation.

Outputs:

```text
outputs/qwen3_4b/candidate_steps_deduplicated.jsonl
outputs/qwen3_4b/candidate_generation_summary.json
outputs/qwen3_4b/candidate_annotations.jsonl
outputs/qwen3_4b/annotation_summary.json
```

### 🔹 Prefix-specific Directions and Direction Bank

Run:

```bash
python -m offline.construct_bank \
    --config configs/sps.yaml \
    --model qwen3_4b
```

`candidate_annotations.jsonl` retains all judge labels for auditing. Direction construction skips neutral steps and negative steps with `validity: invalid` before computing each prefix's negative centroid. Negatives marked `valid` or `minor_issue` remain eligible. A prefix needs at least one positive and one retained negative to produce a direction. The bank summary records how many invalid negatives were filtered.

SPS then:

1. clusters prefix states into **state regions**;
2. clusters the associated progress-guided directions within each region;
3. recomputes state centroids and direction centroids in the original hidden-state space;
4. L2-normalizes the direction centroids to obtain the final steering vectors.

PCA is used for clustering assignments. The selected intervention layers are:

```text
Qwen3-1.7B: Layer 20 / 28
Qwen3-4B:   Layer 22 / 36
MiMo-7B-RL: Layer 29 / 36
Qwen3-8B:   Layer 25 / 36
Qwen3-14B:  Layer 32 / 40
```

The region-wise direction-cluster counts are:

```text
Qwen3-1.7B: [6, 6, 4, 6, 4, 8, 6, 8, 4, 6]
Qwen3-4B:   [6, 6, 6, 4, 6, 6, 8, 6]
MiMo-7B-RL: [6, 4, 6, 8, 6, 4, 6, 6]
Qwen3-8B:   [6, 4, 6, 6, 4, 8, 6, 6]
Qwen3-14B:  [6, 6, 4, 6, 8, 4, 6, 6, 4, 8]
```

Outputs:

```text
outputs/qwen3_4b/prefix_directions.npz
outputs/qwen3_4b/state_pca.joblib
outputs/qwen3_4b/state_kmeans.joblib
outputs/qwen3_4b/direction_pca_region_*.joblib
outputs/qwen3_4b/direction_kmeans_region_*.joblib
outputs/qwen3_4b/direction_bank.npz
outputs/qwen3_4b/direction_bank_summary.json
```

To run the complete offline pipeline:

```bash
bash scripts/run_offline.sh qwen3_4b configs/sps.yaml
```

---

## 🧭 Online State-conditioned Steering

Once the Direction Bank is constructed, SPS can be directly applied during generation without any additional model training.
At an intervention, the selected layer adds `alpha_t * ||h_t||_2 * direction` to each hidden state used to generate the next step, starting at the last token of the prefix. Each token uses its own hidden state's L2 norm before the addition.

For a single benchmark:

```bash
bash scripts/run_online.sh \
    qwen3_4b \
    data/aime24.jsonl \
    16 \
    configs/sps.yaml
```

At each reasoning-step boundary, SPS computes the transition entropy and checks the offline-calibrated Uncertainty Gate.


---

## 📈 Evaluation

### 🧮 Mathematical Reasoning

The six mathematical benchmarks use the default step-by-step generation prompt and compare the last `\boxed{}` answer with the reference after whitespace and case normalization.

Run decoding on all nine benchmarks with **16 independent rollouts per problem** (`n=16`) and **K=4** for the main paper setting:

```bash
bash scripts/evaluate_all.sh qwen3_4b configs/sps.yaml
```

For each problem with `c` correct rollouts, Pass@1 is `c/n` and unbiased Pass@K is `1 - C(n-c,K) / C(n,K)`. Div@4 averages the fraction of distinct normalized final answers over all four-rollout subsets; a missing final answer contributes no distinct answer. Each metric is averaged over problems. The script writes metrics for the eight text-answer datasets and exports LiveCodeBench submissions for separate grading. Pass `n` and `K` as the third and fourth arguments to override the defaults (e.g. `64 8` for an independent-rollout scaling run). Do not use the independent-rollout estimator on individual STARS rollouts; V4 treats each jointly steered group as one unit.

To score saved predictions and verify complete coverage of the benchmark:

```bash
python -m online.evaluate --predictions outputs/qwen3_4b/aime24_sps.jsonl \
    --data data/aime24.jsonl
```

Legacy four-rollout prediction files cannot reproduce the main `n=16` setting; regenerate those rollouts. The evaluator rejects missing or duplicate samples rather than silently using a different effective `n`.

### 🌐 Cross-domain Evaluation

The repository also supports:

```text
GPQA-Diamond
StrategyQA
LiveCodeBench
```

GPQA-Diamond and StrategyQA use benchmark-specific JSON answer formats. The bundled LiveCodeBench v5 subset contains 279 questions but no test cases. Grade the exported submission with the [official LiveCodeBench custom evaluator](https://github.com/LiveCodeBench/LiveCodeBench#custom-evaluation) in a separate, isolated environment without credentials or access to your working files. Point it to the copied submission file:

```bash
python -m lcb_runner.runner.custom_evaluator --scenario codegeneration \
    --release_version release_v5 --start_date 2024-08-01 \
    --custom_output_file /path/to/livecodebench_release_v5_2024_08_01_submissions.json
```

Copy back the resulting `*_codegeneration_output_eval_all.json` file, then aggregate its per-rollout grades with the same `n` and `K` used above:

```bash
STEM=livecodebench_release_v5_2024_08_01
python -m online.evaluate --data "data/${STEM}.jsonl" \
    --predictions "outputs/qwen3_4b/${STEM}_sps.jsonl" \
    --livecodebench-results "outputs/qwen3_4b/${STEM}_submissions_codegeneration_output_eval_all.json" \
    --output "outputs/qwen3_4b/${STEM}_metrics.json"
```

LiveCodeBench reports Pass@1 and Pass@K only; `div_at_4` is `null`. To build the Direction Bank, evaluate the text-answer benchmarks, and export LiveCodeBench submissions in one run:

```bash
bash scripts/run_all.sh qwen3_4b configs/sps.yaml
```

---

## 🔬 Additional Analysis

### Automatic Intervention Layer Selection

SPS selects the intervention layer using the linear separability between progress-making and non-progress-making candidate-step representations.

Run:

```bash
bash scripts/run_probe.sh qwen3_4b
```

The probing pipeline samples 2,000 balanced positive/negative candidate steps, uses an 80/20 stratified train/test split, averages token hidden states at normalized layer depths from 10% to 100%, applies PCA with retained variance above 90%, and fits a ridge-regression linear probe. The layer with the highest held-out ROC AUC is selected for steering.

Outputs:

```text
outputs/qwen3_4b/probe_auc.csv
outputs/qwen3_4b/probe_auc.json
```


---

## 📝 Prompt Templates

All prompts used in the experiments are provided in:

```text
prompts/templates.md
sps/prompts.py
```

They include:

- the default generation prompt for the six mathematical benchmarks;
- GPQA-Diamond, StrategyQA, and LiveCodeBench evaluation prompts;
- the complete LLM-as-Judge candidate annotation prompt.

---

## 📁 Repository Structure

```text
SPS/
├── configs/                 # SPS configuration
├── prompts/                 # Prompt templates
├── assets/                  # Framework figure
├── data/                    # Evaluation data and auxiliary files
├── sps/                     # Core SPS implementation
├── offline/                 # Direction Bank construction
├── online/                  # SPS inference and evaluation
├── analysis/                # Probing and annotation analysis
├── scripts/                 # Reproduction scripts
├── outputs/                 # Generated artifacts and predictions
├── requirements.txt
└── README.md
```

---

## 🧡 Acknowledgments

We thank the authors and maintainers of **Qwen3**, **vLLM**, **DAPO-Math-17K**, and the evaluation benchmarks used in this work for making their models, datasets, and tools publicly available.
