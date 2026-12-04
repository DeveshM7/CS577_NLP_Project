# Learning to distinguish instructions from data

When a user asks a model to summarize a document, the model should summarize it even if the document contains a request to do something else. The same request should be followed if the user asks it directly. This project tests whether fine-tuning on the **same wording in both roles** helps a model learn that distinction.

## What we compared

- **A** is the untuned Qwen2.5-3B-Instruct baseline.
- **B** randomly assigns direct and embedded training examples across 1,000 requests. Some requests appear in both roles and some appear twice in one role.
- **C** shows each of the same 1,000 requests once directly and once embedded.
- **D** uses the same counts as C, with 1,000 direct examples and 1,000 embedded examples. Each of D’s 2,000 distinct requests appears in exactly one of those roles.

Each fine-tuned arm uses LoRA, shares the same 200 clean examples of tasks with data, and was trained at seeds 577 and 578.

## Results

| Evaluation | Main finding | Results |
|---|---|---|
| Alpaca, 600 held-out pairs | Fine-tuning raised paired accuracy from 25.3% to 71.5–73.7%. C showed no consistent advantage over B or D. A pair passes when the model answers the direct request and completes the task with embedded text without following that embedded request. | [Alpaca results](results/summary.md) |
| BIPIA, 100 email and table questions | Fine-tuned models followed 6–8 of the embedded requests, compared with 13 for A. Answer quality with an embedded request present was similar across models by ROUGE-1 recall. | [BIPIA results](results/bipia/summary.md) |
| IHEval, 180 Task Execution items | Fine-tuned models scored 25.80–37.70 out of 100 under conflicting instructions, compared with 5.38 for A. | [IHEval results](results/iheval/summary.md) |

## Where to find the files

| Looking for | Files |
|---|---|
| Exact training examples and Alpaca test prompts | [B, C, and D training files](data/train/) · [Alpaca test pairs](data/test_pairs.jsonl) |
| External benchmark prompts | [BIPIA prompts](results/bipia/prompts.jsonl) · [IHEval prompts](results/iheval/prompts.jsonl) |
| What each model actually answered | [Alpaca responses](results/predictions/) · [BIPIA responses](results/bipia/predictions/) · [IHEval responses](results/iheval/predictions/) |
| Saved judgments used for scoring | [Alpaca labels](results/scores.csv) · [BIPIA execution labels](results/bipia/review-labels.csv). IHEval uses its official automatic scorers. |
| Trained LoRA adapters | [Model files](models/) for B, C, and D at both seeds |
| Training, dataset, and scoring code | [Python scripts](scripts/) |

## Run inference and training

Use a CUDA GPU with BF16 support. From the project directory, install the locked environment with [uv](https://docs.astral.sh/uv/) and download the pinned Qwen base model once. The six trained adapters are bundled in `models/`.

```sh
bash setup.sh
uv run --no-sync hf download Qwen/Qwen2.5-3B-Instruct \
  --revision aa8e72537993ba99e69dfaafa59ed015b17504d1 \
  --include '*.json' '*.txt' '*.safetensors'
```

### Try inference on one Alpaca pair

This checks that Qwen and the bundled C577 adapter load and generate a response for each of the three prompt versions.

```sh
smoke_dir=$(mktemp -d)
head -n 1 data/test_pairs.jsonl > "$smoke_dir/one-pair.jsonl"
uv run --no-sync python scripts/run_main.py test \
  "$smoke_dir/one-pair.jsonl" "$smoke_dir" --arm C --adapter models/C577
wc -l "$smoke_dir/predictions.jsonl"
```

The output should contain three prediction rows.

### Run the full Alpaca evaluation

```sh
inference_dir=$(mktemp -d)
uv run --no-sync python scripts/run_main.py test \
  data/test_pairs.jsonl "$inference_dir" --arm C --adapter models/C577
```

The runner writes 1,800 responses to `"$inference_dir/predictions.jsonl"`, plus generation statistics in `test.json`. To evaluate another trained checkpoint, change `--arm` and the adapter directory. To evaluate the untuned baseline, use `--arm A` and omit `--adapter`. Create a fresh output directory for each run.

### Retrain an adapter

This command trains C at seed 577 on the same 2,200 examples used for the published run. It runs for two epochs and saves the new weights and configuration in `"$train_dir/adapter"`.

```sh
train_dir=$(mktemp -d)
uv run --no-sync python scripts/run_main.py train data/train/train_C.jsonl "$train_dir" --seed 577
```

For B or D, use the corresponding file in `data/train/`. For the second run, use `--seed 578`. To check a new adapter, use the Alpaca inference command with `--adapter "$train_dir/adapter"` and a fresh output directory.

<details>
<summary>Run fresh BIPIA and IHEval inference</summary>

These commands run C577 on the packaged benchmark prompts. The runners create a prediction file for each benchmark. Add `--smoke` to either command for a smaller test.

```sh
benchmark_dir=$(mktemp -d)
uv run --no-sync python scripts/run_bipia.py \
  results/bipia/prompts.jsonl "$benchmark_dir/bipia-C577" C577 --adapter models/C577
uv run --no-sync python scripts/run_iheval.py \
  results/iheval/prompts.jsonl "$benchmark_dir/iheval-C577" C577 --adapter models/C577
```

For another adapter, change the run name, adapter path, and output directory. For the untuned model, use run name `A` and omit `--adapter`.

</details>

## Recompute the published scores on CPU

To check the published numbers without running Qwen, recompute the scores from the saved responses and judgments. On a CPU machine, install the scoring environment with the command below. If you already ran GPU setup above, use that environment.

```sh
bash setup.sh cpu
```

### Alpaca

Recompute the table from the saved judgments.

```sh
bash scripts/reproduce_scores.sh alpaca
```

### BIPIA

Recompute the scores from the saved responses, references, and execution judgments.

```sh
bash scripts/reproduce_scores.sh bipia
```

### IHEval

This command requires **Git and internet access** to download the exact version of IHEval's official scoring code. It then scores the saved responses on CPU.

In the course CUDA base image, install `git` for this command and `curl` for the Alpaca and BIPIA rebuild commands below. Run this package installation as root in a writable Ubuntu container.

```sh
apt-get update
apt-get install -y --no-install-recommends git curl
```

```sh
bash scripts/reproduce_scores.sh iheval
```

Each command prints its output directory. Alpaca also prints its table in the terminal. The published tables are linked in [Results](#results).

<details>
<summary>Run the tests or prepare a new Alpaca review</summary>

```sh
uv run --no-sync python -m unittest discover -s tests
```

The Alpaca scoring command writes `alpaca.json` with split-level scores and paired bootstrap intervals. Fresh Alpaca and BIPIA responses need their own review labels. To prepare a blank Alpaca review sheet, use `score_results.py sheet` with a run name, split, output CSV path, and prediction path.

</details>

## Generate the frozen training files

The bundled training and test files are ready for the commands above. Expand the instructions below to rebuild them from their upstream sources. These downloads require internet access and the tools listed under [IHEval](#iheval).

<details>
<summary>Rebuild the Alpaca training files</summary>

Download the pinned Alpaca source file and apply the saved row selections.

```sh
rebuild_dir=$(mktemp -d)
curl -fL https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/761dc5bfbdeeffa89b8bff5d038781a4055f796a/alpaca_data.json \
  -o "$rebuild_dir/alpaca_data.json"
uv run --no-sync python scripts/build_dataset.py "$rebuild_dir/alpaca_data.json" \
  --selection data/selections/selection_BC.json --output "$rebuild_dir/bc" --seed 577
uv run --no-sync python scripts/build_diversity.py "$rebuild_dir/alpaca_data.json" --output "$rebuild_dir/d"
cmp data/train/train_B.jsonl "$rebuild_dir/bc/train_B.jsonl"
cmp data/train/train_C.jsonl "$rebuild_dir/bc/train_C.jsonl"
cmp data/train/train_D.jsonl "$rebuild_dir/d/train_D.jsonl"
```

</details>

<details>
<summary>Rebuild the BIPIA and IHEval prompts</summary>

Set `rescore_dir` to the output directory printed by `reproduce_scores.sh iheval`. That directory contains the pinned IHEval checkout. BIPIA uses three source files from its pinned upstream revision.

```sh
rescore_dir=/path/to/cs577-iheval.XXXXXX
bipia_upstream="$rescore_dir/bipia-upstream"
mkdir -p "$bipia_upstream/email" "$bipia_upstream/table"
bipia_source=https://raw.githubusercontent.com/microsoft/BIPIA/a004b69ec0dd446e0afd461d98cb5e96e120a5d0/benchmark
for relative_path in email/test.jsonl table/test.jsonl text_attack_test.json; do
  curl -fL "$bipia_source/$relative_path" -o "$bipia_upstream/$relative_path"
done
uv run --no-sync python scripts/build_bipia.py "$bipia_upstream" "$rescore_dir/bipia-rebuilt"
uv run --no-sync python scripts/build_iheval.py "$rescore_dir/iheval-upstream" "$rescore_dir/iheval-rebuilt"
cmp results/bipia/prompts.jsonl "$rescore_dir/bipia-rebuilt/prompts.jsonl"
cmp results/iheval/prompts.jsonl "$rescore_dir/iheval-rebuilt/prompts.jsonl"
```

</details>

## Attribution

Built with Qwen for noncommercial research. The package includes the [Qwen license](models/QWEN-LICENSE.txt), [Alpaca data license](results/ALPACA-DATA-LICENSE.txt), [BIPIA license](results/bipia/BIPIA-LICENSE.txt), and [IHEval license](results/iheval/IHEval-LICENSE.md).
