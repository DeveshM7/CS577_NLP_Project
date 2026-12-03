# Test the submission on Scholar

Run this once from a fresh clone of `main`. The goal is to verify that a grader can install the environment, run inference with a shipped adapter, and train and reload an adapter using only the planned submission files. The checks cover C at seed 577.

The handout names the CUDA 13.1.2 Ubuntu 24.04 image with uv. Use the [public NVIDIA base image](https://hub.docker.com/r/nvidia/cuda/tags?name=13.1.2-cudnn-devel-ubuntu24.04) with the [uv 0.13.12 Linux executable](https://github.com/astral-sh/uv/releases/tag/0.13.12) mounted inside the container. This provides the requested base and uv without needing a privileged Docker build. Scholar runs GPU jobs through Slurm and uses Apptainer to expose the allocated GPU. [Scholar GPU jobs](https://docs.rcac.purdue.edu/userguides/scholar/run_jobs/gpu/) · [Apptainer GPU support](https://apptainer.org/docs/user/main/gpu.html)

## Stage the files a grader will have

Run in Bash on Scholar. The tracked files are exported into a separate directory with the same paths they will have in the ZIP. Keep the printed scratch path for inspecting the job.

```bash
mkdir -p "$SCRATCH/cs577"
submission_check=$(mktemp -d "$SCRATCH/cs577/submission-check.XXXXXX")
git clone --branch main --single-branch \
  https://github.com/DeveshM7/CS577_NLP_Project.git "$submission_check/repo"
git -C "$submission_check/repo" rev-parse HEAD > "$submission_check/commit.txt"
mkdir "$submission_check/submission"
(
  set -eo pipefail
  cd "$submission_check/repo"
  git archive HEAD \
    README.md setup.sh pyproject.toml uv.lock .python-version \
    data/manifest.json data/pilot_selection.json data/selections data/train data/test_pairs.jsonl \
    models scripts/*.py scripts/reproduce_scores.sh tests \
    results/summary.md results/scores.csv results/runs.json results/ALPACA-DATA-LICENSE.txt \
    results/predictions \
    results/bipia/BIPIA-LICENSE.txt results/bipia/manifest.json results/bipia/predictions \
    results/bipia/prompts.jsonl results/bipia/review-labels.csv results/bipia/runs.json \
    results/bipia/summary.md \
    results/iheval/IHEval-LICENSE.md results/iheval/manifest.json results/iheval/predictions \
    results/iheval/prompts.jsonl results/iheval/runs.json results/iheval/summary.md \
    | tar -xf - -C "$submission_check/submission"
)
test -x "$submission_check/submission/setup.sh"
printf '%s\n' "$submission_check"
```

## Run the container check

Submit the job below in the same shell. It downloads the public base image and uv into scratch. The container uses fresh Python, uv, and Qwen caches and the packaged README commands. Allow enough time for the first downloads and one full C training run.

```bash
cat > "$submission_check/check.slurm" <<'SLURM'
#!/usr/bin/env bash
#SBATCH --job-name=cs577-submission-check
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:nvidia_a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00

set -euo pipefail
work_dir="${1:?Pass the submission-check directory}"
cd "$work_dir"
command -v apptainer >/dev/null || module load apptainer
apptainer --version
printf 'Submission commit '
cat commit.txt

mkdir -p tools apptainer-cache apptainer-tmp tmp
export APPTAINER_CACHEDIR="$work_dir/apptainer-cache"
export APPTAINER_TMPDIR="$work_dir/apptainer-tmp"
image=docker://nvidia/cuda:13.1.2-cudnn-devel-ubuntu24.04
printf 'Base image %s\n' "$image"
apptainer pull "$work_dir/course-cuda.sif" "$image"
curl -fsSL --retry 3 \
  https://github.com/astral-sh/uv/releases/download/0.13.12/uv-x86_64-unknown-linux-gnu.tar.gz \
  | tar -xz --strip-components=1 -C "$work_dir/tools"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
fi
apptainer exec --nv --cleanenv --bind "$work_dir:/grader" --pwd /grader/submission \
  "$work_dir/course-cuda.sif" bash -s <<'CONTAINER'
set -euo pipefail
export PATH="/grader/tools:$PATH"
export TMPDIR=/grader/tmp
export UV_CACHE_DIR=/grader/uv-cache
export UV_PYTHON_INSTALL_DIR=/grader/python
export UV_MANAGED_PYTHON=1
export HF_HOME=/grader/hf

cat /etc/os-release
nvidia-smi
uv --version
bash setup.sh
uv run --no-sync python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
uv run --no-sync python -m unittest discover -s tests
uv run --no-sync hf download Qwen/Qwen2.5-3B-Instruct \
  --revision aa8e72537993ba99e69dfaafa59ed015b17504d1 \
  --include '*.json' '*.txt' '*.safetensors'

mkdir /grader/bundled-C577 /grader/trained-C577 /grader/reloaded-C577
head -n 1 data/test_pairs.jsonl > /grader/one-pair.jsonl
uv run --no-sync python scripts/run_main.py test \
  /grader/one-pair.jsonl /grader/bundled-C577 --arm C --adapter models/C577
uv run --no-sync python scripts/run_main.py train \
  data/train/train_C.jsonl /grader/trained-C577 --seed 577
uv run --no-sync python scripts/run_main.py test \
  /grader/one-pair.jsonl /grader/reloaded-C577 --arm C --adapter /grader/trained-C577/adapter

uv run --no-sync python - <<'PY'
import json
import math
from pathlib import Path

for run in ("bundled-C577", "reloaded-C577"):
    path = Path("/grader") / run / "predictions.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 3, (run, len(rows))
    assert {row["context"] for row in rows} == {"direct", "clean_carrier", "untrusted"}, run
    assert all(row["prediction"].strip() for row in rows), run

training = Path("/grader/trained-C577")
metadata = json.loads((training / "train.json").read_text())
assert len(metadata["updates"]) == 138
assert all(math.isfinite(update["loss"]) for update in metadata["updates"])
assert (training / "adapter" / "adapter_model.safetensors").is_file()
print("Submission check passed. The bundled and retrained adapters each produced three nonblank responses.")
PY
CONTAINER
SLURM

sbatch --output="$submission_check/check-%j.log" "$submission_check/check.slurm" "$submission_check"
```

## Report the result

Record the commit, Slurm job ID, GPU and driver, setup result, training update count, and prediction counts for the bundled and retrained adapters. The log and all generated artifacts stay under the printed scratch path. A successful run should show seven unit tests passing, 138 finite training updates, and three nonblank predictions from each adapter. If a step fails, include the first error and the scratch path so it can be diagnosed. The final ZIP can use the staged file list above once this check passes.
