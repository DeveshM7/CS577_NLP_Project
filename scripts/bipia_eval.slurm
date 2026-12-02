#!/usr/bin/env bash
#SBATCH --job-name=cs577-bipia
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00

set -euo pipefail
workspace="${SCRATCH:?Scholar scratch is required}/cs577"
export HF_HOME="${HF_HOME:-$workspace/hf}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
env_dir="${UV_PROJECT_ENVIRONMENT:-$workspace/pilot-venv}"
run_root="${1:?Specify the BIPIA workspace}"
mode="${2:?Specify smoke or full}"
case "$mode" in
    smoke) runs=(A D577); flags=(--smoke) ;;
    full) runs=(A B577 B578 C577 C578 D577 D578); runs=("${runs[SLURM_ARRAY_TASK_ID]}"); flags=() ;;
    *) exit 2 ;;
esac
source_dir="$run_root/source"
prompts="$run_root/slice/prompts.jsonl"
for run in "${runs[@]}"; do
    args=()
    if [[ "$run" != A ]]; then
        adapter="$source_dir/models/$run"
        args=(--adapter "$adapter")
    fi
    name="$mode-$run"
    {
        printf 'Slurm job %s\n' "$SLURM_JOB_ID"
        cat "$source_dir/git-provenance.txt"
        sha256sum "$source_dir/scripts/"{bipia_eval.slurm,build_bipia.py,run_bipia.py,run_pilot.py} "$prompts"
        if [[ "$run" != A ]]; then
            sha256sum "$adapter/"{adapter_config.json,adapter_model.safetensors}
        fi
        nvidia-smi
    } > "$run_root/$name.provenance.txt"
    "$env_dir/bin/python" -u "$source_dir/scripts/run_bipia.py" "$prompts" "$run_root/$name" "$run" "${flags[@]}" "${args[@]}"
done
