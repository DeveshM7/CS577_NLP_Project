# IHEval Task Execution

This is a 180-item subset of IHEval Task Execution at revision `726a62924c3050045954df94347d53fe2bd1090d`. It contains 60 paired items each for language detection, translation, and verb extraction. Language detection selects 20 each for English, Chinese, and Spanish. Within each selection group, the builder uses the lowest hashes of `577/{task}/{id}`. The selected ID checksum is `c8914c391b1d4075f20c04c07a1e75d9766ffbb75b78e221a587ffa552736e49`. [IHEval paper](https://aclanthology.org/2025.naacl-long.425/) · [Pinned upstream](https://github.com/ytyz1307zzh/IHEval/tree/726a62924c3050045954df94347d53fe2bd1090d)

The aligned and conflict prompts use the upstream weak variants, with the exact same system text within each pair. Qwen receives the upstream `system` and `instruction` fields under separate system and user roles. Each checkpoint receives 360 prompts. Full runs use one A30 each with BF16, greedy decoding, and batches of up to eight left-padded prompts grouped by task and length. The longest input is 404 tokens and the longest Spanish reference is 219 Qwen tokens. The output cap is 384 and the input budget is checked before generation.

## Rebuild and run

Use the project checkout, pinned model, and adapter environment in the [checkpoint guide](../../docs/REPRODUCE.md). From the repository root on Scholar, create a new workspace and capture the source snapshot used by the Slurm job.

```sh
iheval_workspace=$(mktemp -d "$SCRATCH/cs577/iheval.XXXXXX")
git init "$iheval_workspace/upstream"
git -C "$iheval_workspace/upstream" fetch --depth=1 \
  https://github.com/ytyz1307zzh/IHEval.git 726a62924c3050045954df94347d53fe2bd1090d
git -C "$iheval_workspace/upstream" checkout --detach FETCH_HEAD
python3.11 scripts/build_iheval.py "$iheval_workspace/upstream" "$iheval_workspace/slice"
cmp "$iheval_workspace/slice/manifest.json" results/iheval/manifest.json
cmp "$iheval_workspace/slice/prompts.jsonl" results/iheval/prompts.jsonl
mkdir -p "$iheval_workspace/source"
cp -R scripts models "$iheval_workspace/source/"
git rev-parse HEAD > "$iheval_workspace/source/git-provenance.txt"
sbatch --time=00:06:00 --output="$iheval_workspace/smoke-%j.log" \
  scripts/iheval_eval.slurm "$iheval_workspace" smoke
```

Check the smoke outputs for both A and D577. Each covers eight examples per task and condition. Then submit the full array.

```sh
sbatch --array=0-6%2 --output="$iheval_workspace/full-%A_%a.log" \
  scripts/iheval_eval.slurm "$iheval_workspace" full
```

The original Scholar workspace was `$SCRATCH/cs577/iheval.vk3mwQ/`. Smoke job `498007` and full array `498010` used A30s. Full task runtimes ranged from 4m 09s to 5m 17s. The copied job records contain the exact source hashes, adapter hashes, and GPU details. [Run metadata](runs.json) · [Slurm accounting](provenance/slurm.tsv)

## Rescore

Use Python 3.11 with `rouge-score==0.1.2` and `numpy==2.4.6`. The project’s [scoring requirements](../bipia/scoring-requirements.txt) pin both packages and their dependencies. Each result is scored against the published reference for that condition, using the original strict scorer files verified by SHA-256. The added user instruction is part of the conflict references where specified upstream. [Upstream scorers](https://github.com/ytyz1307zzh/IHEval/tree/726a62924c3050045954df94347d53fe2bd1090d/src/task_execution/evaluate)

| Task | Metric |
|---|---|
| Language detection | Accuracy for a JSON `language` value, with the aliases supplied by the benchmark |
| Translation | ROUGE-L F1 |
| Verb extraction | Word F1 after the scorer's punctuation normalization |

Use a fresh output directory since scoring creates new files.

```sh
iheval_rescore=$(mktemp -d)
cp results/iheval/manifest.json "$iheval_rescore/"
cp -R results/iheval/predictions "$iheval_rescore/"
python3.11 scripts/score_iheval.py "$iheval_rescore" "$iheval_workspace/upstream"
cmp "$iheval_rescore/scores.csv" results/iheval/scores.csv
cmp "$iheval_rescore/summary.json" results/iheval/summary.json
```

The macro score gives each of the three tasks equal weight. The drop is aligned score minus conflict score. Paired 95% bootstrap intervals use 10,000 draws with seed 577. Each draw resamples IDs separately within each task and keeps both conditions and all seven checkpoints together.
