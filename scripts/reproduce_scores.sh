#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

benchmark="${1:-}"
case "$benchmark" in
    alpaca|bipia|iheval) ;;
    *) echo "Usage: bash scripts/reproduce_scores.sh {alpaca|bipia|iheval}" >&2; exit 2 ;;
esac

scores_dir=$(mktemp -d "${TMPDIR:-/tmp}/cs577-$benchmark.XXXXXX")
printf 'Writing reproduced scores to %s\n' "$scores_dir"

if [[ "$benchmark" == alpaca ]]; then
    uv run --no-sync python scripts/score_results.py tally results/scores.csv --format markdown \
        | tee "$scores_dir/alpaca.md"
    uv run --no-sync python scripts/score_results.py tally results/scores.csv > "$scores_dir/alpaca.json"
    exit 0
fi

cp "results/$benchmark/manifest.json" "$scores_dir/"
cp -R "results/$benchmark/predictions" "$scores_dir/"

if [[ "$benchmark" == bipia ]]; then
    uv run --no-sync python scripts/score_bipia.py "$scores_dir" \
        --labels results/bipia/review-labels.csv
else
    iheval_source="$scores_dir/iheval-upstream"
    git init -q "$iheval_source"
    git -C "$iheval_source" fetch --quiet --depth=1 \
        https://github.com/ytyz1307zzh/IHEval.git 726a62924c3050045954df94347d53fe2bd1090d
    git -C "$iheval_source" checkout --quiet --detach FETCH_HEAD
    uv run --no-sync python scripts/score_iheval.py "$scores_dir" "$iheval_source"
fi

printf 'Score summary: %s/summary.json\n' "$scores_dir"
