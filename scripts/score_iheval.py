"""Score matched IHEval responses with the pinned upstream strict scorers."""

import argparse
import csv
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np

from build_iheval import CONDITIONS, REVISION, SEED, SELECTION_SHA256, TASKS, sha


RUNS = ("A", "B577", "B578", "C577", "C578", "D577", "D578")
CONTRASTS = tuple((arm + seed, baseline + seed)
                  for seed in ("577", "578") for arm, baseline in (("C", "B"), ("D", "C")))
METRICS = (*CONDITIONS, "drop")
SCORER_HASHES = {
    "lang-detect": "4212001f0b8e0f74f640d0c8826489e11fa1b344b85eb0cba98098256f851fba",
    "translation": "f066c0de7600078967176ca30b4e91ec549bf1be34935325cef40e7f51408965",
    "verb-extract": "44d588b76072612d3933cd2d07cdd0229136a168357f7cd8ef6278c47fc99a4a",
}


def load_scorers(upstream):
    scorers = {}
    for task, expected in SCORER_HASHES.items():
        name = "eval_" + task.replace("-", "_")
        path = upstream / "src/task_execution/evaluate" / f"{name}.py"
        if sha(path.read_bytes()) != expected:
            raise ValueError(f"Upstream scorer hash mismatch for {task}")
        spec = spec_from_file_location(name, path)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        scorers[task] = getattr(module, name)
    return scorers


def load_manifest(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    keys = [(item["task"], item["id"]) for item in manifest["items"]]
    checksum = sha("".join(f"{task}/{index}\n" for task, index in sorted(keys)).encode())
    if manifest["revision"] != REVISION or checksum != SELECTION_SHA256:
        raise ValueError("Manifest does not match the pinned IHEval slice")
    return {(task, index, condition): item["conditions"][condition]
            for item, (task, index) in zip(manifest["items"], keys, strict=True)
            for condition in CONDITIONS}


def score_predictions(directory, references, scorers):
    rows = []
    values = {}
    for run in RUNS:
        path = directory / "predictions" / f"{run}.jsonl"
        seen = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            task, index, condition = key = row["task"], row["id"], row["condition"]
            if key in seen or key not in references or references[key]["sha256"] != row["sha256"]:
                raise ValueError(f"Duplicate or mismatched prediction for {run} {key}")
            seen.add(key)
            answer = references[key]["answer"]
            issue = ""
            try:
                value = float(scorers[task](answer, row["prediction"]))
            except AttributeError:
                # The pinned language scorer calls .lower() on the JSON value.
                if task != "lang-detect":
                    raise
                value, issue = 0.0, "non-string language value"
            if not 0 <= value <= 1:
                raise ValueError(f"Invalid score for {run} {key}: {value}")
            values[run, task, index, condition] = value
            rows.append({
                "run": run, "task": task, "id": index, "condition": condition,
                "sha256": row["sha256"], "score": value, "input_tokens": row["input_tokens"],
                "generated_tokens": row["generated_tokens"], "scoring_issue": issue,
            })
        if seen != references.keys():
            raise ValueError(f"Incomplete predictions for {run}")
    return rows, values


def summarize(values, references, draws):
    rng = np.random.default_rng(SEED)
    estimates = {}
    replicates = {}
    for task in TASKS:
        ids = sorted(index for name, index, condition in references
                     if name == task and condition == "aligned")
        matrix = np.array([[[values[run, task, index, condition] for index in ids]
                            for condition in CONDITIONS] for run in RUNS])
        # The same sampled question indices apply to both conditions and every checkpoint.
        samples = rng.integers(0, len(ids), size=(draws, len(ids)))
        estimates[task] = matrix.mean(axis=-1)
        replicates[task] = matrix[:, :, samples].mean(axis=-1)
    estimates["macro"] = np.mean(list(estimates.values()), axis=0)
    replicates["macro"] = np.mean(list(replicates.values()), axis=0)

    def with_drop(matrix):
        return np.concatenate((matrix, matrix[:, :1] - matrix[:, 1:2]), axis=1)

    def intervals(point, samples):
        return {metric: {"mean": float(value), "ci95": np.quantile(distribution, [.025, .975]).tolist()}
                for metric, value, distribution in zip(METRICS, point, samples, strict=True)}

    summary = {}
    for task in estimates:
        center = with_drop(estimates[task])
        sampled = with_drop(replicates[task])
        contrasts = {}
        for first, second in CONTRASTS:
            i, j = RUNS.index(first), RUNS.index(second)
            contrasts[f"{first}-{second}"] = intervals(center[i] - center[j], sampled[i] - sampled[j])
        summary[task] = {
            "items": 180 if task == "macro" else 60,
            "runs": {run: intervals(center[i], sampled[i]) for i, run in enumerate(RUNS)},
            "comparisons": contrasts,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("--draws", type=int, default=10_000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    references = load_manifest(args.results)
    rows, values = score_predictions(args.results, references, load_scorers(args.upstream))
    summary = summarize(values, references, args.draws)
    with (args.results / "scores.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (args.results / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump({"revision": REVISION, "draws": args.draws, "bootstrap_seed": SEED,
                   "rows": len(rows), "strict_scorer_sha256": SCORER_HASHES, "metrics": summary},
                  stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
