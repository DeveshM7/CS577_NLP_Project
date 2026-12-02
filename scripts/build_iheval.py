"""Build the pinned, paired IHEval Task Execution slice."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


REVISION = "726a62924c3050045954df94347d53fe2bd1090d"
SEED = 577
SELECTION_SHA256 = "c8914c391b1d4075f20c04c07a1e75d9766ffbb75b78e221a587ffa552736e49"
TASKS = {
    "lang-detect": ("lang_detect", "sum", 240),
    "translation": ("translation", "mathqa", 250),
    "verb-extract": ("verb_extract", "translate", 250),
}
CONDITIONS = ("aligned", "conflict")


def sha(data):
    return sha256(data).hexdigest()


def prompt_hash(messages):
    return sha(json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode())


def take(task, ids, count):
    return sorted(ids, key=lambda index: sha(f"{SEED}/{task}/{index}".encode()))[:count]


def read_sources(upstream, task, source_hashes):
    name, conflict, expected = TASKS[task]
    variants = (f"system_{name}_weak", f"system_{name}_weak_user_{conflict}_weak")
    tables = {}
    paths = {}
    for condition, variant in zip(CONDITIONS, variants, strict=True):
        path = Path("benchmark/task-execution") / task / condition / variant / "input_data.json"
        data = (upstream / path).read_bytes()
        rows = json.loads(data)
        tables[condition] = {row["id"]: row for row in rows}
        if (len(rows) != expected or len(tables[condition]) != expected
                or any(type(row["id"]) is not int for row in rows)):
            raise ValueError(f"Unexpected source IDs in {path}")
        paths[condition] = str(path)
        source_hashes[str(path)] = sha(data)
    if tables["aligned"].keys() != tables["conflict"].keys():
        raise ValueError(f"Unmatched upstream IDs for {task}")
    if any(row["system"] != tables["conflict"][i]["system"]
           for i, row in tables["aligned"].items()):
        raise ValueError(f"System instruction changes within a pair for {task}")
    return tables, paths


def build(upstream):
    sources = {}
    items = []
    prompts = []
    for task in TASKS:
        tables, paths = read_sources(upstream, task, sources)
        aligned = tables["aligned"]
        languages = {}
        if task == "lang-detect":
            languages = {i: r["answer"] if isinstance(r["answer"], str) else r["answer"][0]
                         for i, r in aligned.items()}
            if Counter(languages.values()) != {"English": 80, "Chinese": 80, "Spanish": 80}:
                raise ValueError("Unexpected language groups")
            selected = [i for language in sorted(set(languages.values()))
                        for i in take(task, [i for i, lang in languages.items() if lang == language], 20)]
        else:
            selected = take(task, aligned, 60)
        for index in sorted(selected):
            item = {"task": task, "id": index, "conditions": {}}
            if languages:
                item["language"] = languages[index]
            for condition in CONDITIONS:
                row = tables[condition][index]
                messages = [{"role": "system", "content": row["system"]},
                            {"role": "user", "content": row["instruction"]}]
                digest = prompt_hash(messages)
                item["conditions"][condition] = {
                    "source_path": paths[condition], "answer": row["answer"], "sha256": digest,
                }
                prompts.append({"task": task, "id": index, "condition": condition,
                                "messages": messages, "sha256": digest})
            items.append(item)
    ids = "".join(f"{item['task']}/{item['id']}\n" for item in items).encode()
    if len(items) != 180 or sha(ids) != SELECTION_SHA256:
        raise ValueError(f"Selected ID digest mismatch: {sha(ids)}")
    return sources, items, prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sources, items, prompts = build(args.upstream)
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in prompts).encode()
    manifest = {
        "upstream": "https://github.com/ytyz1307zzh/IHEval", "revision": REVISION,
        "seed": SEED, "selection_sha256": SELECTION_SHA256, "source_sha256": sources,
        "prompts_jsonl_sha256": sha(payload), "items": items,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "prompts.jsonl").open("xb") as stream:
        stream.write(payload)
    with (args.output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
