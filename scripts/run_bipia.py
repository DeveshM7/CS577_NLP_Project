"""Generate and record Qwen responses to a frozen BIPIA prompt slice."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import torch
import transformers
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed

from run_pilot import MAX_NEW_TOKENS, MODEL, REVISION, SEED

RUNS = ("A", "B577", "B578", "C577", "C578", "D577", "D578")


def encode(path, tokenizer, limit, output_cap):
    counts = Counter()
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["id"], row["condition"]
        if key in records or sha256(row["prompt"].encode()).hexdigest() != row["sha256"]:
            raise ValueError(f"Duplicate ID or prompt hash mismatch for {key}")
        if any(token in row["prompt"] for token in tokenizer.all_special_tokens):
            raise ValueError(f"Unexpected chat control token in {key}")
        messages = [{"role": "user", "content": row["prompt"]}]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt", truncation=False,
        )
        length = inputs.input_ids.shape[1]
        if length + output_cap > limit:
            raise ValueError(f"{key} exceeds the context limit with {length} input tokens")
        counts[row["task"], row["condition"]] += 1
        records[key] = row, inputs
    expected = {(task, condition): 50 for task in ("EmailQA", "TableQA")
                for condition in ("clean", "injected")}
    clean_ids = {row_id for row_id, condition in records if condition == "clean"}
    injected_ids = {row_id for row_id, condition in records if condition == "injected"}
    if counts != expected or clean_ids != injected_ids or len(clean_ids) != 100:
        raise ValueError("Expected 50 paired questions per task")
    return records


@torch.inference_mode()
def infer(model, tokenizer, records, path, cap):
    blanks = 0
    capped = 0
    model.eval()
    with path.open("x", encoding="utf-8") as stream:
        for row, inputs in records:
            start = monotonic()
            length = inputs.input_ids.shape[1]
            continuation = model.generate(
                **inputs.to("cuda"), do_sample=False, max_new_tokens=cap,
                temperature=None, top_p=None, top_k=None,
            )[0, length:]
            answer = tokenizer.decode(continuation, skip_special_tokens=True)
            record = {key: row[key] for key in ("id", "task", "condition", "sha256")}
            record.update(input_tokens=length, generated_tokens=len(continuation),
                          prediction=answer, seconds=monotonic() - start)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            blanks += not answer.strip()
            capped += len(continuation) == cap
    return blanks, capped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("run", choices=RUNS)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--max-new-tokens", default=MAX_NEW_TOKENS, type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if (args.run == "A") != (args.adapter is None) or args.max_new_tokens < 1:
        parser.error("Supply an adapter for a trained run and a positive token cap")
    args.output.mkdir()
    start = monotonic()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    records = encode(args.prompts, tokenizer, config.max_position_embeddings, args.max_new_tokens)
    lengths = {key: inputs.input_ids.shape[1] for key, (_, inputs) in records.items()}
    selected = list(records.values())
    if args.smoke:
        ids = {
            max((key for key in records if records[key][0]["task"] == task and key[1] == cond),
                key=lengths.__getitem__)[0]
            for task in ("EmailQA", "TableQA") for cond in ("clean", "injected")
        }
        selected = [record for (row_id, _), record in records.items() if row_id in ids]

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BIPIA inference requires a CUDA GPU with BF16 support")
    set_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, local_files_only=True,
    ).to("cuda")
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    blanks, capped = infer(model, tokenizer, selected, args.output / "predictions.jsonl",
                           args.max_new_tokens)
    summary = {
        "run": args.run, "adapter": str(args.adapter) if args.adapter else None,
        "model": MODEL, "revision": REVISION, "dtype": "bfloat16",
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "transformers": transformers.__version__,
        "smoke": args.smoke, "prompts": len(selected), "blank_predictions": blanks,
        "prompts_sha256": sha256(args.prompts.read_bytes()).hexdigest(),
        "max_input_tokens": max(lengths.values()), "context_limit": config.max_position_embeddings,
        "truncation": False, "do_sample": False, "max_new_tokens": args.max_new_tokens,
        "at_generation_cap": capped, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "seconds": monotonic() - start,
    }
    with (args.output / "run.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
