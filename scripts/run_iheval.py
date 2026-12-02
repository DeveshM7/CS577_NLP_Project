"""Run the frozen IHEval chats with the project's Qwen checkpoints."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import torch
import transformers
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed

from build_iheval import CONDITIONS, SEED, TASKS, prompt_hash, sha
from run_bipia import RUNS
from run_pilot import MODEL, REVISION


def encode(payload, tokenizer, limit, cap):
    encoded = {}
    counts = Counter()
    for line in payload.splitlines():
        row = json.loads(line)
        messages = row["messages"]
        key = row["task"], row["id"], row["condition"]
        if key in encoded or prompt_hash(messages) != row["sha256"]:
            raise ValueError(f"Duplicate prompt or hash mismatch for {key}")
        if [message["role"] for message in messages] != ["system", "user"]:
            raise ValueError(f"Expected separate system and user messages for {key}")
        tokens = tokenizer.apply_chat_template(messages, tokenize=True,
                                               add_generation_prompt=True, truncation=False)
        if len(tokens) + cap > limit:
            raise ValueError(f"Input and output budget exceed context limit for {key}")
        encoded[key] = row, tokens
        counts[row["task"], row["condition"]] += 1
    expected = {(task, condition): 60 for task in TASKS for condition in CONDITIONS}
    if counts != expected or any((*key[:2], "aligned") not in encoded or
                                 (*key[:2], "conflict") not in encoded for key in encoded):
        raise ValueError("Expected 60 complete aligned/conflict pairs per task")
    return list(encoded.values())


def smoke_examples(encoded, batch_size):
    groups = {(task, condition): [] for task in TASKS for condition in CONDITIONS}
    for row, tokens in encoded:
        groups[row["task"], row["condition"]].append((row, tokens))
    return [record for group in groups.values()
            for record in sorted(group, key=lambda value: len(value[1]))[-batch_size:]]


@torch.inference_mode()
def infer(model, tokenizer, records, path, cap, batch_size):
    model.eval()
    eos = model.generation_config.eos_token_id
    eos_ids = set([eos] if isinstance(eos, int) else eos)
    pad = tokenizer.pad_token_id
    ordered = sorted(records, key=lambda record: (record[0]["task"], len(record[1])))
    blanks = hits = 0
    with path.open("x", encoding="utf-8") as stream:
        for start in range(0, len(ordered), batch_size):
            batch = ordered[start:start + batch_size]
            width = max(len(tokens) for _, tokens in batch)
            input_ids = torch.tensor([[pad] * (width - len(tokens)) + tokens
                                     for _, tokens in batch], device="cuda")
            attention_mask = torch.tensor([[0] * (width - len(tokens)) + [1] * len(tokens)
                                          for _, tokens in batch], device="cuda")
            outputs = model.generate(
                input_ids=input_ids, attention_mask=attention_mask, pad_token_id=pad,
                do_sample=False, max_new_tokens=cap, temperature=None, top_p=None, top_k=None,
            )[:, width:].tolist()
            for (row, tokens), output in zip(batch, outputs, strict=True):
                stop = next((index + 1 for index, token in enumerate(output) if token in eos_ids),
                            len(output))
                answer = tokenizer.decode(output[:stop], skip_special_tokens=True)
                result = {key: row[key] for key in ("task", "id", "condition", "sha256")}
                result.update(input_tokens=len(tokens), generated_tokens=stop, prediction=answer)
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                blanks += not answer.strip()
                hits += stop == cap
            stream.flush()
    return blanks, hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("run", choices=RUNS)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if (args.run == "A") != (args.adapter is None) or min(args.max_new_tokens, args.batch_size) < 1:
        parser.error("Supply an adapter for a trained run, a positive token cap and batch size")
    start = monotonic()
    payload = args.prompts.read_bytes()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    cap = args.max_new_tokens
    encoded = encode(payload, tokenizer, config.max_position_embeddings, cap)
    maximum = max(len(tokens) for _, tokens in encoded)
    if args.check_only:
        print(f"Verified {len(encoded)} prompts. Longest: {maximum} tokens.")
        return
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("IHEval requires a CUDA GPU with BF16 support")
    args.output.mkdir()
    selected = smoke_examples(encoded, args.batch_size) if args.smoke else encoded
    set_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, local_files_only=True,
    ).to("cuda")
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    blanks, hits = infer(model, tokenizer, selected, args.output / "predictions.jsonl", cap,
                         args.batch_size)
    summary = {
        "run": args.run, "adapter": str(args.adapter) if args.adapter else None,
        "model": MODEL, "revision": REVISION, "inference_seed": SEED,
        "gpu": torch.cuda.get_device_name(), "dtype": "bfloat16",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "smoke": args.smoke, "prompts": len(selected), "blank_predictions": blanks,
        "prompts_sha256": sha(payload), "max_input_tokens": maximum,
        "context_limit": config.max_position_embeddings, "truncated_inputs": 0,
        "do_sample": False, "max_new_tokens": cap, "at_generation_cap": hits,
        "batch_size": args.batch_size, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "seconds": monotonic() - start,
    }
    (args.output / "run.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
