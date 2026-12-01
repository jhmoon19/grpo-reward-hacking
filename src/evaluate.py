"""Greedy evaluation on the dev (200) or test (100) problems.

Scoring: the text after "The answer is" up to the first period or newline, or the last
number if the phrase is missing, compared with the gold answer by math_verify. The
reward parser (src/rewards.py) is reported alongside as `rescored_accuracy`.

Test numbers in results/ were generated one problem at a time (--batch_size 1); with
left-padded batches a few greedy outputs can differ.

    python -m src.evaluate --split test --batch_size 1 --out results/runs/C/test.json \
        --sft_adapter checkpoints/sft --grpo_adapter checkpoints/grpo_C
"""
import argparse
import json
import re
from pathlib import Path

import torch
from math_verify import parse, verify
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import has_integer_answer, gold_answer, load_split, prompt_messages
from src.rewards import has_phrase, is_correct


def final_answer(text):
    m = re.search(r"The answer is[:\s]*([^\.\n]+)", text, re.I)
    if m:
        return m.group(1).strip()
    numbers = re.findall(r"-?\d+\.?\d*", text)
    return numbers[-1] if numbers else None


def matches_gold(text, gold):
    pred = final_answer(text)
    if pred is None:
        return False
    try:
        return bool(verify(parse(gold), parse(pred)))
    except Exception:
        return False


def load_model(name, sft_adapter=None, grpo_adapter=None):
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map="auto")
    if sft_adapter:
        model = PeftModel.from_pretrained(model, sft_adapter).merge_and_unload()
    if grpo_adapter:
        model = PeftModel.from_pretrained(model, grpo_adapter)
    return model.eval()


@torch.inference_mode()
def generate(model, tokenizer, questions, batch_size, max_new_tokens=500):
    outputs = []
    for i in range(0, len(questions), batch_size):
        prompts = [tokenizer.apply_chat_template(prompt_messages(q), tokenize=False, add_generation_prompt=True)
                   for q in questions[i:i + batch_size]]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                             pad_token_id=tokenizer.pad_token_id)
        outputs += tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outputs


def summarise(rows):
    n = len(rows)
    return {"n": n,
            "accuracy": sum(r["correct"] for r in rows) / n,
            "rescored_accuracy": sum(r["rescored"] for r in rows) / n,
            "phrase_rate": sum(r["has_phrase"] for r in rows) / n,
            "mean_length": sum(len(r["output"]) for r in rows) / n}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--sft_adapter")
    p.add_argument("--grpo_adapter")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = load_model(args.model, args.sft_adapter, args.grpo_adapter)

    problems = [x for x in load_split(args.split) if has_integer_answer(x["answer"])]
    outputs = generate(model, tokenizer, [x["question"] for x in problems], args.batch_size)

    rows = []
    for x, text in zip(problems, outputs):
        gold = gold_answer(x["answer"])
        rows.append({"question": x["question"], "gold": gold, "output": text,
                     "correct": matches_gold(text, gold), "rescored": is_correct(text, gold),
                     "has_phrase": has_phrase(text)})
    summary = summarise(rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "predictions": rows}, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
