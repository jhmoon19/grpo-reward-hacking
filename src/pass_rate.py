"""How often does a GRPO group carry no correctness signal?

For every problem, sample G answers from the SFT model exactly as GRPO would
(temperature 1.0, top_p 1.0, no top-k or repetition penalty, at most 256 new tokens)
and count the correct ones. A problem with 0/G or G/G correct gives every answer the
same correctness reward, so its group-relative advantage is zero. The problems with
1..G-1 correct ("mixed") are saved to keep.json and used as the training set of B, C, E.

    python -m src.pass_rate --sft_adapter checkpoints/sft --split grpo --out_dir results/pass_rate/grpo
    python -m src.pass_rate --sft_adapter checkpoints/sft --split pool --out_dir results/pass_rate/pool
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, set_seed

from src.data import gold_answer, load_split, prompt_messages
from src.evaluate import load_model
from src.rewards import has_phrase, is_correct


@torch.inference_mode()
def sample(model, tokenizer, questions, G, max_new_tokens):
    prompts = [tokenizer.apply_chat_template(prompt_messages(q), tokenize=False, add_generation_prompt=True)
               for q in questions]
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
                         num_return_sequences=G, max_new_tokens=max_new_tokens,
                         pad_token_id=tokenizer.pad_token_id)
    texts = tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [texts[i * G:(i + 1) * G] for i in range(len(questions))]


def summarise(records, G):
    n = np.array([r["n_correct"] for r in records])
    return {"n_problems": len(records), "G": G,
            "all_wrong": float(np.mean(n == 0)), "all_right": float(np.mean(n == G)),
            "mixed": float(np.mean((n > 0) & (n < G))), "mean_accuracy": float(n.mean() / G)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--sft_adapter", required=True)
    p.add_argument("--split", choices=["grpo", "pool"], default="grpo")
    p.add_argument("--num_generations", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = load_model(args.model, args.sft_adapter)
    problems = load_split(args.split)
    G = args.num_generations

    records = []
    for i in range(0, len(problems), args.batch_size):
        batch = problems.select(range(i, min(i + args.batch_size, len(problems))))
        for j, (x, answers) in enumerate(zip(batch, sample(model, tokenizer, batch["question"], G,
                                                           args.max_new_tokens))):
            gold = gold_answer(x["answer"])
            records.append({"idx": i + j, "gold": gold,
                            "n_correct": sum(is_correct(a, gold) for a in answers),
                            "has_phrase": [has_phrase(a) for a in answers],
                            "completions": answers})

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keep = [r["idx"] for r in records if 0 < r["n_correct"] < G]
    (out / "pass_rate.json").write_text(json.dumps(records, ensure_ascii=False, indent=1))
    (out / "keep.json").write_text(json.dumps(keep))
    summary = summarise(records, G) | {"n_keep": len(keep)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
