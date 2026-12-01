"""GSM8K splits and prompt format.

All splits are rebuilt from the public `openai/gsm8k` dataset:

    sft    3,000 train problems   (train shuffled with seed 42, first 3,000)
    grpo     500 train problems   (the next 500)
    test     100 test problems    (the first 100 of the test split)
    dev      200 train problems   (not in sft/grpo; used to compare GRPO settings)
    pool   2,000 train problems   (not in sft/grpo/dev; candidates for run E)
"""
import json
import re

from datasets import concatenate_datasets, load_dataset

SYSTEM_PROMPT = ("Think step by step before answering the question, and provide the final answer "
                 "as 'the answer is [answer]' format.")


def gold_answer(solution):
    """GSM8K solutions end with '#### <number>'."""
    return solution.split("####")[-1].strip().replace(",", "")


def prompt_messages(question):
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question}]


def sft_text(example, tokenizer):
    """Reasoning from the GSM8K solution, then 'The answer is N'."""
    reasoning, _, final = example["answer"].partition("####")
    messages = prompt_messages(example["question"]) + [
        {"role": "assistant", "content": f"{reasoning.strip()}\n\nThe answer is {final.strip()}"}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return {"text": text + tokenizer.eos_token}


def _unused(train, exclude):
    exclude = set(exclude)
    return train.filter(lambda x: x["question"] not in exclude)


def load_split(name, seed=42):
    if name == "test":
        return load_dataset("openai/gsm8k", "main", split="test").select(range(100))

    train = load_dataset("openai/gsm8k", "main", split="train")
    shuffled = train.shuffle(seed=seed)
    if name == "sft":
        return shuffled.select(range(3000))
    if name == "grpo":
        return shuffled.select(range(3000, 3500))

    used = list(shuffled.select(range(3500))["question"])
    dev = _unused(train, used).shuffle(seed=seed).select(range(200))
    if name == "dev":
        return dev
    if name == "pool":
        return _unused(train, used + list(dev["question"])).shuffle(seed=seed).select(range(2000))
    raise ValueError(f"unknown split: {name}")


def mixed_problems(grpo_keep, pool_keep, seed=42):
    """Run E: every problem the SFT model solves 1-3 times out of 4, from grpo and pool."""
    parts = []
    for split, keep_file in (("grpo", grpo_keep), ("pool", pool_keep)):
        keep = sorted(json.load(open(keep_file)))
        parts.append(load_split(split).select(keep).select_columns(["question", "answer"]))
    return concatenate_datasets(parts).shuffle(seed=seed)


def has_integer_answer(solution):
    return re.search(r"####\s*(\d+)", solution) is not None
