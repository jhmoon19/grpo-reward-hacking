"""GRPO on top of the SFT adapter (one Colab T4 or L4).

The SFT adapter is merged into the base model and a new LoRA adapter is trained with
GRPO: G answers per problem, 4 problems per optimizer step, KL coefficient 0.1.

    # B: corrected reward, only problems the SFT model solves sometimes
    python -m src.grpo --sft_adapter checkpoints/sft --output_dir checkpoints/grpo_B \
        --keep results/pass_rate/grpo/keep.json
    # C: B + LoRA on every linear layer and a larger learning rate
    python -m src.grpo --sft_adapter checkpoints/sft --output_dir checkpoints/grpo_C \
        --keep results/pass_rate/grpo/keep.json --lora_targets all --lr 1e-4
    # E: C on ~1,000 selected problems for one pass (245 steps)
    python -m src.grpo --sft_adapter checkpoints/sft --output_dir checkpoints/grpo_E \
        --problems mixed --lora_targets all --lr 1e-4 --max_steps 245 --save_steps 125
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from src.data import gold_answer, load_split, mixed_problems, prompt_messages
from src.rewards import GroupSignal, make_rewards

LORA_TARGETS = {
    "qk": ["q_proj", "k_proj"],
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def training_problems(args):
    if args.problems == "mixed":
        ds = mixed_problems(args.grpo_keep, args.pool_keep)
    else:
        ds = load_split("grpo")
        if args.keep:
            ds = ds.select(sorted(json.load(open(args.keep))))
    return ds.map(lambda x: {"prompt": prompt_messages(x["question"]), "answer": gold_answer(x["answer"])})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--sft_adapter", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--problems", choices=["grpo", "mixed"], default="grpo")
    p.add_argument("--keep", help="train only on these indices of the grpo split (from pass_rate.py)")
    p.add_argument("--grpo_keep", default="results/pass_rate/grpo/keep.json")
    p.add_argument("--pool_keep", default="results/pass_rate/pool/keep.json")
    p.add_argument("--num_generations", type=int, default=4)
    p.add_argument("--max_steps", type=int, default=125)
    p.add_argument("--save_steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lora_targets", choices=list(LORA_TARGETS), default="qk")
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--max_completion_length", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, device_map="auto")
    model = PeftModel.from_pretrained(base, args.sft_adapter).merge_and_unload()

    G = args.num_generations
    signal = GroupSignal(G)
    config = GRPOConfig(
        output_dir=str(out),
        seed=args.seed,
        learning_rate=args.lr,
        per_device_train_batch_size=G,  # one problem x G answers per micro-batch
        gradient_accumulation_steps=4,  # four problems per optimizer step
        num_generations=G,
        max_prompt_length=256,
        max_completion_length=args.max_completion_length,
        max_steps=args.max_steps,
        beta=0.1,
        bf16=bf16,
        fp16=not bf16,
        logging_steps=5,
        save_strategy="steps",
        save_steps=args.save_steps or args.max_steps,
        report_to="none",
    )
    lora = LoraConfig(task_type="CAUSAL_LM", r=args.lora_r, lora_alpha=8 * args.lora_r, lora_dropout=0.05,
                      target_modules=LORA_TARGETS[args.lora_targets])
    trainer = GRPOTrainer(model=model, reward_funcs=make_rewards(signal), args=config,
                          train_dataset=training_problems(args), processing_class=tokenizer, peft_config=lora)
    trainer.train()
    trainer.save_model(str(out))

    (out / "run_args.json").write_text(json.dumps(vars(args), indent=2))
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    (out / "correctness_signal.json").write_text(json.dumps(signal.log, indent=1))


if __name__ == "__main__":
    main()
