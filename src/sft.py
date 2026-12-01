"""Supervised fine-tuning with LoRA on 3,000 GSM8K solutions.

Each target is the GSM8K reasoning followed by "The answer is N"; 10% of the problems
are held out to track validation loss. Two epochs give 170 optimizer steps.

    python -m src.sft --output_dir checkpoints/sft
"""
import argparse

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

from src.data import load_split, sft_text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto")

    split = load_split("sft").train_test_split(test_size=0.1, seed=args.seed)
    train, val = (split[k].map(sft_text, fn_kwargs={"tokenizer": tokenizer}, remove_columns=split[k].column_names)
                  for k in ("train", "test"))

    config = SFTConfig(
        output_dir=args.output_dir,
        seed=args.seed,
        learning_rate=args.lr,
        lr_scheduler_type="linear",
        warmup_steps=5,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        max_grad_norm=1.0,
        bf16=bf16,
        fp16=torch.cuda.is_available() and not bf16,
        dataset_text_field="text",
        packing=False,
        eval_strategy="steps",
        eval_steps=10,
        logging_steps=5,
        save_strategy="epoch",
        report_to="none",
    )
    lora = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=64, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj"])
    trainer = SFTTrainer(model=model, args=config, train_dataset=train, eval_dataset=val,
                         processing_class=tokenizer, peft_config=lora)
    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
