# Reward Hacking in Small-Model GRPO

Qwen2.5-0.5B-Instruct is fine-tuned on GSM8K maths problems with SFT and then GRPO. With a
standard rule-based reward, GRPO teaches the model the answer *format* but not the maths:
the format reward climbs while accuracy stays flat. This repository diagnoses why and fixes
it by changing both the reward and the training set-up.

| | Dev (200) | Test (100) | Answer length | GRPO groups with no correctness signal |
|---|---|---|---|---|
| SFT | 42.0% | 34% | 483 chars | – |
| A: GRPO, baseline reward | 39.5% | 33% | 342 chars | 52% |
| **C: corrected reward + selected problems + larger update** | **47.5%** | **38%** | 514 chars | 30% |

C beats A on the dev set (paired exact test, p = 0.048); the +5-point test gain is not
significant (p = 0.44, 100 problems). Single training seed.

This started as a coursework assignment in Advanced Topics in NLP (University of Edinburgh,
2026), which asked for SFT followed by GRPO with a prescribed reward. The pipeline here is my
own re-implementation on TRL; the diagnosis and the redesigned reward and training set-up are
follow-up work done after the course. The course's starter code and my submitted solutions
are not included.

## Setup

- Model: Qwen2.5-0.5B-Instruct. SFT trains a LoRA adapter (rank 8, q/k projections) on
  3,000 GSM8K solutions ending in "The answer is N" (2 epochs). GRPO merges it and trains a
  new LoRA adapter: 4 answers per problem, 4 problems per step, 125 steps, KL coefficient 0.1.
- Data (`src/data.py`), all from the public GSM8K release:

  | Split | Problems | Use |
  |---|---|---|
  | sft | 3,000 train | SFT (10% held out for validation loss) |
  | grpo | 500 train | GRPO |
  | dev | 200 train, unused above | choosing GRPO settings |
  | pool | 2,000 train, unused above | extra GRPO problems for run E |
  | test | first 100 of the test split | final comparison, used once per selected setting |

- Evaluation: greedy decoding, up to 500 new tokens. The number after "The answer is"
  (or the last number in the answer) is compared with the gold answer using math_verify.
- Hardware: one Colab GPU (T4 or L4); a GRPO run takes 1–2.5 hours.

## 1. Problem: GRPO learns the format, not the maths

The baseline reward gives +2.0 when the number after "the answer is" equals the gold answer
and +0.5 whenever the phrase appears. During GRPO (run A) the share of sampled answers that
use the phrase rises from 61% to 84%, while the share of correct answers shows no trend.
After training, 95% of test answers use the phrase (SFT: 70%) and they are much shorter
(339 vs. 530 characters), but test accuracy does not improve (34% → 33%).

## 2. Diagnosis

**The reward structure leaves little to learn except the phrase.** GRPO scores each answer
against the other answers to the same problem. When all four answers get the same
correctness reward, only the format term differs between them. In run A this was the case
for 52% of the training problems (50% all wrong, 2% all right); in an all-wrong group the
model is simply pushed towards wrong answers that contain the phrase. The reward also
ignores correct answers written another way: 14 of the SFT model's 34 correct test answers
would get no correctness reward (13 end in `\boxed{}` or a plain sentence instead of
"the answer is", one writes "$20.00" for 20).

**The update is too small to change the model.** With LoRA on the q/k projections only and
a learning rate of 2e-5, the policy barely moves from the SFT model (KL ≈ 0.008 at the end of
training).

## 3. Fix

1. **Corrected reward** (`src/rewards.py`): correctness is judged on the extracted number
   alone ("the answer is N" or `\boxed{N}`), and the format bonus is paid only when the answer
   is also correct.
2. **Problem selection** (`src/pass_rate.py`): for every GRPO problem, sample four answers
   from the SFT model exactly as GRPO would. 59% of problems are never solved and 1% always;
   only the 199 problems solved 1–3 times (40%) are kept for training.
3. **Larger update** (`src/grpo.py --lora_targets all --lr 1e-4`): LoRA on every linear layer
   and a five times larger learning rate.

## Results

All settings were compared on the dev set; only A, C and E were evaluated on the test set.
Numbers are in `results/summary.csv`, produced by `src/summarize.py` from `results/runs/`.

| Run | Reward | Training problems | Update | Dev | Test | Length | No signal | KL |
|---|---|---|---|---|---|---|---|---|
| SFT | – | – | – | 42.0% | 34% | 483 | – | – |
| A | baseline | all 500 | q,k / 2e-5 | 39.5% | 33% | 342 | 52% | 0.008 |
| A′ | baseline | all 500 | all / 1e-4 | 41.5% | – | 260 | 55% | 0.07 |
| B | corrected | 199 selected | q,k / 2e-5 | 40.5% | – | 451 | 33% | 0.004 |
| **C** | corrected | 199 selected | all / 1e-4 | **47.5%** | **38%** | 514 | 30% | 0.06 |
| E | corrected | 982 selected | all / 1e-4 | 50.5% | 36% | 563 | 33% | 0.05 |

Length is the mean dev answer length in characters. No signal is the share of training
groups in which all four answers got the same correctness reward. KL is the mean of the last
five logged values (steps 105–125); `summary.csv` has the unrounded numbers. E repeats C on 982 problems selected the same way from the grpo and pool splits
(one pass, 245 steps).

- Fixing only the update (A′) makes the hacking worse: every answer uses the phrase and
  answers get shorter, with no clear accuracy gain.
- Fixing only the signal (B) removes a third of the no-signal groups, but the model hardly
  moves (KL 0.004) and accuracy stays where it was.
- Fixing both (C) is the only setting that clearly beats A on dev (+8 points, p = 0.048), while
  keeping answers as long as SFT's.
- Five times more selected problems (E) does not improve further (dev 50.5% vs. 47.5%,
  p = 0.53; test 36%).

Limitations: one seed per setting; the 100-problem test set has a 95% interval of about
±9 points, so the test differences are not significant.

## Repository layout

```
src/data.py        GSM8K splits and prompt format
src/sft.py         LoRA SFT
src/pass_rate.py   SFT pass rate per problem and problem selection
src/rewards.py     corrected reward and the no-signal counter
src/grpo.py        GRPO on top of the SFT adapter
src/evaluate.py    greedy evaluation on dev / test
src/summarize.py   comparison table
results/runs/      per-run dev and test predictions, training logs and no-signal counts
results/pass_rate/ sampled SFT answers, selected problems (keep.json) and summaries
```

## Quick start

```bash
pip install -r requirements.txt

python -m src.sft --output_dir checkpoints/sft
python -m src.pass_rate --sft_adapter checkpoints/sft --split grpo --out_dir results/pass_rate/grpo
python -m src.grpo --sft_adapter checkpoints/sft --output_dir checkpoints/grpo_C \
    --keep results/pass_rate/grpo/keep.json --lora_targets all --lr 1e-4
python -m src.evaluate --sft_adapter checkpoints/sft --grpo_adapter checkpoints/grpo_C \
    --split dev --out results/runs/C/dev.json
python -m src.summarize
```

Each script's docstring lists the commands for the other runs. Run A used the baseline
reward described above, which is part of the coursework and not included.

## License

MIT
