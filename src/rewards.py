"""Rewards for GRPO on GSM8K.

The baseline reward gives +2.0 when the number after "the answer is" matches the gold
answer and +0.5 whenever the phrase appears. Two problems follow from it:

- a correct answer written without the phrase (e.g. only \\boxed{26}) scores 0, and
- a wrong answer that uses the phrase still scores 0.5, so in a group where every
  answer is wrong the only reward difference left is the phrase itself.

The rewards below fix both: correctness is judged on the extracted number alone, and
the format bonus is paid only when the answer is also correct.
"""
import re

NUMBER = r"-?\d[\d,]*(?:\.\d+)?"


def completion_text(completion):
    if isinstance(completion, list):
        completion = completion[0] if completion else ""
    if isinstance(completion, dict):
        completion = completion.get("content", "")
    return str(completion)


def extract_answer(text):
    """First number after 'the (final) answer is', else the last \\boxed{} number."""
    m = re.search(r"the (?:final )?answer is\D{0,20}?(" + NUMBER + ")", text, re.I)
    if m:
        return m.group(1)
    boxed = re.findall(r"\\boxed\{\s*\\?\$?\s*(" + NUMBER + ")", text)
    return boxed[-1] if boxed else None


def is_correct(text, gold):
    pred = extract_answer(text)
    if pred is None:
        return False
    try:
        return abs(float(pred.replace(",", "")) - float(gold)) < 1e-6
    except ValueError:
        return False


def has_phrase(text):
    return re.search(r"the answer is", text, re.I) is not None


class GroupSignal:
    """Counts GRPO groups in which every answer gets the same correctness reward.

    Such a group has zero group-relative advantage from correctness, so it can only
    teach the model through the format term. Completions arrive grouped by prompt.
    """

    def __init__(self, group_size):
        self.group_size = group_size
        self.log = []

    def update(self, correct, phrase):
        G = self.group_size
        if len(correct) % G:
            return
        entry = {"step": len(self.log) + 1, "n_groups": len(correct) // G}
        for name, flags in (("correct", correct), ("phrase", phrase)):
            groups = [flags[i:i + G] for i in range(0, len(flags), G)]
            entry[f"{name}_all_false"] = sum(not any(g) for g in groups)
            entry[f"{name}_all_true"] = sum(all(g) for g in groups)
        self.log.append(entry)


def make_rewards(signal=None):
    def correctness_reward(completions, answer, **kwargs):
        texts = [completion_text(c) for c in completions]
        correct = [is_correct(t, a) for t, a in zip(texts, answer)]
        if signal is not None:
            signal.update(correct, [has_phrase(t) for t in texts])
        return [2.0 if c else 0.0 for c in correct]

    def format_reward(completions, answer, **kwargs):
        texts = [completion_text(c) for c in completions]
        return [0.5 if has_phrase(t) and is_correct(t, a) else 0.0 for t, a in zip(texts, answer)]

    return [correctness_reward, format_reward]
