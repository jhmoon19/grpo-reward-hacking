"""Collect the comparison table in results/summary.csv from the files in results/runs/.

- dev / test accuracy and mean answer length (characters) from dev.json / test.json
- no-signal groups: share of GRPO groups in which all G answers got the same
  correctness reward during training (correctness_signal.json)
- KL: mean of the last five logged KL values (steps 105-125; log_history.json)
- paired comparison with A on the dev (and, where run, test) problems: exact two-sided
  binomial test on the problems only one of the two models solves

    python -m src.summarize
"""
import csv
import json
from math import comb
from pathlib import Path

RUNS = {  # reward, training problems, LoRA targets, learning rate
    "SFT": ("-", "-", "-", "-"),
    "A": ("baseline", "all 500", "q,k", "2e-5"),
    "A2": ("baseline", "all 500", "all linear", "1e-4"),
    "B": ("corrected", "199 mixed", "q,k", "2e-5"),
    "C": ("corrected", "199 mixed", "all linear", "1e-4"),
    "E": ("corrected", "982 mixed", "all linear", "1e-4"),
}


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def no_signal_share(log):
    groups = sum(e["n_groups"] for e in log)
    return sum(e["correct_all_false"] + e["correct_all_true"] for e in log) / groups


def final_kl(history, last=5):
    kl = [e["kl"] for e in history if "kl" in e]
    return sum(kl[-last:]) / len(kl[-last:])


def paired_test(a, b):
    """Exact two-sided sign test on discordant problems (McNemar)."""
    only_a = sum(x["correct"] and not y["correct"] for x, y in zip(a, b))
    only_b = sum(y["correct"] and not x["correct"] for x, y in zip(a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return only_a, only_b, p


def main(results="results"):
    runs = Path(results) / "runs"
    reference = {split: load(runs / "A" / f"{split}.json")["predictions"] for split in ("dev", "test")}
    rows = []
    for name, (reward, problems, lora, lr) in RUNS.items():
        d = runs / name
        dev, test = load(d / "dev.json"), load(d / "test.json")
        signal, history = load(d / "correctness_signal.json"), load(d / "log_history.json")
        row = {"run": name, "reward": reward, "problems": problems, "lora": lora, "lr": lr,
               "dev_acc": dev["summary"]["accuracy"],
               "test_acc": test["summary"]["accuracy"] if test else "",
               "dev_length": round(dev["summary"]["mean_length"]),
               "no_signal": round(no_signal_share(signal), 3) if signal else "",
               "kl": round(final_kl(history), 4) if history else ""}
        if name not in ("SFT", "A"):
            row["dev_p_vs_A"] = round(paired_test(reference["dev"], dev["predictions"])[2], 3)
            if test:
                row["test_p_vs_A"] = round(paired_test(reference["test"], test["predictions"])[2], 3)
        rows.append(row)

    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(Path(results) / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
