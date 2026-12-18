"""Recompute paired uncertainty, temperature controls and inference costs for issue 48."""

import json
from statistics import mean

import numpy as np

from nanochat.paths import RunName, get_run_dir
from tasks.chatcore import ORIGINAL_TASKS as ALL_TASKS, BASELINE_ACCURACIES, compute_chatcore


ROOT = get_run_dir(RunName("loop-retrofit-48"))
DRAWS = 10_000


def interval(draws):
    return np.quantile(draws, [.025, .975]).tolist()


def loss_delta(model, control):
    if model["counts"] != control["counts"]:
        raise ValueError("Held-out rows differ")
    delta = np.subtract(model["sums"], control["sums"])
    counts = np.array(control["counts"])
    indices = np.random.default_rng(48).integers(len(counts), size=(DRAWS, len(counts)))
    return dict(delta=delta.sum() / counts.sum(), ci=interval(delta[indices].sum(1) / counts[indices].sum(1)))


def chat_delta(model, control):
    """Resample aligned questions, keeping every seed of a question together."""
    rng = np.random.default_rng(48)
    draws = np.zeros(DRAWS)
    tasks = {}
    for task in ALL_TASKS:
        if model[task].keys() != control[task].keys():
            raise ValueError(f"Mismatched evaluation indices for {task}")
        paired = np.array([float(value) - float(control[task][index]) for index, value in model[task].items()])
        n = len(paired)
        outcomes, counts = np.unique(paired, return_counts=True)
        samples = rng.multinomial(n, counts / n, size=DRAWS)
        delta = (samples * outcomes).sum(1) / n
        tasks[task] = dict(wins=int((paired > 0).sum()), losses=int((paired < 0).sum()),
                           delta=paired.mean(), ci=interval(delta))
        draws += delta / (1 - BASELINE_ACCURACIES[task]) / len(ALL_TASKS)
    return dict(ci=interval(draws), tasks=tasks)


def choice_loss(items, temperature):
    def nll(row):
        scores = np.array(row["choice_logits"]) / temperature
        return np.logaddexp.reduce(scores) - scores[row["gold_index"]]
    return mean(nll(row) for row in items)


def read_chat(name, temperature):
    details, paired = {}, {}
    for task in ALL_TASKS:
        source = name.removesuffix("-long") if task in ALL_TASKS[:3] else name
        folder = ROOT / "chat" / source / task
        summary = json.loads((folder / "chat_summary.json").read_text())
        row = summary["tasks"][task]
        items = [json.loads(line) for line in (folder / "chat_items.jsonl").read_text().splitlines()]
        paired[task] = {item["index"]: item["correct"] for item in items}
        if len(paired[task]) != row["available"] or sum(paired[task].values()) != row["passed"]:
            raise ValueError(f"Incomplete or inconsistent {source}/{task}")
        if task in ALL_TASKS[:3]:
            row.update(raw_nll=choice_loss(items, 1), calibrated_nll=choice_loss(items, temperature))
        row["seconds_per_solve"] = row["seconds"] / row["passed"] if row["passed"] else None
        details[task] = row
    points = compute_chatcore({task: row["accuracy"] for task, row in details.items()})
    totals = {k: sum(row[k] for row in details.values()) for k in
              ("passed", "seconds", "inference_seconds", "generation_tokens", "truncated", "forward_positions")}
    report = dict(chatcore=points, peak_gb=max(row["peak_gb"] for row in details.values()),
                  seconds_per_solve=totals["seconds"] / totals["passed"], tasks=details, **totals)
    for field in ("raw_nll", "calibrated_nll"):
        report[field] = mean(details[key][field] for key in ALL_TASKS[:3])
    return report, paired


def seed_means(choices, chat, pairs):
    averages = {}
    items = {}
    for first in choices["primary"][3:]:
        prefix = first.rsplit("-", 1)[0]
        runs = [f"{prefix}-{seed}" for seed in (48, 49, 50)]
        items[prefix] = {
            task: {index: mean(pairs[name][task][index] for name in runs) for index in pairs["base"][task]}
            for task in ALL_TASKS
        }
        averages[prefix] = {key: mean(chat[name][key] for name in runs)
                            for key in ("chatcore", "seconds", "seconds_per_solve", "generation_tokens")}
        averages[prefix]["tasks"] = {task: mean(row.values()) for task, row in items[prefix].items()}
    for name, row in averages.items():
        row["vs_base"] = chat_delta(items[name], pairs["base"])
        if name != "single-lora":
            row["vs_single"] = chat_delta(items[name], items["single-lora"])
    return averages


def adapter_summary(choices, heldout):
    summary = {}
    for group, objective in choices["mean_dev"].items():
        names = [f"{group}-{seed}" for seed in (48, 49, 50)]
        runs = [json.loads((ROOT / "train" / name / "result.json").read_text()) for name in names]
        rows = {"counts": heldout["base"]["counts"],
                "sums": np.mean([heldout[name]["sums"] for name in names], axis=0)}
        stats = {key: mean(run[key] for run in runs) for key in ("train_nll", "seconds", "peak_gb")}
        stats.update(dev_objective=objective, trainable=runs[0]["trainable"],
                     max_grad_norm=max(max(run["grad_norms"]) for run in runs),
                     heldout_nll=mean(heldout[name]["nll"] for name in names),
                     vs_base=loss_delta(rows, heldout["base"]))
        if "gate_mean" in runs[0]:
            stats["gate_mean"] = mean(run["gate_mean"] for run in runs)
        summary[group] = stats
    return summary


def main():
    choices = json.loads((ROOT / "evaluation.json").read_text())
    calibration = json.loads((ROOT / "calibration.json").read_text())
    heldout = {name: json.loads((ROOT / "heldout" / f"{name}.json").read_text()) for name in choices["specs"]}
    losses = {name: dict(nll=row["nll"], **loss_delta(row, heldout["base"])) for name, row in heldout.items()}
    chat, pairs = {}, {}
    for name in choices["primary"] + ["base-long", "single-lora-48-long"] + choices["exploratory"]:
        source = name.removesuffix("-long")
        chat[name], pairs[name] = read_chat(name, calibration[source]["temperature"])
    for name, row in chat.items():
        refs = ("base", "single-lora-48", "base-long", "single-lora-48-long", "single-low-48", "output-005")
        row["differences"] = {ref: dict(delta=row["chatcore"] - chat[ref]["chatcore"],
                                        **chat_delta(pairs[name], pairs[ref])) for ref in refs if ref != name}
        print(name, round(row["chatcore"], 5), [t["passed"] for t in row["tasks"].values()],
              round(row["seconds"], 2), row["generation_tokens"], row["differences"].get("base", {}).get("ci"))
    report = dict(heldout=losses, chat=chat, means=seed_means(choices, chat, pairs),
                  training=adapter_summary(choices, heldout))
    (ROOT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
