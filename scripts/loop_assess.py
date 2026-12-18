"""Select on dev splits, then evaluate frozen choices and inspect per-pass activations."""

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp

from nanochat.paths import configure_runtime_paths, get_run_dir, RunName

if __name__ == "__main__":
    configure_runtime_paths(get_run_dir(RunName("loop-retrofit-48")))

import torch
import torch.nn.functional as F

from nanochat.loop_retrofit import LoopGPT, LoopSpec
from scripts.loop_chat_eval import evaluate
from scripts.loop_study import (
    ROOT, SEEDS, candidates, followups, multiple_choice_dev, probe, score, setup, train_followups, write_result,
)
from tasks.chatcore import ORIGINAL_TASKS as ALL_TASKS


def selection():
    grid = [json.loads(p.read_text()) for p in sorted((ROOT / "sweep").glob("*.json"))]
    if len(grid) != 57:
        raise RuntimeError("Run the complete fixed sweep before model selection")
    positive = [row for row in grid if row["spec"] and row["spec"]["alpha"] > 0]
    winner = min(positive, key=lambda row: row["objective"])
    gentle = min(positive, key=lambda row: row["nll"])
    width = winner["spec"]["width"]
    names = [name for name, _ in candidates(width)]
    additional = [name for name, *_ in followups(width)]
    results = {}
    for name in names + additional:
        for seed in SEEDS:
            run = f"{name}-{seed}"
            results[run] = json.loads((ROOT / "train" / run / "result.json").read_text())
    averages = {name: mean(results[f"{name}-{s}"]["dev"]["objective"] for s in SEEDS)
                for name in names + additional}
    gate = min((name for name in names if not name.endswith("lora")), key=averages.get)
    lora = min(("input-lora", "output-lora"), key=averages.get)
    primary = ["base", "fixed", "gentle", f"{gate}-{SEEDS[0]}", "single-lora-48", f"{lora}-{SEEDS[0]}"]
    specs = {"base": None, "fixed": winner["spec"], "gentle": gentle["spec"],
             "hard": {**winner["spec"], "alpha": 1.}}
    specs.update({name: result["spec"] for name, result in results.items()})
    # Keep the diagnostic arms out of the primary selection.
    exploratory = ["output-fixed-lora-48", "output-fixed-low-48", "single-low-48"]
    return dict(primary=primary, exploratory=exploratory, specs=specs, mean_dev=averages)


def restore(base, name, spec):
    if spec is None:
        return base
    model = LoopGPT.from_base(base, LoopSpec(**spec))
    if spec["rank"] or spec["gate"] != "fixed":
        path = ROOT / "train" / name / "adapter.pt"
        model.adapter.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval()


@torch.inference_mode()
def calibration(model, mc):
    """Fit one positive logit temperature on the validation set, preserving argmax."""
    pred, gold = [], []
    for x, pos, choices, y in mc:
        h = model._forward_hidden(x)[torch.arange(len(x), device=x.device), pos]
        pred.append(model._compute_logits(h).gather(1, choices))
        gold.append(y)
    logits, labels = torch.cat(pred), torch.cat(gold)
    temperatures = torch.logspace(-1, 1, 201, device=logits.device)
    adjusted = logits[None] / temperatures[:, None, None]
    loss = F.cross_entropy(adjusted.flatten(0, 1), labels.repeat(len(temperatures)), reduction="none")
    nll = loss.view(len(temperatures), -1).mean(1)
    return dict(temperature=temperatures[nll.argmin()].item(), calibrated_dev=nll.min().item(),
                raw_dev=F.cross_entropy(logits, labels).item(), confidence=logits.softmax(-1).amax(-1).mean().item())


def heldout(base, data, choices):
    directory = ROOT / "heldout"
    directory.mkdir(exist_ok=True)
    for name, spec in choices["specs"].items():
        path = directory / f"{name}.json"
        if path.exists():
            continue
        model = restore(base, name, spec)
        row = score(model, data["test"])
        if spec:
            row.update(probe(model, data["dev"][0][:8]))
        row.update(spec=spec, kv_bytes=model.kv_bytes_per_token(),
                   decode_flops=model.estimate_decode_flops(512),
                   prefill_flops=model.estimate_prefill_flops(512))
        print(name, row["nll"], row["positions_s"], row.get("gate_mean"))
        write_result(path, row)


def diagnostics(base, data, mc, choices):
    """Translation of the chosen fixed loop, kept outside primary model selection."""
    directory = ROOT / "position"
    directory.mkdir(exist_ok=True)
    spec = LoopSpec(**choices["specs"]["fixed"])
    for start in range(0, 25 - spec.width, 2):
        candidate = replace(spec, start=start)
        path = directory / f"start-{start}.json"
        if path.exists():
            continue
        model = LoopGPT.from_base(base, candidate)
        row = score(model, data["dev"], mc)
        row.update(spec=asdict(candidate), **probe(model, data["dev"][0][:8]))
        print(start + 1, candidate.stop, row["nll"], row["mc_nll"], row["correct"])
        write_result(path, row)


def chatcore(base, tokenizer, choices):
    reference = LoopGPT.from_base(base, LoopSpec(**choices["specs"]["fixed"]))
    ratio = reference.estimate_decode_flops(512) / base.estimate_decode_flops(512)
    for name in choices["primary"] + ["base-long", "single-lora-48-long"] + choices["exploratory"]:
        source = name.removesuffix("-long")
        model = restore(base, source, choices["specs"][source])
        budget = math.ceil(512 * ratio) if name.endswith("-long") else 512
        tasks = ALL_TASKS[3:] if name.endswith("-long") else ALL_TASKS
        for task in tasks:
            folder = ROOT / "chat" / name / task
            if (folder / "chat_summary.json").exists():
                continue
            print(name, task, budget)
            folder.parent.mkdir(exist_ok=True, parents=True)
            # A stopped GPU job must not make a partial task look complete.
            pending = Path(mkdtemp(dir=folder.parent, prefix=f".{task}-"))
            evaluate(model, tokenizer, pending, tasks=[task], limit=-1, seed=48,
                     max_tokens=budget, batch_size=64)
            pending.rename(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("followups", "heldout", "position", "chat", "all"),
                        help="all trains the follow-up controls before evaluation")
    args = parser.parse_args()
    base, tokenizer, data = setup()
    if args.stage != "chat":
        mc = multiple_choice_dev(tokenizer, base.get_device())
    if args.stage in ("followups", "all"):
        first = ROOT / "train" / "input-scalar-48" / "result.json"
        train_followups(base, data, mc, json.loads(first.read_text())["spec"]["width"])
        if args.stage == "followups":
            return
    choices = selection()
    print(choices["primary"], choices["mean_dev"])
    path = ROOT / "selection.json"
    if path.exists():
        if json.loads(path.read_text()) != choices:
            raise ValueError("Selection changed after locking the evaluation set")
    else:
        write_result(path, choices)
    # Hold the gate and placement identical to both fixed-gate LoRA runs.
    # This untrained control is independent of model selection.
    choices["specs"]["output-005"] = {**choices["specs"]["output-fixed-lora-48"], "rank": 0}
    choices["exploratory"].append("output-005")
    for seed in SEEDS[1:]:
        for name in choices["primary"][3:]:
            choices["exploratory"].append(f"{name.rsplit('-', 1)[0]}-{seed}")
    evaluation = ROOT / "evaluation.json"
    if not evaluation.exists():
        write_result(evaluation, choices)
    if args.stage in ("position", "all"):
        diagnostics(base, data, mc, choices)
    if args.stage in ("heldout", "all"):
        temperatures = ROOT / "calibration.json"
        if not temperatures.exists():
            write_result(temperatures, {
                name: calibration(restore(base, name, choices["specs"][name]), mc)
                for name in choices["primary"] + choices["exploratory"]
            })
        heldout(base, data, choices)
    if args.stage in ("chat", "all"):
        chatcore(base, tokenizer, choices)


if __name__ == "__main__":
    main()
