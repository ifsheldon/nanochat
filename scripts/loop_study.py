"""Frozen GPT retrofit experiment for issue 48. Use the original SFT tokenizer."""
import argparse
import math
from dataclasses import asdict
import json
from pathlib import Path
import time

from nanochat.paths import RunName, configure_runtime_paths, get_run_dir

ROOT = get_run_dir(RunName("loop-retrofit-48"))
if __name__ == "__main__":
    configure_runtime_paths(ROOT)

import torch
import torch.nn.functional as F

from nanochat.checkpoint_manager import load_model
from nanochat.gpt import Linear
from nanochat.loop_retrofit import LoopGPT, LoopSpec
from nanochat.training_runtime import configure_cuda_memory
from scripts.loop_data import _key
from tasks.arc import ARC
from tasks.mmlu import MMLU


def setup():
    device = torch.device("cuda:0")
    configure_cuda_memory(device)
    base, tokenizer, _ = load_model("sft", device, phase="eval", model_tag="spark-d24-bf16", step=574)
    base.requires_grad_(False)
    for module in base.modules():
        if isinstance(module, Linear):
            # Frozen Linear.forward casts weights to the activation dtype each visit.
            module.to(dtype=torch.bfloat16)
    data = torch.load(ROOT / "data/data.pt", map_location=device, weights_only=True)
    with torch.no_grad():
        base(data["dev"][0][:4])
    return base, tokenizer, data


def multiple_choice_dev(tokenizer, device, per_task=128):
    """Equal weight per source. Drop exact question repeats across splits."""
    dev = [ARC("ARC-Easy", "validation"), ARC("ARC-Challenge", "validation"), MMLU("all", "validation")]
    exclude = [ARC("ARC-Easy", "test"), ARC("ARC-Challenge", "test"), MMLU("all", "test"), MMLU("all", "auxiliary_train")]
    seen = {_key(q) for task in exclude for q in task.ds.table["question"].to_pylist()}
    examples = []
    for task in dev:
        count = 0
        for i in range(len(task)):
            key = _key(task.ds[i]["question"])
            if key in seen:
                continue
            ex = task[i]
            prompt = tokenizer.render_for_completion(ex)
            letters = ex["letters"]
            if len(prompt) > 512 or len(letters) != 4:
                continue
            choices = []
            for letter in letters:
                token, = tokenizer.encode(letter)
                choices.append(token)
            examples.append((prompt, choices, letters.index(ex["messages"][-1]["content"])))
            seen.add(key)
            count += 1
            if count == per_task:
                break
        if count != per_task:
            raise ValueError("Insufficient disjoint multiple-choice validation examples")
    examples.sort(key=lambda item: len(item[0]))
    batches = []
    for i in range(0, len(examples), 16):
        prompts, choices, labels = zip(*examples[i:i + 16])
        size = len(prompts[-1])
        padded = [p + [tokenizer.get_bos_token_id()] * (size - len(p)) for p in prompts]
        fields = (padded, [len(p) - 1 for p in prompts], choices, labels)
        batches.append(tuple(torch.tensor(field, device=device) for field in fields))
    return batches


@torch.no_grad()
def score(model, split, mc=()):
    x, y = split
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    losses = []
    for inputs, labels in zip(x.split(8), y.split(8)):
        losses.append(model(inputs, labels, loss_reduction="none").view_as(labels).sum(dim=1))
    sums = torch.cat(losses)
    counts = (y != -1).sum(dim=1)
    nll = sums.sum().item() / counts.sum().item()
    elapsed = time.perf_counter() - start
    result = dict(nll=nll, seconds=elapsed, positions_s=x.numel() / elapsed,
                  peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                  sums=sums.tolist(), counts=counts.tolist())
    if mc:
        outputs, targets = [], []
        for inputs, pos, options, gold in mc:
            logits = model(inputs)[torch.arange(len(inputs), device=x.device), pos]
            outputs.append(logits.gather(1, options))
            targets.append(gold)
        logits, gold = torch.cat(outputs), torch.cat(targets)
        mc_nll = F.cross_entropy(logits, gold).item()
        result.update(mc_nll=mc_nll, correct=(logits.argmax(1) == gold).sum().item(),
                      total=len(gold), objective=(nll + mc_nll) / 2)
    return result


def write_result(path: Path, result):
    with path.open("x") as out:
        json.dump(result, out, allow_nan=False)


def sweep(base, data, mc):
    folder = ROOT / "sweep"
    folder.mkdir(exist_ok=True)
    baseline = None
    best = []
    for width in (0, 4, 6, 8, 12):
        endpoints = {}
        for mode in (("input", "output") if width else ("base",)):
            for alpha in ((0, .01, .05, .1, .25, .5, 1) if width else (0,)):
                name = f"{mode}-{width}-{alpha}"
                path = folder / f"{name}.json"
                if path.exists():
                    row = json.loads(path.read_text())
                else:
                    spec = LoopSpec((24 - width) // 2, width, mode, "fixed", alpha) if width else None
                    model = LoopGPT.from_base(base, spec) if spec else base
                    row = score(model, data["dev"], mc)
                    row.update(name=name, spec=asdict(spec) if spec else None)
                    write_result(path, row)
                print(name, "nll", row["nll"], "mc", row["mc_nll"], row["correct"], "obj", row["objective"])
                metrics = (row["sums"], row["mc_nll"], row["correct"])
                if not width:
                    baseline = metrics
                elif not alpha and metrics != baseline:
                    raise RuntimeError("Zero gate failed to recover baseline")
                elif alpha == 1 and endpoints.setdefault(width, metrics) != metrics:
                    raise RuntimeError("Input and output endpoints disagree")
                if alpha:
                    best.append(row)
    return min(best, key=lambda row: row["objective"])


SEEDS = (48, 49, 50)


def candidates(width):
    start = (24 - width) // 2
    for mode in ("input", "output"):
        for gate in ("scalar", "vector", "dynamic"):
            yield f"{mode}-{gate}", LoopSpec(start, width, mode, gate, .05)
        yield f"{mode}-lora", LoopSpec(start, width, mode, "dynamic", .05, 8)
    yield "single-lora", LoopSpec(start, width, "single", "fixed", 0., 8)


@torch.no_grad()
def probe(model, x):
    """RMS at the last physical block in each pass and gate distribution."""
    stats, hooks = {}, []

    def measure(name):
        def hook(module, args, output):
            v = output.float().flatten()
            stats[name] = v.square().mean().sqrt().item()
            if name == "gate_rms":
                stats["gate_mean"] = v.mean().item()
                stats["gate_percentiles"] = v.quantile(v.new_tensor([.05, .5, .95])).tolist()
        return hook

    modules = {"first_rms": model.transformer.h[model.spec.stop - 1]}
    if model.spec.mode != "single":
        modules.update(second_rms=model.replay[-1], gate_rms=model.adapter)
    try:
        for name, block in modules.items():
            hooks.append(block.register_forward_hook(measure(name)))
        model(x)
    finally:
        for hook in hooks:
            hook.remove()
    return stats


def optimizer_for(adapter, gate_scale, lora_scale):
    rates = {"gate": .08, "gate.weight": .001 * gate_scale, "gate.bias": .05 * gate_scale,
             "lora": .0005 * lora_scale}
    groups = {}
    for name, param in adapter.named_parameters():
        key = "lora" if name.startswith("lora.") else name
        groups.setdefault(key, []).append(param)
    return torch.optim.AdamW(
        [{"params": params, "lr": rates[key], "peak": rates[key]} for key, params in groups.items()],
        betas=(.9, .95), weight_decay=0.,
    )


def new_adapter(base, spec, seed):
    torch.manual_seed(seed)
    model = LoopGPT.from_base(base, spec)
    # A dynamic gate consumes RNG during construction. Pair LoRA initializations explicitly.
    if spec.rank:
        torch.manual_seed(seed)
        for update in model.adapter.lora.values():
            update[0].reset_parameters()
    return model


def train_one(base, spec, seed, data, mc, folder, *, gate_scale=1., lora_scale=1.):
    model = new_adapter(base, spec, seed)
    optimizer = optimizer_for(model.adapter, gate_scale, lora_scale)
    x, y = data["train"]
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed)).to(x.device)
    batches = order.split(8)
    gradients, losses, counts, curve = [], [], [], []
    seconds, peak = 0., 0
    for step, batch in enumerate(batches, 1):
        if step == 1 or (step - 1) % (len(batches) // 4) == 0:
            model.eval()
            dev = score(model, data["dev"], mc)
            curve.append({"step": step - 1, "objective": dev["objective"], "nll": dev["nll"],
                          "mc_nll": dev["mc_nll"], "correct": dev["correct"],
                          **probe(model, data["dev"][0][:8])})
            print(folder.name, curve[-1])
            model.train()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
        warmup = math.ceil(len(batches) * .05)
        ratio = (step - warmup) / (len(batches) - warmup)
        factor = step / warmup if step <= warmup else .55 + .45 * math.cos(math.pi * ratio)
        for group in optimizer.param_groups:
            group["lr"] = group["peak"] * factor
        targets = y[batch]
        optimizer.zero_grad(set_to_none=True)
        loss = model(x[batch], targets)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.adapter.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        gradients.append(grad.detach())
        losses.append(loss.detach())
        counts.append((targets != -1).sum())
        if step % (len(batches) // 4) == 0:
            torch.cuda.synchronize()
            seconds += time.perf_counter() - start
            peak = max(peak, torch.cuda.max_memory_allocated())
    model.eval()
    dev = score(model, data["dev"], mc)
    gradients = torch.stack(gradients)
    counts = torch.stack(counts)
    losses = torch.stack(losses)
    result = dict(spec=asdict(spec), seed=seed, steps=len(batches), positions=x.numel(),
                  gate_scale=gate_scale, lora_scale=lora_scale,
                  trainable=sum(p.numel() for p in model.adapter.parameters()),
                  seconds=seconds, peak_gb=peak / 1e9, positions_s=x.numel() / seconds,
                  train_nll=((losses * counts).sum() / counts.sum()).item(),
                  train_losses=losses.tolist(), grad_norms=gradients.tolist(),
                  curve=curve, dev=dev, **probe(model, data["dev"][0][:8]))
    print(folder.name, "final", dev["nll"], dev["mc_nll"], dev["correct"], dev["objective"],
          result.get("gate_mean"), result["seconds"], result["peak_gb"])
    with (folder / "adapter.pt").open("wb") as out:
        torch.save({k: v.cpu() for k, v in model.adapter.state_dict().items()}, out)
    write_result(folder / "result.json", result)


def train(base, data, mc, winner):
    width = winner["spec"]["width"]
    for seed in SEEDS:
        for name, spec in candidates(width):
            folder = ROOT / "train" / f"{name}-{seed}"
            folder.mkdir(exist_ok=True, parents=True)
            if not (folder / "result.json").exists():
                train_one(base, spec, seed, data, mc, folder)


def followups(width):
    """Separate the effects of fast gate closure and updating the repeated projection."""
    start = (24 - width) // 2
    for mode in ("input", "output"):
        yield f"{mode}-slow", LoopSpec(start, width, mode, "dynamic", .05), .05, 1.
    yield "output-slow-lora", LoopSpec(start, width, "output", "dynamic", .05, 8), .05, 1.
    fixed = LoopSpec(start, width, "output", "fixed", .05, 8)
    yield "output-fixed-lora", fixed, 1., 1.
    yield "output-fixed-low", fixed, 1., .1
    yield "single-low", LoopSpec(start, width, "single", "fixed", 0., 8), 1., .1


def train_followups(base, data, mc, width):
    for seed in SEEDS:
        for name, spec, gate_scale, lora_scale in followups(width):
            folder = ROOT / "train" / f"{name}-{seed}"
            folder.mkdir(exist_ok=True, parents=True)
            if not (folder / "result.json").exists():
                train_one(base, spec, seed, data, mc, folder, gate_scale=gate_scale, lora_scale=lora_scale)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sweep", "train"))
    args = parser.parse_args()
    base, tokenizer, data = setup()
    mc = multiple_choice_dev(tokenizer, base.get_device())
    winner = sweep(base, data, mc)
    print("Best nonzero gate", winner["spec"])
    if args.stage == "train":
        train(base, data, mc, winner)


if __name__ == "__main__":
    main()
