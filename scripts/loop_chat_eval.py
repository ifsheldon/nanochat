"""Paired, single-process ChatCORE evaluation for GPT and looped GPT checkpoints."""

from functools import cache
import inspect
import json
from pathlib import Path
import random
import subprocess
from tempfile import NamedTemporaryFile
import time

import torch

from nanochat import execution
from scripts.loop_decode import decode
from tasks.chatcore import ORIGINAL_TASKS as ALL_TASKS, build_task, compute_chatcore, generative_eval_prompt
from tasks.humaneval import HumanEval


def _grade_humaneval(program: str) -> bool:
    """Run the normal Python guard inside a disposable, offline local container."""
    # No host mounts. Send the repository's self-contained grader as the script
    # and keep all candidate code on stdin. The local Debian image includes Python 3.11.
    runner = inspect.getsource(execution) + "\nsys.exit(0 if execute_code(sys.stdin.read()).success else 42)"
    result = subprocess.run(
        [
            "docker", "--host", "unix:///var/run/docker.sock", "run", "--pull", "never", "--rm", "-i",
            "--network", "none", "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--user", "65534:65534", "--memory", "256m", "--pids-limit", "16", "--env", "TMPDIR=/dev/shm",
            "rust:1-bookworm", "/usr/bin/timeout", "-s", "KILL", "10", "/usr/bin/python3", "-I", "-B", "-c", runner,
        ],
        input=program, encoding="utf-8", timeout=20, stdout=subprocess.DEVNULL,
    )
    if result.returncode not in (0, 42):
        raise RuntimeError(f"HumanEval container failed with exit code {result.returncode}")
    return result.returncode == 0


def _categorical(task, indices, model, tokenizer, batch_size):
    @cache
    def letter_id(letter):
        ids = tokenizer.encode(letter)
        if len(ids) != 1:
            raise ValueError(f"Choice label {letter!r} must encode to a single token")
        return ids[0]

    bos = tokenizer.get_bos_token_id()
    device = model.get_device()
    prepared = []
    for index in indices:
        example = task[index]
        prompt = tokenizer.render_for_completion(example)
        choices = [letter_id(letter) for letter in example["letters"]]
        prepared.append((index, example, prompt, choices))
    # Sort after sampling so variants see identical examples with little padding.
    prepared.sort(key=lambda row: len(row[2]))
    for start in range(0, len(prepared), batch_size):
        batch = prepared[start:start + batch_size]
        width = len(batch[-1][2])
        padded = [prompt + [bos] * (width - len(prompt)) for _, _, prompt, _ in batch]
        answers = [len(prompt) - 1 for _, _, prompt, _ in batch]
        # ARC has variable choice counts. Repeating option zero cannot win a first-index argmax.
        options = max(len(choices) for _, _, _, choices in batch)
        choices = [ids + [ids[0]] * (options - len(ids)) for _, _, _, ids in batch]
        started = time.perf_counter()
        hidden = model._forward_hidden(torch.tensor(padded, dtype=torch.long, device=device))
        last = hidden[torch.arange(len(batch), device=device), torch.tensor(answers, device=device)]
        logits = model._compute_logits(last).gather(1, torch.tensor(choices, device=device)).cpu()
        predictions = logits.argmax(dim=1).tolist()
        del hidden, last
        # Charge each example its share of batch time and all padded positions.
        seconds = (time.perf_counter() - started) / len(batch)
        for (index, example, prompt, _), option, row in zip(batch, predictions, logits, strict=True):
            letters = example["letters"]
            answer = letters[option]
            yield {
                "index": index, "correct": bool(task.evaluate(example, answer)),
                "choice_logits": row[:len(letters)].tolist(),
                "gold_index": letters.index(example["messages"][-1]["content"]),
                "prompt_tokens": len(prompt), "generation_tokens": 0, "truncated": False,
                "forward_positions": width, "inference_seconds": seconds,
            }


def _generative(task, indices, model, tokenizer, batch_size, max_tokens):
    prepared = []
    for index in indices:
        example = task[index]
        prompt = tokenizer.render_for_completion(generative_eval_prompt(task, example))
        prepared.append((index, example, prompt))
    prepared.sort(key=lambda row: len(row[2]))
    for start in range(0, len(prepared), batch_size):
        batch = prepared[start:start + batch_size]
        prompts = [row[2] for row in batch]
        started = time.perf_counter()
        completions, positions = decode(model, tokenizer, prompts, max_tokens)
        seconds = (time.perf_counter() - started) / len(batch)
        for (index, example, prompt), completion in zip(batch, completions, strict=True):
            text = tokenizer.decode(completion)
            if isinstance(task, HumanEval):
                correct = _grade_humaneval(task.grading_program(example, text))
            else:
                correct = task.evaluate(example, text)
            yield {
                "index": index, "correct": bool(correct),
                "prompt_tokens": len(prompt), "generation_tokens": len(completion),
                "truncated": len(completion) == max_tokens,
                "forward_positions": positions // len(batch), "inference_seconds": seconds,
            }


@torch.inference_mode()
def evaluate(model, tokenizer, output_dir: Path, *, tasks: list[str], limit: int, batch_size: int,
             seed: int, max_tokens: int) -> dict:
    """Use the same seeded task indices across variants. A limit of -1 uses the full test splits."""
    if not tasks or len(set(tasks)) != len(tasks) or not set(tasks).issubset(ALL_TASKS):
        raise ValueError(f"Select distinct ChatCORE tasks from {ALL_TASKS}")
    if (limit != -1 and limit < 1) or batch_size < 1 or max_tokens < 1:
        raise ValueError("Require limit=-1 or a positive limit, positive batch_size and positive max_tokens")
    if ".." in output_dir.parts or any(p.is_symlink() for p in (output_dir, *output_dir.parents)):
        raise ValueError(f"Expected an owned output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "chat_summary.json"
    if summary_path.exists() or summary_path.is_symlink():
        raise FileExistsError(summary_path)
    summary = {
        "settings": {
            "tasks": tasks, "limit": limit, "batch_size": batch_size, "seed": seed,
            "max_tokens": max_tokens, "temperature": 0.0, "cache_layers": model.cache_layers,
        },
        "results": {}, "tasks": {}, "chatcore": None,
    }
    was_training = model.training
    device = model.get_device()
    model.eval()
    try:
        with (output_dir / "chat_items.jsonl").open("x", encoding="utf-8", buffering=1) as items:
            for name in tasks:
                task = build_task(name, pinned_mmlu=False)
                indices = list(range(len(task)))
                if 0 < limit < len(task):
                    random.Random(seed).shuffle(indices)
                    indices = indices[:limit]
                if task.eval_type == "categorical":
                    rows = _categorical(task, indices, model, tokenizer, batch_size)
                else:
                    rows = _generative(task, indices, model, tokenizer, batch_size, max_tokens)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                started = time.perf_counter()
                counts = {
                    "prompt_tokens": 0, "generation_tokens": 0, "truncated": 0,
                    "forward_positions": 0, "inference_seconds": 0.0,
                }
                passed = 0
                for row in rows:
                    items.write(json.dumps({"task": name, **row}, allow_nan=False) + "\n")
                    passed += row["correct"]
                    for key in counts:
                        counts[key] += row[key]
                accuracy = passed / len(indices)
                summary["tasks"][name] = {
                    "passed": passed, "total": len(indices), "available": len(task), "accuracy": accuracy,
                    "peak_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None,
                    "seconds": time.perf_counter() - started, **counts,
                }
                summary["results"][name] = accuracy
                summary["chatcore"] = compute_chatcore(summary["results"])
                with NamedTemporaryFile("w", dir=output_dir, encoding="utf-8", delete=False) as temp:
                    json.dump(summary, temp, indent=2, allow_nan=False)
                    temp.write("\n")
                Path(temp.name).replace(summary_path)
                print(f"{name} {passed}/{len(indices)} ({accuracy:.2%})", flush=True)
    finally:
        model.train(was_training)
    return summary
