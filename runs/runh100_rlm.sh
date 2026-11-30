#!/usr/bin/env bash
# H100 preparation, ordered capacity probes, and training on --num-gpus {1,2,4}.
# See dev/RLM-training/pretrain/h100/H100_RLM.md.
set -euo pipefail
caller_pwd="$(pwd -P)"
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$repo_root"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
# Resolve cache locations with the standard library before uv can download.
# argparse handles --help anywhere without importing Torch or invoking uv.
exec python3 - "$caller_pwd" "$@" <<'PY'
import os
from pathlib import Path
import shutil
import sys

from nanochat.paths import configure_runtime_paths, get_run_dir
from scripts.h100_rlm import checked_path, parse_args

PATH_FLAGS = ("--assets", "--model-profile", "--output-dir", "--datasets-dir")


def anchor_path(caller_dir, raw):
    if raw == "":
        return str(caller_dir)
    path = Path(raw)
    if path.expanduser().is_absolute():
        return raw
    return str(caller_dir / path)


def rewrite_argv(caller_dir, argv):
    rewritten = []
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument == "--":
            rewritten.extend(argv[index:])
            break
        if argument in PATH_FLAGS:
            rewritten.append(argument)
            if index + 1 < len(argv) and not argv[index + 1].startswith("-"):
                rewritten.append(anchor_path(caller_dir, argv[index + 1]))
                index += 2
            else:
                index += 1
            continue
        matched = next((flag for flag in PATH_FLAGS if argument.startswith(flag + "=")), None)
        if matched is not None:
            _, value = argument.split("=", 1)
            rewritten.append(f"{matched}={anchor_path(caller_dir, value)}")
            index += 1
            continue
        rewritten.append(argument)
        index += 1
    return rewritten


caller_dir = Path(sys.argv[1])
argv = rewrite_argv(caller_dir, sys.argv[2:])
uv_cache = os.environ.get("UV_CACHE_DIR")
if uv_cache:
    os.environ["UV_CACHE_DIR"] = anchor_path(caller_dir, uv_cache)
args = parse_args(argv)
run_dir = checked_path(args.output_dir or get_run_dir(args.run_name), directory=True, must_exist=False)
configure_runtime_paths(run_dir)
uv = shutil.which("uv")
if uv is None:
    raise SystemExit("uv is required. Install it using https://docs.astral.sh/uv/getting-started/installation/ and rerun this command.")
os.execvpe(uv, [
    uv, "run", "--locked", "--python", "3.10.21", "--extra", "gpu", "--no-default-groups",
    "python", "-m", "scripts.h100_rlm", *argv,
], os.environ)
PY
