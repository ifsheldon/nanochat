"""Shell entrypoints resolve safe run storage before dependencies or training."""

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest


def test_shell_setup_quotes_paths_and_captures_both_streams_in_run_logs(tmp_path):
    helper = Path(__file__).resolve().parents[1] / "runs" / "_common.sh"
    run = tmp_path / "run with $(touch UNEXPECTED_COMMAND_EXECUTION)"
    shared = tmp_path / "shared data"
    environment = {key: value for key, value in os.environ.items() if key not in (
        "TORCH_HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH",
        "HF_HUB_CACHE", "TIKTOKEN_CACHE_DIR", "WANDB_DIR", "WANDB_CACHE_DIR", "WANDB_DATA_DIR",
    )}
    environment.update({"NANOCHAT_BASE_DIR": str(run), "NANOCHAT_DATASETS_DIR": str(shared)})
    script = '''source "$1" test-run 8 || exit $?
python3 -c 'import json, os; print(json.dumps({name: os.environ[name] for name in ("NANOCHAT_BASE_DIR", "NANOCHAT_DATASETS_DIR", "NANOCHAT_TRAIN_SHARDS", "TORCHINDUCTOR_CACHE_DIR", "WANDB_DIR")}))'
echo captured-error >&2
'''
    result = subprocess.run(["bash", "-c", script, "bash", str(helper)], env=environment,
                            cwd=tmp_path, capture_output=True, text=True, check=True)
    state = json.loads(next(line for line in result.stdout.splitlines() if line.startswith("{")))
    assert state["NANOCHAT_BASE_DIR"] == str(run)
    assert state["NANOCHAT_DATASETS_DIR"] == str(shared)
    assert state["NANOCHAT_TRAIN_SHARDS"] == "8"
    assert state["TORCHINDUCTOR_CACHE_DIR"] == str(run / "cache" / "torchinductor")
    assert state["WANDB_DIR"] == str(run)
    logs = list((run / "logs").glob("test-run-*.log"))
    assert len(logs) == 1 and "captured-error" in logs[0].read_text()
    assert not (helper.parents[1] / "UNEXPECTED_COMMAND_EXECUTION").exists()


def test_shell_setup_rejects_symlinked_log_directory_before_writing(tmp_path):
    helper = Path(__file__).resolve().parents[1] / "runs" / "_common.sh"
    run, outside = tmp_path / "run", tmp_path / "outside"
    run.mkdir()
    outside.mkdir()
    (run / "logs").symlink_to(outside, target_is_directory=True)
    environment = dict(os.environ, NANOCHAT_BASE_DIR=str(run), NANOCHAT_DATASETS_DIR=str(tmp_path / "shared"))
    result = subprocess.run(["bash", "-c", 'source "$1" test-run || exit $?', "bash", str(helper)],
                            env=environment, capture_output=True, text=True)
    assert result.returncode != 0 and "must not be a symlink" in result.stderr
    assert not list(outside.iterdir())


@pytest.mark.parametrize(("tokenizer_state", "data_state", "expected_error"), [
    ("absent", "complete", None),
    ("complete", "complete", None),
    ("partial", "complete", "The run tokenizer is incomplete"),
    ("absent", "missing", "Shared ClimbMix data is unavailable"),
    ("complete", "validation_only", "requires training and validation shards"),
    ("absent", "selected_missing", "Selected ClimbMix shard is missing"),
    ("training_failure", "complete", "returned non-zero exit status"),
])
def test_scaling_sweep_prepares_run_tokenizer_before_training(tmp_path, tokenizer_state, data_state, expected_error):
    source = Path(__file__).resolve().parents[1]
    repo, run, shared = tmp_path / "repo", tmp_path / "run", tmp_path / "shared"
    for directory in (repo / "runs", repo / "nanochat", repo / "scripts", repo / ".venv" / "bin"):
        directory.mkdir(parents=True)
    for name in ("_common.sh", "scaling_laws.sh"):
        shutil.copyfile(source / "runs" / name, repo / "runs" / name)
    for name in ("paths.py", "dataset.py"):
        shutil.copyfile(source / "nanochat" / name, repo / "nanochat" / name)
    (repo / "nanochat" / "__init__.py").touch()
    (repo / "nanochat" / "common.py").write_text("from nanochat.paths import get_datasets_dir\n")

    # Stub only expensive commands; exercise the real shell and dataset selection.
    commands = repo / ".venv" / "bin"
    (commands / "python").write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} \"$@\"\n")
    (commands / "python").chmod(0o755)
    (commands / "activate").write_text(f"export PATH={shlex.quote(str(commands))}:\"$PATH\"\n")
    (commands / "torchrun").write_text("#!/bin/sh\necho Unexpected-training-command >&2\nexit 93\n")
    (commands / "column").write_text("#!/bin/sh\nexit 0\n")
    (commands / "torchrun").chmod(0o755)
    (commands / "column").chmod(0o755)
    (repo / "scripts" / "__init__.py").touch()
    (repo / "scripts" / "tok_train.py").write_text('''import json
import os
from pathlib import Path
import sys
run = Path(os.environ["NANOCHAT_BASE_DIR"])
(run / "tokenizer-command.json").write_text(json.dumps(sys.argv[1:]))
if os.environ.get("TOKENIZER_TRAINING_FAIL"):
    raise SystemExit(7)
(run / "tokenizer").mkdir()
for name in ("tokenizer.pkl", "token_bytes.pt"):
    (run / "tokenizer" / name).write_bytes(b"trained-tokenizer")
''')

    run.mkdir()
    if tokenizer_state in ("complete", "partial"):
        (run / "tokenizer").mkdir()
        (run / "tokenizer" / "tokenizer.pkl").write_bytes(b"existing-tokenizer")
        if tokenizer_state == "complete":
            (run / "tokenizer" / "token_bytes.pt").write_bytes(b"existing-token-bytes")
    if data_state != "missing":
        data = shared / "base_data_climbmix"
        data.mkdir(parents=True)
        (data / "shard_06542.parquet").touch()
        if data_state != "validation_only":
            (data / "shard_00000.parquet").touch()

    # Completed results skip the expensive sweep after preparation succeeds.
    results_dir = run / "scaling_laws_results_jan26"
    results_dir.mkdir()
    results_file = results_dir / "results.csv"
    completed = "".join(f"{flops},{depth},complete\n" for flops in ("1e18", "2.15e18", "4.64e18", "1e19")
                        for depth in (10, 12, 14, 16, 18, 20))
    results_file.write_text(completed)
    environment = dict(os.environ, NANOCHAT_BASE_DIR=str(run), NANOCHAT_DATASETS_DIR=str(shared))
    environment.pop("NANOCHAT_TRAIN_SHARDS", None)
    if data_state == "selected_missing":
        environment["NANOCHAT_TRAIN_SHARDS"] = "2"
    if tokenizer_state == "training_failure":
        environment["TOKENIZER_TRAINING_FAIL"] = "1"
    result = subprocess.run(["bash", str(repo / "runs" / "scaling_laws.sh")], env=environment,
                            capture_output=True, text=True, check=False)
    output = result.stdout + result.stderr
    assert "Unexpected-training-command" not in output
    assert results_file.read_text() == completed
    if expected_error is not None:
        assert result.returncode != 0 and expected_error in output
        assert "Scaling Laws Sweep Complete" not in output
    else:
        assert result.returncode == 0, output
        assert "Scaling Laws Sweep Complete" in output

    command_file = run / "tokenizer-command.json"
    if tokenizer_state in ("absent", "training_failure") and data_state == "complete":
        assert json.loads(command_file.read_text()) == ["--max-chars=2000000000", "--vocab-size=32768"]
        if tokenizer_state == "absent":
            assert (run / "tokenizer" / "tokenizer.pkl").read_bytes() == b"trained-tokenizer"
            assert (run / "tokenizer" / "token_bytes.pt").read_bytes() == b"trained-tokenizer"
    else:
        assert not command_file.exists()
    if tokenizer_state in ("complete", "partial"):
        assert (run / "tokenizer" / "tokenizer.pkl").read_bytes() == b"existing-tokenizer"


def _make_poisoned_checkout_and_uv_stub(tmp_path):
    checkout_b = tmp_path / "checkout B with spaces"
    (checkout_b / "nanochat").mkdir(parents=True)
    (checkout_b / "scripts").mkdir(parents=True)
    (checkout_b / "nanochat" / "__init__.py").touch()
    (checkout_b / "scripts" / "__init__.py").touch()
    (checkout_b / "nanochat" / "paths.py").write_text("raise AssertionError('Imported nanochat.paths from checkout B')\n")
    (checkout_b / "scripts" / "h100_rlm.py").write_text("raise AssertionError('Imported scripts.h100_rlm from checkout B')\n")
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    uv = binary_dir / "uv"
    uv.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} - \"$@\" <<'PY'\n"
        "import json, os, sys\n"
        "import nanochat.paths as paths\n"
        "import scripts.h100_rlm as launcher\n"
        "print(json.dumps({\n"
        "    'cwd': os.getcwd(),\n"
        "    'args': sys.argv[1:],\n"
        "    'uv_cache': os.environ.get('UV_CACHE_DIR'),\n"
        "    'paths_file': paths.__file__,\n"
        "    'launcher_file': launcher.__file__,\n"
        "    'default_run_dir': str(paths.get_run_dir()),\n"
        "    'default_datasets_dir': str(paths.get_datasets_dir()),\n"
        "}))\n"
        "PY\n"
    )
    uv.chmod(0o700)
    return checkout_b, binary_dir


@pytest.mark.parametrize("equals_form", [False, True])
@pytest.mark.parametrize("explicit_uv_cache", [False, True])
def test_h100_wrapper_from_other_checkout_anchors_caller_paths_and_imports_repo_a(tmp_path, equals_form, explicit_uv_cache):
    repo_a = Path(__file__).resolve().parents[1]
    checkout_b, binary_dir = _make_poisoned_checkout_and_uv_stub(tmp_path)
    environment = {key: value for key, value in os.environ.items() if key not in (
        "UV_CACHE_DIR", "HF_XET_CACHE", "NANOCHAT_BASE_DIR", "NANOCHAT_DATASETS_DIR", "NANOCHAT_RUN_NAME", "PYTHONPATH",
    )}
    environment["PATH"] = str(binary_dir) + os.pathsep + environment["PATH"]
    if explicit_uv_cache:
        environment["UV_CACHE_DIR"] = "rel uv cache"

    pairs = [
        ("--assets", "rel seed"),
        ("--model-profile", "rel profile.jsonc"),
        ("--output-dir", "rel run"),
        ("--datasets-dir", "rel data"),
    ]
    cli = ["--num-gpus", "1", "--total-batch-token-size", "1047552"]
    for flag, value in pairs:
        if equals_form:
            cli.append(f"{flag}={value}")
        else:
            cli.extend((flag, value))

    result = subprocess.run(
        ["bash", str(repo_a / "runs" / "runh100_rlm.sh"), *cli],
        cwd=checkout_b, env=environment, capture_output=True, text=True, check=True,
    )
    recorded = json.loads(result.stdout)
    assert Path(recorded["cwd"]) == repo_a
    assert Path(recorded["paths_file"]) == repo_a / "nanochat" / "paths.py"
    assert Path(recorded["launcher_file"]) == repo_a / "scripts" / "h100_rlm.py"
    expected_uv_cache = checkout_b / ("rel uv cache" if explicit_uv_cache else "rel run/cache/uv")
    assert recorded["uv_cache"] == str(expected_uv_cache)

    forwarded = recorded["args"]
    assert forwarded[:6] == ["run", "--locked", "--python", "3.10.21", "--extra", "gpu"]
    script_args = forwarded[forwarded.index("scripts.h100_rlm") + 1:]
    for flag, value in pairs:
        anchored = str(checkout_b / value)
        if equals_form:
            assert f"{flag}={anchored}" in script_args
        else:
            index = script_args.index(flag)
            assert script_args[index + 1] == anchored


def test_h100_wrapper_from_other_checkout_keeps_repo_a_defaults_when_omitted(tmp_path):
    repo_a = Path(__file__).resolve().parents[1]
    checkout_b, binary_dir = _make_poisoned_checkout_and_uv_stub(tmp_path)
    environment = {key: value for key, value in os.environ.items() if key not in (
        "UV_CACHE_DIR", "HF_XET_CACHE", "NANOCHAT_BASE_DIR", "NANOCHAT_DATASETS_DIR", "NANOCHAT_RUN_NAME", "PYTHONPATH",
    )}
    environment["PATH"] = str(binary_dir) + os.pathsep + environment["PATH"]
    result = subprocess.run(
        ["bash", str(repo_a / "runs" / "runh100_rlm.sh"), "--num-gpus", "1",
         "--assets", "rel-seed", "--model-profile", "rel-profile.jsonc", "--total-batch-token-size", "1047552"],
        cwd=checkout_b, env=environment, capture_output=True, text=True, check=True,
    )
    recorded = json.loads(result.stdout)
    assert Path(recorded["cwd"]) == repo_a
    assert recorded["uv_cache"] == str(repo_a / "training_run" / "pretrain-1" / "cache" / "uv")
    assert recorded["default_run_dir"] == str(repo_a / "training_run" / "pretrain-1")
    assert recorded["default_datasets_dir"] == str(repo_a / "datasets")


@pytest.mark.parametrize("kind", ["traversal", "symlink"])
@pytest.mark.parametrize("flag", ["--output-dir", "--assets", "--model-profile", "--datasets-dir"])
def test_h100_wrapper_preserves_traversal_and_symlink_rejections_from_caller_dir(tmp_path, kind, flag):
    from scripts.h100_rlm import checked_path, parse_args

    repo_a = Path(__file__).resolve().parents[1]
    checkout_b, binary_dir = _make_poisoned_checkout_and_uv_stub(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (checkout_b / "sym").symlink_to(outside, target_is_directory=True)
    bad_value = "../outside/target" if kind == "traversal" else "sym/target"
    environment = {key: value for key, value in os.environ.items() if key not in (
        "UV_CACHE_DIR", "HF_XET_CACHE", "NANOCHAT_BASE_DIR", "NANOCHAT_DATASETS_DIR", "NANOCHAT_RUN_NAME", "PYTHONPATH",
    )}
    environment["PATH"] = str(binary_dir) + os.pathsep + environment["PATH"]

    cli = ["--num-gpus", "1", "--total-batch-token-size", "1047552"]
    if flag != "--assets":
        cli.extend(["--assets", "ok-assets"])
    if flag != "--model-profile":
        cli.extend(["--model-profile", "ok-profile.jsonc"])
    cli.extend([flag, bad_value])

    result = subprocess.run(
        ["bash", str(repo_a / "runs" / "runh100_rlm.sh"), *cli],
        cwd=checkout_b, env=environment, capture_output=True, text=True, check=False,
    )
    expected_msg = "parent-directory traversal" if kind == "traversal" else "symlinks"
    if flag == "--output-dir":
        assert result.returncode != 0
        assert expected_msg in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        recorded = json.loads(result.stdout)
        script_args = recorded["args"][recorded["args"].index("scripts.h100_rlm") + 1:]
        parsed = parse_args(script_args)
        attr = flag.lstrip("-").replace("-", "_")
        with pytest.raises(ValueError, match=expected_msg):
            checked_path(getattr(parsed, attr), directory=flag in ("--assets", "--datasets-dir"), must_exist=False)


def test_h100_wrapper_handles_empty_values_flags_and_symlinked_caller_cwd(tmp_path):
    repo_a = Path(__file__).resolve().parents[1]
    checkout_b, binary_dir = _make_poisoned_checkout_and_uv_stub(tmp_path)
    real_cwd = tmp_path / "real_work"
    real_cwd.mkdir()
    symlink_cwd = tmp_path / "sym_work"
    symlink_cwd.symlink_to(real_cwd, target_is_directory=True)
    environment = {key: value for key, value in os.environ.items() if key not in (
        "UV_CACHE_DIR", "HF_XET_CACHE", "NANOCHAT_BASE_DIR", "NANOCHAT_DATASETS_DIR", "NANOCHAT_RUN_NAME", "PYTHONPATH",
    )}
    environment["PATH"] = str(binary_dir) + os.pathsep + environment["PATH"]

    # 1. Symlinked caller CWD uses physical path (pwd -P) so checked_path accepts clean relative args.
    ok_res = subprocess.run(
        ["bash", str(repo_a / "runs" / "runh100_rlm.sh"), "--num-gpus", "1",
         "--assets", "rel-assets", "--model-profile", "rel-prof.jsonc",
         "--output-dir", "rel-out", "--total-batch-token-size", "1047552"],
        cwd=symlink_cwd, env=environment, capture_output=True, text=True, check=True,
    )
    ok_args = json.loads(ok_res.stdout)["args"]
    assert ok_args[ok_args.index("--output-dir") + 1] == str(real_cwd / "rel-out")

    # 2. Empty --output-dir="" anchors to caller dir, never repo_a.
    empty_res = subprocess.run(
        ["bash", str(repo_a / "runs" / "runh100_rlm.sh"), "--num-gpus", "1",
         "--assets", "rel-assets", "--model-profile", "rel-prof.jsonc",
         "--output-dir=", "--total-batch-token-size", "1047552"],
        cwd=checkout_b, env=environment, capture_output=True, text=True, check=True,
    )
    empty_args = json.loads(empty_res.stdout)["args"]
    assert f"--output-dir={checkout_b}" in empty_args

    # 3. Missing value followed by --help still lets argparse report missing --assets value cleanly.
    help_res = subprocess.run(
        ["bash", str(repo_a / "runs" / "runh100_rlm.sh"), "--assets", "--help"],
        cwd=checkout_b, env=environment, capture_output=True, text=True, check=False,
    )
    assert help_res.returncode == 2
    assert "argument --assets: expected one argument" in help_res.stderr

    # 4. Abbreviated flags like --output are rejected cleanly (allow_abbrev=False).
    abbrev_res = subprocess.run(
        ["bash", str(repo_a / "runs" / "runh100_rlm.sh"), "--num-gpus", "1",
         "--assets", "rel-assets", "--model-profile", "rel-prof.jsonc",
         "--output", "rel-out", "--total-batch-token-size", "1047552"],
        cwd=checkout_b, env=environment, capture_output=True, text=True, check=False,
    )
    assert abbrev_res.returncode != 0
    assert "unrecognized arguments: --output rel-out" in abbrev_res.stderr
