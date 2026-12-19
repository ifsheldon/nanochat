"""CLI contracts and a local one-update mixed-episode SFT workflow."""

import json

import pytest
import torch

from scripts import rlm_sft


MIX = "1x3:1,2x2:1,3x1:1"


@pytest.mark.parametrize("provided,missing", [
    (["--episode-mix", MIX], "--loss-weighting"),
    (["--loss-weighting", "microbatch"], "--episode-mix"),
])
def test_both_selectors_are_required(provided, missing, capsys):
    with pytest.raises(SystemExit) as exc:
        rlm_sft.parse_args(provided)
    assert exc.value.code == 2
    assert missing in capsys.readouterr().err


def test_loss_weighting_enum_order_and_help_highlight_recommended_default(capsys):
    from nanochat.sft_training import LossWeighting

    assert tuple(m.value for m in LossWeighting) == ("global-token", "group-token", "microbatch")
    with pytest.raises(SystemExit) as exc:
        rlm_sft.parse_args(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "global-token,group-token,microbatch" in help_text
    assert "recommended default" in help_text


@pytest.mark.parametrize("extra", [
    ["--loss-weighting", "group-token"],
    ["--loss-weighting", "global-token", "--group-loss-weights", "1:0.1,2:0.2,3:0.7"],
    ["--loss-weighting", "microbatch", "--group-loss-weights", "1:0.1,2:0.2,3:0.7"],
    ["--loss-weighting", "group-token", "--group-loss-weights", "1:0.1,2:0.9"],
    ["--loss-weighting", "group-token", "--group-loss-weights", "1:0.1,2:0.2,4:0.7"],
    ["--loss-weighting", "group-token", "--group-loss-weights", "1:0.1,2:0.2,3:0.6"],
    ["--loss-weighting", "group-token", "--group-loss-weights", "1:0.1,2:-0.2,3:1.1"],
    ["--loss-weighting", "group-token", "--group-loss-weights", "1:nan,2:0.2,3:0.8"],
    ["--loss-weighting", "group-token", "--group-loss-weights", "1:inf,2:0.2,3:0.8"],
    ["--loss-weighting", "group-token", "--group-loss-weights", "1:0.1,1:0.2,3:0.7"],
    ["--loss-weighting", "group-token", "--group-loss-weights", "0:0.1,2:0.2,3:0.7"],
    ["--loss-weighting", "group-token", "--group-loss-weights", "1=0.1,2=0.2,3=0.7"],
])
def test_invalid_weighting_is_an_argument_error(extra, capsys):
    with pytest.raises(SystemExit) as exc:
        rlm_sft.parse_args(["--episode-mix", MIX, *extra])
    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_parser_resolves_typed_inputs_without_fixed_shape_arguments():
    from nanochat.sft_dataloader import EpisodeShape
    from nanochat.sft_training import LossWeighting, SFTLossConfig

    args = rlm_sft.parse_args([
        "--episode-mix", "3x1:1,1x3:1,2x2:1", "--loss-weighting", "group-token",
        "--group-loss-weights", "3:0.7,1:0.1,2:0.2",
    ])
    assert args.episode_mix == (EpisodeShape(1, 3, 1), EpisodeShape(2, 2, 1), EpisodeShape(3, 1, 1))
    assert args.loss_config == SFTLossConfig(LossWeighting.GROUP_TOKEN, {1: 0.1, 2: 0.2, 3: 0.7})
    assert not {"cycles", "device_batch_size", "loss_weighting", "group_loss_weights"} & vars(args).keys()


class LocalConversations:
    """Avoid remote task downloads while preserving actual conversation packing."""

    def __init__(self, **kwargs):
        self.conversations = [
            ([0, 1, 2, 3, 4], [0, 0, 1, 1, 1]),
            (list(range(9)), [0, 0, 1, 1, 1, 1, 1, 1, 1]),
            (list(range(13)), [0, *([1] * 12)]),
        ]

    def __len__(self):
        return len(self.conversations)

    def __getitem__(self, index):
        return self.conversations[index]


class LocalTokenizer:
    def get_bos_token_id(self):
        return 0

    def render_conversation(self, conversation, max_tokens=None):
        ids, mask = conversation
        return ids[:max_tokens], mask[:max_tokens]


@pytest.fixture
def local_pretraining(monkeypatch):
    from nanochat.rlm import RecurrentGPT, RLMConfig
    from nanochat import rlm_inference
    from tasks import gsm8k, mmlu, smoltalk

    torch.manual_seed(29)
    model = RecurrentGPT(RLMConfig(
        sequence_len=9, text_length=4, memory_tokens=2, vocab_size=32,
        n_layer=2, n_head=2, n_kv_head=2, n_embd=24, window_pattern="L",
    ))
    model.init_weights()
    with torch.no_grad():
        model.lm_head.weight.normal_(std=0.2)
    tokenizer = LocalTokenizer()
    metadata = {
        "training_config": {
            "total_batch_size": 40, "embedding_lr": 0.2, "unembedding_lr": 0.004,
            "matrix_lr": 0.02, "scalar_lr": 0.5,
        },
        "memory_contract": {"gradient_horizon": 4, "layout": "memory_eom_text_summary"},
    }
    monkeypatch.setattr(rlm_inference, "load_rlm_checkpoint", lambda *_: (model, tokenizer, metadata))
    monkeypatch.setattr(rlm_inference, "tokenizer_fingerprint", lambda: "local-tokenizer")
    monkeypatch.setattr(smoltalk, "SmolTalk", LocalConversations)
    monkeypatch.setattr(mmlu, "MMLU", LocalConversations)
    monkeypatch.setattr(gsm8k, "GSM8K", LocalConversations)
    monkeypatch.setattr("tasks.humaneval.PythonCompletion", list)
    monkeypatch.delenv("NANOCHAT_MIN_SYSTEM_AVAILABLE_GB", raising=False)
    monkeypatch.delenv("NANOCHAT_CHECKPOINT_RESERVE_GB", raising=False)
    # Preserve the optimizer's compiled fullgraph functions without building
    # machine code for this small CPU integration fixture.
    with torch._dynamo.config.patch(debug_backend_override=">=0:eager", disable=False):
        yield model, tokenizer, metadata


def local_args(tmp_path, mode="global-token", *extra):
    weights = ["--group-loss-weights", "1:0.1,2:0.2,3:0.7"] if mode == "group-token" else []
    args = rlm_sft.parse_args([
        "--checkpoint-dir", str(tmp_path / "source"), "--step", "7",
        "--output-dir", str(tmp_path / "sft"), "--device-type", "cpu",
        "--episode-mix", MIX, "--loss-weighting", mode, *weights,
        "--num-iterations", "1", "--load-optimizer", "0", "--no-compile",
        "--eval-every", "-1", "--eval-batches", "3", "--save-every", "-1", *extra,
    ])
    args.output_dir.mkdir()
    return args


@pytest.mark.parametrize("override", [None, 20, 80])
def test_budget_must_equal_one_complete_pattern(local_pretraining, tmp_path, override):
    _, _, metadata = local_pretraining
    extra = [] if override is None else ["--total-batch-size", str(override)]
    if override is None:
        metadata["training_config"]["total_batch_size"] = 80
    args = local_args(tmp_path, "microbatch", *extra)
    with pytest.raises(ValueError, match="must equal.*40"):
        rlm_sft.run(args)
    assert not (args.output_dir / "run.json").exists()


def test_single_cycle_only_episode_mix_is_rejected_by_cli(capsys):
    with pytest.raises(SystemExit) as exc:
        rlm_sft.parse_args(["--episode-mix", "1x4:1", "--loss-weighting", "global-token"])
    assert exc.value.code == 2
    assert "multi-cycle" in capsys.readouterr().err


def test_sft_uses_unscaled_base_lrs_matching_chat_sft(local_pretraining, tmp_path, monkeypatch):
    model, _, _ = local_pretraining
    recorded = {}
    orig_setup = model.setup_optimizer

    def spy_setup(**kwargs):
        recorded["setup_kwargs"] = kwargs
        opt = orig_setup(**kwargs)
        recorded["optimizer"] = opt
        return opt

    monkeypatch.setattr(model, "setup_optimizer", spy_setup)
    args = local_args(tmp_path, "global-token")
    rlm_sft.run(args)
    assert recorded["setup_kwargs"] == {
        "embedding_lr": 0.2,
        "unembedding_lr": 0.004,
        "matrix_lr": 0.02,
        "scalar_lr": 0.5,
        "weight_decay": 0.0,
    }
    matrix_groups = [g for g in recorded["optimizer"].param_groups if g["kind"] == "muon"]
    assert all(g["initial_lr"] == pytest.approx(0.02 * 0.8) for g in matrix_groups)


def test_eval_batches_defaults_to_pattern_and_avoids_stale_checkpoint_val_loss(local_pretraining, tmp_path):
    parsed = rlm_sft.parse_args(["--episode-mix", MIX, "--loss-weighting", "global-token"])
    assert parsed.eval_batches is None

    # Intermediate save at step 1 with --eval-every 5 evaluates fresh val_loss for step 1.
    out_fresh = tmp_path / "fresh"
    out_fresh.mkdir()
    fresh_args = rlm_sft.parse_args([
        "--checkpoint-dir", str(tmp_path / "source"), "--step", "7",
        "--output-dir", str(out_fresh), "--device-type", "cpu",
        "--episode-mix", MIX, "--loss-weighting", "global-token",
        "--num-iterations", "2", "--load-optimizer", "0", "--no-compile",
        "--eval-every", "5", "--save-every", "1",
    ])
    rlm_sft.run(fresh_args)
    run_cfg = json.loads((out_fresh / "run.json").read_text())["sft_config"]
    assert run_cfg["eval_batches"] == 3
    meta1_fresh = json.loads((out_fresh / "checkpoints" / "meta_000001.json").read_text())
    meta2_fresh = json.loads((out_fresh / "checkpoints" / "meta_000002.json").read_text())
    assert meta1_fresh["val_loss"] is not None
    assert meta2_fresh["val_loss"] is not None and meta2_fresh["val_loss"] != meta1_fresh["val_loss"]

    # Intermediate save with --eval-every -1 records None instead of stale val_loss.
    out_disabled = tmp_path / "disabled"
    out_disabled.mkdir()
    disabled_args = rlm_sft.parse_args([
        "--checkpoint-dir", str(tmp_path / "source"), "--step", "7",
        "--output-dir", str(out_disabled), "--device-type", "cpu",
        "--episode-mix", MIX, "--loss-weighting", "global-token",
        "--num-iterations", "2", "--load-optimizer", "0", "--no-compile",
        "--eval-every", "-1", "--save-every", "1",
    ])
    rlm_sft.run(disabled_args)
    meta1_disabled = json.loads((out_disabled / "checkpoints" / "meta_000001.json").read_text())
    assert meta1_disabled["val_loss"] is None


@pytest.mark.parametrize("mode", ["global-token", "group-token", "microbatch"])
def test_one_update_logs_selected_objective_and_checkpoint_contract(local_pretraining, tmp_path, monkeypatch, mode):
    from nanochat.rlm_sft import sft_episode_loss
    from nanochat.sft_dataloader import sft_mixed_episode_loader
    from tasks import smoltalk

    model, tokenizer, _ = local_pretraining
    base_convs = LocalConversations().conversations
    exact_fit_convs = [base_convs[0]] * 3 + [base_convs[1]] * 2 + [base_convs[2]]

    class ExactTrainOrValConversations:
        def __init__(self, split="train", **kwargs):
            self.conversations = exact_fit_convs if split == "train" else base_convs

        def __len__(self):
            return len(self.conversations)

        def __getitem__(self, index):
            return self.conversations[index]

    monkeypatch.setattr(smoltalk, "SmolTalk", ExactTrainOrValConversations)
    args = local_args(tmp_path, mode, "--eval-every", "1", "--eval-batches", "2", "--mmlu-epochs", "0", "--gsm8k-epochs", "0")
    expected_loader = sft_mixed_episode_loader(
        exact_fit_convs, tokenizer, 4, args.episode_mix, torch.device("cpu"),
    )
    losses, targets = [], []
    with torch.no_grad():
        for shape in args.episode_mix:
            inputs, batch_targets, _ = next(expected_loader)
            loss, _, counts = sft_episode_loss(model.forward_cycle, inputs.long(), batch_targets, 4, shape.cycles)
            losses.append(loss.item())
            targets.append(counts.sum().item())
    assert targets == [9, 16, 14]
    expected_token_loss = sum(loss * count for loss, count in zip(losses, targets)) / 39
    if mode == "global-token":
        expected_objective = expected_token_loss
        assert expected_objective == pytest.approx(expected_token_loss, abs=1e-6)
    elif mode == "microbatch":
        expected_objective = sum(losses) / 3
        assert abs(expected_objective - expected_token_loss) > 1e-3
    else:
        expected_objective = sum(loss * weight for loss, weight in zip(losses, (0.1, 0.2, 0.7)))
        assert abs(expected_objective - expected_token_loss) > 1e-3
    before = model.lm_head.weight.detach().clone()

    rlm_sft.run(args)

    [metrics] = [json.loads(line) for line in (args.output_dir / "updates.jsonl").read_text().splitlines()]
    assert metrics["loss"] == pytest.approx(expected_objective, abs=1e-5)
    assert metrics["token_loss"] == pytest.approx(expected_token_loss, abs=1e-5)
    assert metrics["supervised_targets"] == 39
    assert metrics["allocated_text_positions"] == 40
    assert metrics["non_padding_text_positions"] == 40
    assert metrics["text_positions_per_second"] == pytest.approx(40 / metrics["duration_seconds"])
    assert metrics["completed_updates"] == 1
    assert not torch.equal(before, model.lm_head.weight)
    for cycles, loss, count in zip((1, 2, 3), losses, targets):
        group = metrics["episode_groups"][str(cycles)]
        assert group["loss"] == pytest.approx(loss, abs=1e-5)
        assert group["supervised_targets"] == count
        assert len(group["cycle_losses"]) == cycles
        assert sum(group["cycle_supervised_targets"]) == count
    run = json.loads((args.output_dir / "run.json").read_text())
    assert run["accumulation_steps"] == 3
    assert run["sft_config"]["total_batch_size"] == 40
    assert run["sft_config"]["episode_mix"] == [
        {"cycles": 1, "batch_size": 3, "microbatches": 1},
        {"cycles": 2, "batch_size": 2, "microbatches": 1},
        {"cycles": 3, "batch_size": 1, "microbatches": 1},
    ]
    assert run["sft_config"]["loss_weighting"] == mode
    assert run["sft_config"]["group_loss_weights"] == (
        {"1": 0.1, "2": 0.2, "3": 0.7} if mode == "group-token" else None
    )
    checkpoint = json.loads((args.output_dir / "checkpoints" / "meta_000001.json").read_text())
    assert checkpoint["run_contract"] == run
    assert checkpoint["memory_contract"]["gradient_horizons"] == [1, 2, 3]
    assert "gradient_horizon" not in checkpoint["memory_contract"]
    # eval-batches counts microbatches, even when it stops mid-pattern.
    validation = sft_mixed_episode_loader(
        [c for _ in range(3) for c in base_convs], tokenizer, 4, args.episode_mix, torch.device("cpu"), allow_wrap=False,
    )
    validation_sum = 0.0
    with torch.no_grad():
        for cycles in (1, 2):
            inputs, batch_targets, _ = next(validation)
            _, sums, _ = sft_episode_loss(model.forward_cycle, inputs.long(), batch_targets, 4, cycles)
            validation_sum += sums.sum().item()
    assert checkpoint["val_loss"] == pytest.approx(validation_sum / 25, abs=1e-5)
    assert (args.output_dir / "checkpoints" / "optim_000001_rank0.pt").is_file()
    result = json.loads((args.output_dir / "result.json").read_text())
    assert result["status"] == "completed" and result["completed_updates"] == 1


@pytest.mark.parametrize("initial_limit", [8, 64])
@pytest.mark.parametrize("mix,budget", [(MIX, 40), ("4x8:1,12x2:1,24x1:1", 320)])
def test_compiled_training_and_validation_keep_all_episode_variants(local_pretraining, tmp_path, monkeypatch, initial_limit, mix, budget):
    from tasks import gsm8k, mmlu, smoltalk

    if mix == "4x8:1,12x2:1,24x1:1":
        # Provide enough unique conversations covering 4c, 12c, and 24c without validation wrapping.
        class LargeLocalConversations:
            def __init__(self, **kwargs):
                self.conversations = (
                    [([0, *[1 + (i % 31) for i in range(16)]], [0, *([1] * 16)])] * 8
                    + [([0, *[1 + (i % 31) for i in range(48)]], [0, *([1] * 48)])] * 2
                    + [([0, *[1 + (i % 31) for i in range(96)]], [0, *([1] * 96)])] * 1
                )

            def __len__(self):
                return len(self.conversations)

            def __getitem__(self, index):
                return self.conversations[index]

        for mod, cls_name in ((smoltalk, "SmolTalk"), (mmlu, "MMLU"), (gsm8k, "GSM8K")):
            monkeypatch.setattr(mod, cls_name, LargeLocalConversations)

    args = local_args(tmp_path, "microbatch", "--compile", "--eval-every", "1",
                      "--episode-mix", mix, "--total-batch-size", str(budget))
    torch._dynamo.reset()
    # Dynamo still traces every graph; its built-in eager backend avoids a costly
    # machine-code build while enforcing the same specialization cache limits.
    with torch._dynamo.config.patch(
        recompile_limit=initial_limit, fail_on_recompile_limit_hit=True,
        debug_backend_override=">=0:eager", disable=False,
    ):
        rlm_sft.run(args)
        assert torch._dynamo.config.recompile_limit >= initial_limit
    result = json.loads((args.output_dir / "result.json").read_text())
    assert result["completed_updates"] == 1 and result["val_loss"] > 0
    torch._dynamo.reset()


def test_disabling_eval_skips_val_dataset_construction_and_final_eval(local_pretraining, tmp_path, monkeypatch):
    from tasks import gsm8k, mmlu, smoltalk

    class NoTestSplitConversations(LocalConversations):
        def __init__(self, split="train", **kwargs):
            if split == "test":
                raise AssertionError("Validation dataset should not be constructed when --eval-every -1")
            super().__init__(**kwargs)

    for mod, cls_name in ((smoltalk, "SmolTalk"), (mmlu, "MMLU"), (gsm8k, "GSM8K")):
        monkeypatch.setattr(mod, cls_name, NoTestSplitConversations)

    args = local_args(tmp_path, "global-token", "--num-iterations", "2", "--save-every", "1")
    rlm_sft.run(args)

    meta2 = json.loads((args.output_dir / "checkpoints" / "meta_000002.json").read_text())
    assert meta2["step"] == 2
    assert meta2["val_loss"] is None
    result = json.loads((args.output_dir / "result.json").read_text())
    assert result["status"] == "completed"
    assert result["completed_updates"] == 2
    assert result["val_loss"] is None
    assert result["min_val_loss"] is None


def test_eval_enabled_on_final_interval_runs_single_final_evaluation(local_pretraining, tmp_path, monkeypatch):
    from nanochat import rlm_sft as rlm_sft_mod

    eval_steps = []
    orig_eval = rlm_sft_mod.evaluate_sft_loss

    def spy_eval(*args, **kwargs):
        val = orig_eval(*args, **kwargs)
        eval_steps.append(val)
        return val

    monkeypatch.setattr(rlm_sft_mod, "evaluate_sft_loss", spy_eval)
    args = local_args(tmp_path, "global-token", "--num-iterations", "2", "--eval-every", "2", "--save-every", "2")
    rlm_sft.run(args)

    # Once at step 0, once at step 2 (final step on interval): never twice at step 2.
    assert len(eval_steps) == 2
    meta2 = json.loads((args.output_dir / "checkpoints" / "meta_000002.json").read_text())
    result = json.loads((args.output_dir / "result.json").read_text())
    assert meta2["val_loss"] == pytest.approx(eval_steps[-1])
    assert result["min_val_loss"] == pytest.approx(min(eval_steps))


def test_cli_epoch_wrapping_and_actual_allocated_throughput(local_pretraining, tmp_path, monkeypatch):
    from tasks import smoltalk

    base_convs = LocalConversations().conversations
    # Exact 1-update training epoch so num_iterations=2 wraps cleanly into epoch 2.
    class ExactOneEpochSmolTalk:
        def __init__(self, **kwargs):
            self.conversations = [base_convs[0]] * 3 + [base_convs[1]] * 2 + [base_convs[2]]

        def __len__(self):
            return len(self.conversations)

        def __getitem__(self, index):
            return self.conversations[index]

    monkeypatch.setattr(smoltalk, "SmolTalk", ExactOneEpochSmolTalk)
    args = local_args(tmp_path, "global-token", "--num-iterations", "2", "--mmlu-epochs", "0", "--gsm8k-epochs", "0")
    rlm_sft.run(args)

    rows = [json.loads(line) for line in (args.output_dir / "updates.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows] == [1, 2]
    assert rows[-1]["progress"] == pytest.approx(1.0)
    assert rows[-1]["allocated_text_positions"] == 40
    assert rows[-1]["non_padding_text_positions"] == 40
    assert rows[-1]["text_positions_per_second"] == pytest.approx(40 / rows[-1]["duration_seconds"])


@pytest.mark.parametrize("bad_flag", [
    ["--eval-every", "0"],
    ["--eval-every", "-2"],
    ["--save-every", "0"],
    ["--save-every", "-2"],
    ["--eval-batches", "0"],
    ["--eval-batches", "-1"],
    ["--total-batch-size", "0"],
    ["--total-batch-size", "-4"],
    ["--mmlu-epochs", "-1"],
    ["--gsm8k-epochs", "-1"],
    ["--load-optimizer", "-1"],
    ["--load-optimizer", "2"],
    ["--embedding-lr", "-0.1"],
    ["--unembedding-lr", "nan"],
    ["--matrix-lr", "inf"],
    ["--scalar-lr", "-1e-5"],
    ["--init-lr-frac", "0"],
    ["--init-lr-frac", "1.1"],
    ["--init-lr-frac", "nan"],
    ["--max-grad-norm", "0"],
    ["--max-grad-norm", "-1"],
    ["--max-grad-norm", "inf"],
    ["--warmup-ratio", "-0.1"],
    ["--warmdown-ratio", "1.1"],
    ["--warmup-ratio", "0.6", "--warmdown-ratio", "0.5"],
    ["--final-lr-frac", "-0.1"],
    ["--final-lr-frac", "1.1"],
    ["--final-lr-frac", "nan"],
])
def test_parse_args_rejects_invalid_cadences_repeats_flags_and_rates(bad_flag, capsys):
    with pytest.raises(SystemExit) as exc:
        rlm_sft.parse_args(["--episode-mix", MIX, "--loss-weighting", "global-token", *bad_flag])
    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_parse_args_accepts_zero_repeats_and_zero_learning_rates():
    args = rlm_sft.parse_args([
        "--episode-mix", MIX, "--loss-weighting", "global-token",
        "--mmlu-epochs", "0", "--gsm8k-epochs", "0",
        "--embedding-lr", "0", "--unembedding-lr", "0", "--matrix-lr", "0", "--scalar-lr", "0",
    ])
    assert args.mmlu_epochs == 0 and args.gsm8k_epochs == 0
    assert (args.embedding_lr, args.unembedding_lr, args.matrix_lr, args.scalar_lr) == (0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize("bad_lr", [-0.1, float("nan"), float("inf")])
def test_inherited_nonfinite_or_negative_lr_is_rejected(local_pretraining, tmp_path, bad_lr):
    _, _, metadata = local_pretraining
    metadata["training_config"]["matrix_lr"] = bad_lr
    args = local_args(tmp_path, "global-token")
    with pytest.raises(ValueError, match="matrix_lr must be finite and nonnegative"):
        rlm_sft.run(args)


def test_sft_default_selector_loads_newer_latest_with_matching_optimizer_from_single_open(tmp_path, monkeypatch):
    from dataclasses import asdict
    from nanochat import rlm_inference
    from nanochat.optim import MuonAdamW
    from nanochat.rlm import RecurrentGPT, RLMConfig
    from nanochat.rlm_checkpoints import save_numbered_checkpoint
    from nanochat.rlm_latest import LatestCheckpoint
    from tasks import gsm8k, mmlu, smoltalk

    monkeypatch.delenv("NANOCHAT_MIN_SYSTEM_AVAILABLE_GB", raising=False)
    monkeypatch.delenv("NANOCHAT_CHECKPOINT_RESERVE_GB", raising=False)
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    tokenizer_path = tmp_path / "tokenizer" / "tokenizer.pkl"
    tokenizer_path.parent.mkdir()
    tokenizer_path.write_bytes(b"sft selector tokenizer")
    tok_sha = rlm_inference.tokenizer_fingerprint()

    class _Tok(LocalTokenizer):
        def get_vocab_size(self):
            return 32

    tok = _Tok()
    monkeypatch.setattr(rlm_inference, "get_tokenizer", lambda: tok)
    monkeypatch.setattr(smoltalk, "SmolTalk", LocalConversations)
    monkeypatch.setattr(mmlu, "MMLU", LocalConversations)
    monkeypatch.setattr(gsm8k, "GSM8K", LocalConversations)
    monkeypatch.setattr("tasks.humaneval.PythonCompletion", list)

    def make_ckpt(step, fill_val):
        torch.manual_seed(100 + step)
        m = RecurrentGPT(RLMConfig(
            sequence_len=9, text_length=4, memory_tokens=2, vocab_size=32,
            n_layer=2, n_head=2, n_kv_head=2, n_embd=24, window_pattern="L",
        ))
        m.init_weights()
        with torch.no_grad():
            m.summary_embedding.fill_(fill_val)
        opt = m.setup_optimizer(
            embedding_lr=0.2, unembedding_lr=0.004, matrix_lr=0.02, scalar_lr=0.5, weight_decay=0.15,
        )
        x = torch.randint(0, 32, (1, 8))
        y = torch.randint(0, 32, (1, 8))
        m(x, y).backward()
        opt.step()
        opt.zero_grad()
        # Simulate step count matching `step` in AdamW state
        for st in opt.state.values():
            if "step" in st:
                st["step"] = step
        tcfg = {
            "total_batch_size": 40, "device_batch_size": 1, "cycles": 2,
            "embedding_lr": 0.2, "unembedding_lr": 0.004, "matrix_lr": 0.02, "scalar_lr": 0.5,
        }
        mcfg = asdict(m.config)
        meta = {
            "model_type": "rlm", "step": step,
            "model_config": mcfg, "training_config": tcfg,
            "text_tokens": 40 * step, "supervised_tokens": 50 * step, "internal_positions": 60 * step,
            "tokenizer_sha256": tok_sha,
            "dataloader_state_dict": {"epoch": 1, "pq_idx": 0, "rg_idx": step, "global_rg_idx": step},
            "rng_state": {"cpu": torch.get_rng_state().tolist(), "cuda": None},
            "memory_contract": {"gradient_horizon": 2}, "data_resume": "approximate_row_group",
            "run_contract": {
                "model_config": mcfg, "training_config": tcfg,
                "tokenizer_sha256": tok_sha, "device_type": "cpu",
            },
        }
        return m.state_dict(), opt.state_dict(), meta

    ckpt_dir = tmp_path / "pretrain_checkpoints"
    ckpt_dir.mkdir()
    save_numbered_checkpoint(ckpt_dir, 2, *make_ckpt(2, 0.1))
    latest = LatestCheckpoint(ckpt_dir)
    latest.save(*make_ckpt(4, 0.7))

    opens = []
    orig_load_cpu_mapped = LatestCheckpoint.load_cpu_mapped

    def spy_load_cpu_mapped(self, *, require_owner=True):
        opens.append(require_owner)
        return orig_load_cpu_mapped(self, require_owner=require_owner)

    monkeypatch.setattr(LatestCheckpoint, "load_cpu_mapped", spy_load_cpu_mapped)

    observed = {}
    orig_step = MuonAdamW.step

    def spy_opt_step(self, *args, **kwargs):
        observed["muon_wds"] = [g["weight_decay"] for g in self.param_groups if g["kind"] == "muon"]
        observed["adam_steps"] = [v["step"] for v in self.state.values() if "step" in v]
        return orig_step(self, *args, **kwargs)

    monkeypatch.setattr(MuonAdamW, "step", spy_opt_step)

    args = rlm_sft.parse_args([
        "--checkpoint-dir", str(ckpt_dir),
        "--output-dir", str(tmp_path / "sft_out"), "--device-type", "cpu",
        "--episode-mix", MIX, "--loss-weighting", "global-token",
        "--num-iterations", "1", "--load-optimizer", "1", "--no-compile",
        "--eval-every", "-1", "--eval-batches", "3", "--save-every", "-1",
    ])
    args.output_dir.mkdir()
    with torch._dynamo.config.patch(debug_backend_override=">=0:eager", disable=False):
        rlm_sft.run(args)

    assert opens == [False]  # Single open of latest.pt!
    run_info = json.loads((args.output_dir / "run.json").read_text())
    assert run_info["source_checkpoint"] == {
        "dir": str(ckpt_dir), "step": 4, "optimizer": str(latest.path),
    }
    assert observed["muon_wds"] and all(wd == 0.0 for wd in observed["muon_wds"])
    assert any(s == 4 for s in observed["adam_steps"])
