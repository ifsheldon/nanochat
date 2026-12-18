"""Paired uncertainty calculations for the frozen checkpoint study."""

import math

import pytest

from scripts.loop_report import ALL_TASKS, chat_delta, choice_loss, loss_delta


def test_loss_interval_weights_assistant_targets_and_keeps_rows_paired():
    model = {"sums": [3., 9., 2.], "counts": [1, 6, 2]}
    baseline = {"sums": [2., 3., 0.], "counts": [1, 6, 2]}
    assert loss_delta(model, baseline) == {"delta": 1., "ci": [1., 1.]}
    model["counts"] = [6, 1, 2]
    with pytest.raises(ValueError, match="rows differ"):
        loss_delta(model, baseline)


def test_task_centering_and_discordant_pairs():
    model = {name: {0: True, 1: False} for name in ALL_TASKS}
    baseline = {name: {0: True, 1: False} for name in ALL_TASKS}
    assert chat_delta(model, baseline)["ci"] == [0., 0.]
    model["MMLU"] = {1: True, 0: False}
    result = chat_delta(model, baseline)
    assert result["tasks"]["MMLU"]["wins"] == result["tasks"]["MMLU"]["losses"] == 1
    assert result["ci"] == pytest.approx([-.2 / .75, .2 / .75])
    model["GSM8K"] = {0: False, 2: True}
    with pytest.raises(ValueError, match="indices"):
        chat_delta(model, baseline)


def test_temperature_control_preserves_tied_choice_loss():
    rows = [{"choice_logits": [2., 2., 2.], "gold_index": 1}, {"choice_logits": [1., 1.], "gold_index": 0}]
    assert choice_loss(rows, .7) == pytest.approx(math.log(6.) / 2)
