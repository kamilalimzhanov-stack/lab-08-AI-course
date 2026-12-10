"""The checkpoint: a round trip, and every way a file can be wrong."""

import json

import numpy as np
import pytest

import lab08_core as core
from shoplearn import agent, checkpoint


@pytest.fixture()
def learner(tmp_path):
    one = agent.fresh_learner(core.ShopParams(order_fixed_cost=200), 5)
    agent.train_days(one, 70)
    path = tmp_path / "state.json"
    checkpoint.save(path, one)
    return one, path


def test_a_round_trip_keeps_everything(learner):
    original, path = learner
    back = checkpoint.load(path)
    assert agent.q_sha256(back.q) == agent.q_sha256(original.q)
    assert np.array_equal(back.visits, original.visits)
    assert back.days_trained == original.days_trained
    assert back.state == original.state
    assert back.env.get_state()["rng"] == original.env.get_state()["rng"]
    assert back.seed == original.seed and back.params.order_fixed_cost == 200


def test_the_file_says_what_it_is(learner):
    _, path = learner
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["format"] == checkpoint.FORMAT
    assert payload["version"] == checkpoint.VERSION
    assert len(payload["q"]) == 11


def test_an_infinite_half_life_survives_the_round_trip(tmp_path):
    one = agent.fresh_learner(core.ShopParams(order_fixed_cost=0), 1, half_life=float("inf"))
    agent.train_days(one, 20)
    path = tmp_path / "inf.json"
    checkpoint.save(path, one)
    assert checkpoint.load(path).half_life == float("inf")


def test_a_missing_file_is_reported(tmp_path):
    with pytest.raises(checkpoint.CheckpointError, match="no checkpoint"):
        checkpoint.load(tmp_path / "nothing.json")


def test_a_truncated_file_is_reported(learner):
    _, path = learner
    text = path.read_text(encoding="utf-8")
    path.write_text(text[: len(text) // 2], encoding="utf-8")
    with pytest.raises(checkpoint.CheckpointError, match="damaged"):
        checkpoint.load(path)


def test_an_empty_file_is_reported(tmp_path):
    path = tmp_path / "empty.json"
    path.write_text("", encoding="utf-8")
    with pytest.raises(checkpoint.CheckpointError):
        checkpoint.load(path)


@pytest.mark.parametrize("change", [
    {"version": 99},
    {"format": "something-else"},
    {"fee": "200"},
    {"alpha": 0},
    {"epsilon": 1.5},
    {"days_trained": -1},
    {"half_life": -5},
    {"capacity": 0},
    {"visits": []},
    {"agent_rng": {}},
    {"env": {"stock": 99, "day": 0, "rng": None}},
])
def test_a_damaged_field_is_reported(learner, change):
    _, path = learner
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update(change)
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(checkpoint.CheckpointError):
        checkpoint.load(path)


def test_a_table_of_the_wrong_shape_is_reported(learner):
    _, path = learner
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["q"] = payload["q"][:5]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(checkpoint.CheckpointError, match="damaged"):
        checkpoint.load(path)


def test_a_number_where_an_order_does_not_fit_is_reported(learner):
    _, path = learner
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["q"][10][10] = 1.0  # stock 10 takes order 0 only
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(checkpoint.CheckpointError, match="do not fit"):
        checkpoint.load(path)


def test_saving_replaces_the_file_without_leaving_a_temporary_one(learner):
    original, path = learner
    checkpoint.save(path, original)
    assert [p.name for p in path.parent.iterdir()] == ["state.json"]
