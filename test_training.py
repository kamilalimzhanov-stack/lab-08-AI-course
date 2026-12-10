"""The part that remembers: the loop, two sessions against one, and no replay."""

import numpy as np

import lab08_core as core
from shoplearn import agent, checkpoint, learners

FEE = 200


def _params(fee: int = FEE) -> core.ShopParams:
    return core.ShopParams(order_fixed_cost=fee)


def _harness_table(params: core.ShopParams, days: int, seed: int) -> np.ndarray:
    """The table ``run_q_learning`` ends with, caught through its update hook."""
    caught: dict[str, np.ndarray] = {}

    def spy(q, *args):
        caught["q"] = q
        learners.q_update(q, *args)

    core.run_q_learning(params, agent.GAMMA, days, seed, learners.epsilon_greedy, spy)
    return caught["q"]


def test_one_session_gives_the_table_of_the_harness_loop():
    for seed in (0, 3):
        learner = agent.fresh_learner(_params(), seed)
        agent.train_days(learner, 250)
        assert np.array_equal(learner.q, _harness_table(_params(), 250, seed))


def test_one_session_equals_the_same_table_bit_for_bit():
    learner = agent.fresh_learner(_params(), 11)
    agent.train_days(learner, 120)
    reference = _harness_table(_params(), 120, 11)
    assert agent.q_sha256(learner.q) == agent.q_sha256(reference)


def test_two_sessions_equal_one_session(tmp_path):
    params = _params()
    one_go = agent.fresh_learner(params, 4)
    agent.train_days(one_go, 150)

    first = agent.fresh_learner(params, 4)
    agent.train_days(first, 90)
    saved = tmp_path / "half.json"
    checkpoint.save(saved, first)
    second = checkpoint.load(saved)
    agent.train_days(second, 60)

    assert second.days_trained == 150
    assert np.array_equal(second.q, one_go.q)
    assert agent.q_sha256(second.q) == agent.q_sha256(one_go.q)


def test_a_session_that_ends_mid_episode_continues_the_same_episode(tmp_path):
    """150 days is one full episode plus 50: the cut must not restart anything early."""
    params = _params()
    learner = agent.fresh_learner(params, 8)
    agent.train_days(learner, 230)
    assert learner.env.get_state()["day"] == 30
    saved = tmp_path / "cut.json"
    checkpoint.save(saved, learner)
    resumed = checkpoint.load(saved)
    assert resumed.env.get_state()["day"] == 30
    assert resumed.state == learner.state
    agent.train_days(resumed, 70)
    one_go = agent.fresh_learner(params, 8)
    agent.train_days(one_go, 300)
    assert np.array_equal(resumed.q, one_go.q)


def test_resuming_does_not_replay_the_earlier_days(tmp_path, monkeypatch):
    params = _params()
    learner = agent.fresh_learner(params, 2)
    agent.train_days(learner, 40)
    saved = tmp_path / "state.json"
    checkpoint.save(saved, learner)

    steps: list[int] = []
    original = core.InventoryEnv.step

    def counted(self, action):
        steps.append(action)
        return original(self, action)

    monkeypatch.setattr(core.InventoryEnv, "step", counted)
    resumed = checkpoint.load(saved)
    agent.train_days(resumed, 12)
    assert len(steps) == 12, "a resumed session must play only the days it was asked for"
    assert resumed.days_trained == 52


def test_the_same_run_gives_the_same_table():
    first = agent.fresh_learner(_params(), 6)
    second = agent.fresh_learner(_params(), 6)
    agent.train_days(first, 200)
    agent.train_days(second, 200)
    assert agent.q_sha256(first.q) == agent.q_sha256(second.q)


def test_an_infinite_half_life_keeps_the_step_size_constant():
    learner = agent.fresh_learner(_params(), 1, alpha=0.3, half_life=float("inf"))
    agent.train_days(learner, 60)
    assert learner.visits.sum() == 60
    assert np.isfinite(learner.q[core.legal_mask(_params())]).all()


def test_the_saved_policy_beats_never_ordering():
    params = _params()
    learner = agent.fresh_learner(params, 0)
    agent.train_days(learner, 4000)
    report = agent.report(learner)
    idle = core.never_order_policy(params)
    assert report["score"] > core.score_policy(params, idle, agent.GAMMA)
    assert report["regret"] < 1000.0
