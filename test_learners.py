"""The three functions the student brings, on cases whose answer is known."""

import numpy as np

import lab08_core as core
from shoplearn import learners


def test_bellman_backup_passes_the_supplied_check():
    core.check_bellman_backup(learners.bellman_backup)


def test_epsilon_greedy_and_q_update_pass_the_supplied_check():
    core.check_q_learning(learners.epsilon_greedy, learners.q_update)


def test_bellman_backup_marks_the_orders_that_do_not_fit():
    params = core.ShopParams()
    p_next, reward = core.transition_model(params)
    mask = core.legal_mask(params)
    q = learners.bellman_backup(p_next, reward, mask, np.zeros(params.n_states), 0.95)
    assert q.shape == mask.shape
    assert np.isneginf(q[~mask]).all()
    assert np.isfinite(q[mask]).all()


def test_bellman_backup_uses_the_next_state_values():
    params = core.ShopParams()
    p_next, reward = core.transition_model(params)
    mask = core.legal_mask(params)
    v = np.arange(params.n_states, dtype=float)
    q = learners.bellman_backup(p_next, reward, mask, v, 0.95)
    expected = reward[0, 2] + 0.95 * sum(
        p_next[2, 0, s2] * v[s2] for s2 in range(params.n_states)
    )
    assert abs(q[0, 2] - expected) < 1e-9


def test_epsilon_greedy_never_orders_what_does_not_fit():
    params = core.ShopParams()
    mask = core.legal_mask(params)
    rng = np.random.default_rng(1)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    for state in range(params.n_states):
        for _ in range(50):
            assert mask[state, learners.epsilon_greedy(q, state, 1.0, mask, rng)]


def test_q_update_moves_the_entry_towards_the_sample_target():
    params = core.ShopParams()
    mask = core.legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    q[6, 4] = 50.0
    q[9, 0] = 30.0
    before = q.copy()
    learners.q_update(q, 6, 4, 10.0, 9, 0.5, 0.95, mask)
    expected = 50.0 + 0.5 * (10.0 + 0.95 * 30.0 - 50.0)
    assert abs(q[6, 4] - expected) < 1e-12
    untouched = q.copy()
    untouched[6, 4] = before[6, 4]
    assert np.array_equal(untouched, before)
