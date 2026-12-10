"""The three functions of Lab 07, used by the Lab 08 program.

They are the parts the student brings: one value-iteration backup and the two halves of
Q-learning. Everything around them (the shop, the scoring rule, the self-checks) is in
``lab08_core``.
"""

from __future__ import annotations

import numpy as np


def bellman_backup(
    p_next: np.ndarray,
    reward: np.ndarray,
    mask: np.ndarray,
    v: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """One value-iteration backup.

    Args:
        p_next: Array ``(orders, stocks, stocks)``; ``p_next[a, s, s2]`` is the probability of
            ending the day with stock ``s2`` after ordering ``a`` at stock ``s``.
        reward: Array ``(stocks, orders)`` of expected rewards for one day.
        mask: Boolean array ``(stocks, orders)``, True where the order fits on the shelf.
        v: Current values, one entry per stock.
        gamma: Discount factor.

    Returns:
        Array ``(stocks, orders)``. A legal entry is
        ``R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2]``; an order that does not fit is
        ``-inf``, so it can never be the best one.
    """
    values = np.asarray(v, dtype=float)
    future = p_next @ values
    q = np.asarray(reward, dtype=float) + gamma * future.T
    return np.where(mask, q, -np.inf)


def epsilon_greedy(
    q: np.ndarray,
    state: int,
    epsilon: float,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Pick an order for ``state``: the best one most of the time, a random legal one sometimes.

    Args:
        q: The table, shape ``(stocks, orders)``.
        state: The stock on the shelf.
        epsilon: Probability of drawing a legal order uniformly at random.
        mask: Boolean array ``(stocks, orders)``, True where the order fits.
        rng: Source of randomness.

    Returns:
        A legal order size. Ties among the best entries go to the smaller order.
    """
    if rng.random() < epsilon:
        legal = np.flatnonzero(mask[state])
        return int(legal[rng.integers(legal.size)])
    row = np.where(mask[state], q[state], -np.inf)
    return int(np.argmax(row))


def q_update(
    q: np.ndarray,
    state: int,
    action: int,
    reward: float,
    next_state: int,
    alpha: float,
    gamma: float,
    mask: np.ndarray,
) -> None:
    """Move one entry of the table a step towards its sample target.

    The target is ``reward + gamma * max_a' Q(next_state, a')`` over the orders that fit at
    ``next_state``. The shop has no end state, so the last day of an episode bootstraps like
    any other day.

    Args:
        q: The table, changed in place; only ``q[state, action]`` moves.
        state: The stock the day started with.
        action: The order taken.
        reward: The reward the day paid.
        next_state: The stock the day ended with.
        alpha: Step size.
        gamma: Discount factor.
        mask: Boolean array ``(stocks, orders)``, True where the order fits.
    """
    next_row = np.where(mask[next_state], q[next_state], -np.inf)
    target = reward + gamma * float(np.max(next_row))
    q[state, action] += alpha * (target - q[state, action])
