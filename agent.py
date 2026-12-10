"""The learner: the table, the visit counts and the random streams, plus the training loop.

The loop is the one of ``lab08_core.run_q_learning``, line for line, so that a run of this
program and a run of the harness produce the same table. The difference is that the learner is
an object that can be written to a file and read back.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

import lab08_core as core

from .learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95
"""The discount factor of the whole lab."""


@dataclass
class Learner:
    """Everything one session needs to carry over to the next one.

    Attributes:
        params: The shop, including its delivery fee.
        seed: Seed of the run; it fixes the demand stream and the exploration stream.
        alpha: Step size of a pair's first update.
        half_life: Step-size half-life in visits; ``inf`` keeps the step size constant.
        epsilon: Probability of a random legal order.
        gamma: Discount factor.
        q: The table, shape ``(stocks, orders)``; orders that do not fit hold ``-inf``.
        visits: How many times each entry has been updated.
        env: The shop, in the middle of an episode if a session ended mid-episode.
        agent_rng: The exploration stream.
        state: The stock the agent is looking at right now.
        days_trained: Days played so far, over every session.
    """

    params: core.ShopParams
    seed: int
    alpha: float
    half_life: float
    epsilon: float
    gamma: float
    q: np.ndarray
    visits: np.ndarray
    env: core.InventoryEnv
    agent_rng: np.random.Generator
    state: int
    days_trained: int


def fresh_learner(
    params: core.ShopParams,
    seed: int,
    alpha: float = 0.5,
    half_life: float = 50.0,
    epsilon: float = 0.2,
    gamma: float = GAMMA,
) -> Learner:
    """A learner that has seen no days yet.

    The seeds are split exactly as ``run_q_learning`` splits them: one child for the shop,
    one for the agent, both from the run's seed.
    """
    env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
    env = core.InventoryEnv(params)
    mask = core.legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    state, _ = env.reset(seed=env_seed)
    return Learner(
        params=params,
        seed=seed,
        alpha=alpha,
        half_life=half_life,
        epsilon=epsilon,
        gamma=gamma,
        q=q,
        visits=np.zeros(mask.shape),
        env=env,
        agent_rng=np.random.default_rng(agent_seed),
        state=state,
        days_trained=0,
    )


def train_days(learner: Learner, days: int) -> None:
    """Play ``days`` more days of Q-learning and update ``learner`` in place.

    One day is one sample update of one ``(state, action)`` pair. When the 100-day episode is
    cut off by the calendar the shop is reset, but the update of the last day still bootstraps
    from the stock that day ended with: the cut is truncation, not termination.
    """
    if days < 1:
        raise ValueError("days must be at least 1")
    mask = core.legal_mask(learner.params)
    q, visits = learner.q, learner.visits
    env, agent_rng = learner.env, learner.agent_rng
    state = learner.state
    for _ in range(days):
        action = int(epsilon_greedy(q, state, learner.epsilon, mask, agent_rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = learner.alpha / (1.0 + visits[state, action] / learner.half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step, learner.gamma, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()
    learner.state = state
    learner.days_trained += days


def greedy_table(q: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The best legal order for every stock, ties to the smaller order."""
    return np.where(mask, q, -np.inf).argmax(axis=1)


def q_sha256(q: np.ndarray) -> str:
    """The fingerprint of a table, as the assignment defines it."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def report(learner: Learner) -> dict[str, Any]:
    """How good the saved policy is, as the keys ``evaluate`` prints."""
    params = learner.params
    mask = core.legal_mask(params)
    policy = core.greedy_policy(learner.q, mask)
    score = core.score_policy(params, policy, learner.gamma)
    optimum = core.run_value_iteration(params, learner.gamma, bellman_backup).score
    half_life: float | str = "inf" if math.isinf(learner.half_life) else learner.half_life
    return {
        "days_trained": learner.days_trained,
        "fee": params.order_fixed_cost,
        "seed": learner.seed,
        "alpha": learner.alpha,
        "alpha_half_life": half_life,
        "epsilon": learner.epsilon,
        "gamma": learner.gamma,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(order) for order in greedy_table(learner.q, mask)],
        "policy_rule": core.describe_policy(policy),
        "q_sha256": q_sha256(learner.q),
    }
