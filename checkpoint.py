"""The checkpoint: one file holding everything a session must hand to the next one.

The format is JSON, versioned, and written in one go through a temporary file, so a reader
never sees half a checkpoint. It stores the table, the visit counts, both random streams and
the state of the shop; nothing is replayed on the way back in.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import lab08_core as core

from .agent import Learner

FORMAT = "shoplearn-checkpoint"
"""What the file says it is, so a JSON file of another kind is rejected."""

VERSION = 1
"""The format version this program writes and reads."""


class CheckpointError(Exception):
    """A checkpoint is missing, damaged, or of a format version this program does not read."""


def to_dict(learner: Learner) -> dict[str, Any]:
    """The whole learner as plain JSON values.

    ``-inf`` is written as ``None`` (an order that does not fit) and an infinite half-life as
    ``null``; both are restored with their meaning on the way back.
    """
    params = learner.params
    return {
        "format": FORMAT,
        "version": VERSION,
        "gamma": float(learner.gamma),
        "fee": int(params.order_fixed_cost),
        "seed": int(learner.seed),
        "alpha": float(learner.alpha),
        "half_life": None if math.isinf(learner.half_life) else float(learner.half_life),
        "epsilon": float(learner.epsilon),
        "capacity": int(params.capacity),
        "days_trained": int(learner.days_trained),
        "q": _table_to_json(learner.q),
        "visits": [[float(count) for count in row] for row in learner.visits],
        "env": _plain(learner.env.get_state()),
        "agent_rng": _plain(learner.agent_rng.bit_generator.state),
    }


def save(path: str | os.PathLike[str], learner: Learner) -> None:
    """Write ``learner`` to ``path``, replacing any older checkpoint there."""
    target = Path(path)
    text = json.dumps(to_dict(learner), indent=2, sort_keys=True, allow_nan=False) + "\n"
    handle, temporary = tempfile.mkstemp(dir=target.parent or ".", prefix=target.name + ".",
                                        suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temporary, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


def load(path: str | os.PathLike[str]) -> Learner:
    """Read a checkpoint back into a learner ready to continue.

    Raises:
        CheckpointError: If the file is missing, is not JSON, is not a checkpoint, is of
            another version, or does not hold a table and a shop state that make sense.
    """
    where = str(path)
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CheckpointError(f"no checkpoint at {where}") from None
    except OSError as exc:
        raise CheckpointError(f"cannot read {where}: {exc.strerror or exc}") from None

    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise CheckpointError(f"{where} is damaged: it is not readable JSON") from None
    if not isinstance(payload, dict):
        raise CheckpointError(f"{where} is not a shoplearn checkpoint") from None
    if payload.get("format") != FORMAT:
        raise CheckpointError(f"{where} is not a shoplearn checkpoint") from None
    version = payload.get("version")
    if version != VERSION:
        raise CheckpointError(
            f"{where} has format version {version!r}, this program reads version {VERSION}"
        ) from None

    fee = _integer(payload, "fee", where)
    seed = _integer(payload, "seed", where)
    capacity = _integer(payload, "capacity", where)
    days_trained = _integer(payload, "days_trained", where)
    alpha = _number(payload, "alpha", where)
    epsilon = _number(payload, "epsilon", where)
    gamma = _number(payload, "gamma", where)
    half_life = _half_life(payload, where)
    if fee < 0 or seed < 0 or days_trained < 0:
        raise CheckpointError(f"{where} is damaged: negative fee, seed or day count")
    if capacity < 1:
        raise CheckpointError(f"{where} is damaged: capacity {capacity} is not a shop")
    if not 0.0 < alpha <= 1.0:
        raise CheckpointError(f"{where} is damaged: alpha {alpha} is outside (0, 1]")
    if not 0.0 <= epsilon <= 1.0:
        raise CheckpointError(f"{where} is damaged: epsilon {epsilon} is outside [0, 1]")
    if not 0.0 <= gamma < 1.0:
        raise CheckpointError(f"{where} is damaged: gamma {gamma} is outside [0, 1)")

    try:
        params = core.ShopParams(capacity=capacity, order_fixed_cost=fee)
    except ValueError as exc:
        raise CheckpointError(f"{where} is damaged: {exc}") from None

    size = capacity + 1
    mask = core.legal_mask(params)
    q = _table(payload, "q", size, where, missing=-np.inf)
    visits = _table(payload, "visits", size, where, missing=None)
    if not np.array_equal(np.isneginf(q), ~mask):
        raise CheckpointError(
            f"{where} is damaged: the table does not hold -inf exactly for the orders "
            "that do not fit"
        )
    if (visits[~mask] != 0.0).any() or (visits[mask] < 0.0).any():
        raise CheckpointError(f"{where} is damaged: the visit counts are not a count")

    env = core.InventoryEnv(params)
    env_state = payload.get("env")
    if not isinstance(env_state, dict):
        raise CheckpointError(f"{where} is damaged: the shop state is missing")
    try:
        env.set_state(env_state)
    except Exception as exc:  # a damaged file can make set_state fail in many ways
        raise CheckpointError(f"{where} is damaged: the shop state cannot be restored") from exc
    stock = env.get_state()["stock"]
    if stock is None:
        raise CheckpointError(f"{where} is damaged: the saved shop has no stock")

    rng_state = payload.get("agent_rng")
    if not isinstance(rng_state, dict):
        raise CheckpointError(f"{where} is damaged: the exploration stream is missing")
    agent_rng = np.random.default_rng(0)
    try:
        agent_rng.bit_generator.state = rng_state
    except Exception as exc:
        raise CheckpointError(
            f"{where} is damaged: the exploration stream cannot be restored") from exc

    return Learner(
        params=params,
        seed=seed,
        alpha=alpha,
        half_life=half_life,
        epsilon=epsilon,
        gamma=gamma,
        q=q,
        visits=visits,
        env=env,
        agent_rng=agent_rng,
        state=int(stock),
        days_trained=days_trained,
    )


def _plain(value: Any) -> Any:
    """Plain JSON values out of what numpy hands us."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()]
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    raise TypeError(f"a checkpoint cannot hold a {type(value).__name__}")


def _table_to_json(table: np.ndarray) -> list[list[float | None]]:
    """A table as lists; an entry that does not fit becomes ``None``."""
    return [[None if not math.isfinite(value) else float(value) for value in row] for row in table]


def _integer(payload: dict[str, Any], key: str, where: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise CheckpointError(f"{where} is damaged: {key} is missing or not a whole number")
    return int(value)


def _number(payload: dict[str, Any], key: str, where: str) -> float:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CheckpointError(f"{where} is damaged: {key} is missing or not a number")
    number = float(value)
    if not math.isfinite(number):
        raise CheckpointError(f"{where} is damaged: {key} is not a finite number")
    return number


def _half_life(payload: dict[str, Any], where: str) -> float:
    value = payload.get("half_life", "missing")
    if value is None:
        return math.inf
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CheckpointError(f"{where} is damaged: half_life is missing or not a number")
    half_life = float(value)
    if not half_life > 0.0:
        raise CheckpointError(f"{where} is damaged: half_life {half_life} is not positive")
    return half_life


def _table(payload: dict[str, Any], key: str, size: int, where: str,
           missing: float | None) -> np.ndarray:
    """A ``size`` by ``size`` table; ``missing`` is what a ``null`` entry means."""
    rows = payload.get(key)
    square = isinstance(rows, list) and len(rows) == size
    if not square or any(not isinstance(row, list) or len(row) != size for row in rows):
        raise CheckpointError(f"{where} is damaged: {key} is not a {size} by {size} table")
    table = np.zeros((size, size))
    for i, row in enumerate(rows):
        for j, item in enumerate(row):
            if item is None:
                if missing is None:
                    raise CheckpointError(f"{where} is damaged: {key}[{i}][{j}] is empty")
                table[i, j] = missing
                continue
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise CheckpointError(f"{where} is damaged: {key}[{i}][{j}] is not a number")
            number = float(item)
            if not math.isfinite(number):
                raise CheckpointError(f"{where} is damaged: {key}[{i}][{j}] is not finite")
            table[i, j] = number
    return table
