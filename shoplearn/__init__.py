"""A shop learner that remembers between sessions.

The package holds the three Lab 07 functions (``bellman_backup``, ``epsilon_greedy``,
``q_update``), the training loop that drives them against the supplied shop, a checkpoint
format and the command line that ties it together::

    python -m shoplearn train    --fee 200 --days 300 --seed 0 --out shop.json
    python -m shoplearn evaluate shop.json
    python -m shoplearn compare  --fee 200 --days 3000 --n-seeds 3
"""

from __future__ import annotations

from .learners import bellman_backup, epsilon_greedy, q_update

__all__ = ["bellman_backup", "epsilon_greedy", "q_update"]
__version__ = "1.0.0"
