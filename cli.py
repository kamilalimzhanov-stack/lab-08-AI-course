"""The command line: ``train``, ``evaluate`` and ``compare``.

Every failure the assignment lists ends here as one short line on standard error and a
non-zero exit code: a missing file, a damaged file, a checkpoint of another version, a wrong
argument, a resume whose settings do not match. No traceback reaches the person running it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Sequence

import lab08_core as core

from . import agent, checkpoint
from .learners import bellman_backup, epsilon_greedy, q_update

DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


class UsageError(Exception):
    """The command line asked for something this program cannot do."""


class _Parser(argparse.ArgumentParser):
    """An argument parser that answers a wrong argument in one short line."""

    def error(self, message: str) -> None:  # pragma: no cover - argparse plumbing
        raise UsageError(message)


def _int_at_least(minimum: int) -> Callable[[str], int]:
    """A whole number, not smaller than ``minimum``."""

    def parse(text: str) -> int:
        try:
            value = int(text, 10)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
        if value < minimum:
            raise argparse.ArgumentTypeError(
                f"{text} is too small: the smallest allowed is {minimum}")
        return value

    return parse


def _real(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None


def _alpha(text: str) -> float:
    value = _real(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"alpha {text} is outside the allowed (0, 1]")
    return value


def _half_life(text: str) -> float:
    value = _real(text)
    if math.isnan(value) or value <= 0.0:
        raise argparse.ArgumentTypeError(f"half-life {text} must be positive (inf is allowed)")
    return value


def _epsilon(text: str) -> float:
    value = _real(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"epsilon {text} is outside the allowed [0, 1]")
    return value


def _show_half_life(value: float) -> str:
    return "inf" if math.isinf(value) else f"{value:g}"


def build_parser() -> argparse.ArgumentParser:
    """The three commands, with the arguments the assignment fixes."""
    parser = _Parser(
        prog="python -m shoplearn",
        description="A Q-learning shop manager that remembers between sessions.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    train = commands.add_parser("train", help="learn for some days and save a checkpoint")
    train.add_argument("--fee", type=_int_at_least(0), required=True,
                       help="delivery fee paid on a day when anything is ordered, tenge")
    train.add_argument("--days", type=_int_at_least(1), required=True,
                       help="days to train in this run")
    train.add_argument("--seed", type=_int_at_least(0), required=True, help="seed of the run")
    train.add_argument("--out", required=True, metavar="FILE", help="checkpoint to write")
    train.add_argument("--resume", default=None, metavar="FILE",
                       help="checkpoint to continue from instead of starting fresh")
    train.add_argument("--alpha", type=_alpha, default=None,
                       help=f"first step size, default {DEFAULT_ALPHA}")
    train.add_argument("--half-life", type=_half_life, default=None,
                       help=f"step-size half-life in visits, default {DEFAULT_HALF_LIFE:g} "
                            "(inf is allowed)")
    train.add_argument("--epsilon", type=_epsilon, default=None,
                       help=f"exploration, default {DEFAULT_EPSILON}")
    train.set_defaults(handler=_train)

    evaluate = commands.add_parser("evaluate", help="report how good the saved policy is")
    evaluate.add_argument("file", metavar="FILE", help="checkpoint to evaluate")
    evaluate.set_defaults(handler=_evaluate)

    compare = commands.add_parser("compare", help="run the three routes of Lab 07 on one shop")
    compare.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, tenge")
    compare.add_argument("--days", type=_int_at_least(1), required=True,
                         help="days of experience Q-learning gets")
    compare.add_argument("--n-seeds", type=_int_at_least(2), required=True,
                         help="how many seeds Q-learning and the sweep are repeated on (2 or more)")
    compare.set_defaults(handler=_compare)
    return parser


def _train(args: argparse.Namespace) -> int:
    """Learn, then save: fresh, or on top of a checkpoint that is read, never replayed."""
    if args.resume is None:
        learner = agent.fresh_learner(
            core.ShopParams(order_fixed_cost=args.fee),
            args.seed,
            alpha=DEFAULT_ALPHA if args.alpha is None else args.alpha,
            half_life=DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            epsilon=DEFAULT_EPSILON if args.epsilon is None else args.epsilon,
        )
    else:
        learner = checkpoint.load(args.resume)
        _check_resume_against(args, learner)
    agent.train_days(learner, args.days)
    checkpoint.save(args.out, learner)
    print(f"trained {args.days} day(s), {learner.days_trained} in total, wrote {args.out}",
          file=sys.stderr)
    return 0


def _check_resume_against(args: argparse.Namespace, learner: agent.Learner) -> None:
    """A resume must be given the settings the checkpoint was trained with."""
    problems: list[str] = []
    saved_fee = learner.params.order_fixed_cost
    if args.fee != saved_fee:
        problems.append(f"--fee {args.fee} but the checkpoint has fee {saved_fee}")
    if args.seed != learner.seed:
        problems.append(f"--seed {args.seed} but the checkpoint has seed {learner.seed}")
    if args.alpha is not None and args.alpha != learner.alpha:
        problems.append(f"--alpha {args.alpha:g} but the checkpoint has {learner.alpha:g}")
    if args.half_life is not None and args.half_life != learner.half_life:
        problems.append(f"--half-life {_show_half_life(args.half_life)} but the checkpoint has "
                        f"{_show_half_life(learner.half_life)}")
    if args.epsilon is not None and args.epsilon != learner.epsilon:
        problems.append(f"--epsilon {args.epsilon:g} but the checkpoint has {learner.epsilon:g}")
    if problems:
        raise UsageError("the resume settings do not match the checkpoint: "
                         + "; ".join(problems))


def _evaluate(args: argparse.Namespace) -> int:
    """One JSON object on standard output, nothing else."""
    print(json.dumps(agent.report(checkpoint.load(args.file))))
    return 0


ROUTE_KEYS = ("route", "runs", "score_mean", "score_sd", "score_min", "score_max",
              "regret_mean", "env_steps", "backups")


def _compare(args: argparse.Namespace) -> int:
    """The three routes of Lab 07, side by side, as one JSON object."""
    comparison = core.compare_strategies(
        core.ShopParams(order_fixed_cost=args.fee),
        agent.GAMMA,
        backup=bellman_backup,
        choose_action=epsilon_greedy,
        update=q_update,
        q_steps=args.days,
        seeds=tuple(range(args.n_seeds)),
    )
    payload = {
        "fee": args.fee,
        "days": args.days,
        "n_seeds": args.n_seeds,
        "optimum": comparison.optimum,
        "routes": [{key: row[key] for key in ROUTE_KEYS} for row in comparison.rows()],
    }
    print(json.dumps(payload))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return the exit code."""
    try:
        args = build_parser().parse_args(argv)
    except UsageError as error:
        print(f"shoplearn: {error}", file=sys.stderr)
        return 2
    try:
        return int(args.handler(args))
    except checkpoint.CheckpointError as error:
        print(f"shoplearn: {error}", file=sys.stderr)
        return 1
    except UsageError as error:
        print(f"shoplearn: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"shoplearn: {_os_message(error)}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("shoplearn: interrupted, nothing written", file=sys.stderr)
        return 130


def _os_message(error: OSError) -> str:
    """``name: reason`` without the Python class name."""
    reason = error.strerror or str(error)
    return f"{error.filename}: {reason}" if error.filename else reason
