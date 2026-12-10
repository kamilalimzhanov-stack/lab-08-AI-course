# Lab 08 — a shop learner that remembers between sessions

Content: Reinforcement Learning · Narxoz University · Kamil Alimzhanov

This repository turns the Lab 07 notebook into a program anybody can run. A Q-learning agent
manages the inventory of a small shop: it learns how much to order every morning, it writes
what it learned to a checkpoint, and a later session continues exactly where the earlier one
stopped — without replaying the days it has already lived.

The shop itself, the three routes of Lab 07 and the scoring rule are supplied in
`lab08_core.py`. The three functions I bring (`bellman_backup`, `epsilon_greedy`, `q_update`)
live in `shoplearn/learners.py`.

## What you need

- Python 3.12 (the program is tested on it; nothing else is needed)
- git

## Install

```bash
git clone https://github.com/<you>/lab-08-AI-course.git
cd lab-08-AI-course
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # numpy==2.4.6
```

Everything below is run from the repository root, with the virtual environment active.
The package is used from the root as it is, so nothing has to be installed as a package.

## Train a policy and see how good it is

```bash
python -m shoplearn train --fee 200 --days 10000 --seed 0 --out shop.json
python -m shoplearn evaluate shop.json
```

`train` learns for the number of days you ask and writes the checkpoint. `evaluate` prints one
JSON object: the days trained so far, the settings, the score of the saved policy, the optimum,
the regret, the policy itself (the order for stock 0, 1, …, 10) and a fingerprint of the table.

The run above prints, on this machine:

```
score 6019.91   optimum 6065.48   regret 45.57   policy [5, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0]
```

## Train in several sessions

The point of the lab. Each command below is a separate session; the last one carries on from
the checkpoint the previous one wrote.

```bash
python -m shoplearn train --fee 200 --days 4000 --seed 0 --out shop.json
python -m shoplearn train --fee 200 --days 3500 --seed 0 --resume shop.json --out shop.json
python -m shoplearn train --fee 200 --days 2500 --seed 0 --resume shop.json --out shop.json
python -m shoplearn evaluate shop.json
```

That is 4000 + 3500 + 2500 days, and the table is the table of one 10000-day run, bit for bit.
The `q_sha256` of the three-session checkpoint is

```
3e6c2a4dfa63bbcbb6c53978f945222ebd5f39e46326d5d4f9004ea470dbd557
```

and it is the same value the single 10000-day run above prints. The resumed sessions play only
the days they are asked for: the table, the visit counts, both random streams and the state of
the shop travel in the checkpoint.

## Compare the three routes of Lab 07

```bash
python -m shoplearn compare --fee 200 --days 10000 --n-seeds 3
```

One JSON object, one entry per route, with the mean regret against the optimum. On this machine:

| route | runs | mean score | regret mean |
|---|---|---|---|
| order-up-to sweep | 3 | 5082.21 | 983.27 |
| value iteration | 1 | 6065.48 | 0.00 |
| Q-learning | 3 | 5941.78 (sd 118.96) | 123.69 |

## Run the tests

```bash
pip install -r requirements-dev.txt   # adds pytest and ruff
python -m pytest
ruff check .
```

54 tests. The important ones: my training loop against `lab08_core.run_q_learning` (same table,
same fingerprint), two sessions against one, a resumed session that plays only the days it was
asked for (the test counts the calls to the shop), and every failure the assignment lists, run
through the command line as a stranger would run it. CI runs the same tests on every push.

## How it behaves when something is wrong

A missing checkpoint, a truncated or edited checkpoint, a checkpoint of another version, a
missing or out-of-range argument, and a resume whose settings do not match all end the same way:
a short message on standard error, a non-zero exit code, no traceback, and no `--out` file.

```bash
$ python -m shoplearn evaluate nothing.json
shoplearn: no checkpoint at nothing.json
$ python -m shoplearn train --fee 200 --days 0 --seed 0 --out shop.json
shoplearn: argument --days: 0 is too small: the smallest allowed is 1
```

## The commands

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
python -m shoplearn evaluate FILE
python -m shoplearn compare --fee F --days N --n-seeds K
```

| argument | meaning | allowed |
|---|---|---|
| `--fee` | delivery fee paid on a day when anything is ordered | integer ≥ 0 |
| `--days` | days to train in this run (for `compare`: days of experience Q-learning gets) | integer ≥ 1 |
| `--seed` | seed of the run | integer ≥ 0 |
| `--alpha` | first step size, default 0.5 | in (0, 1] |
| `--half-life` | step-size half-life in visits, default 50, `inf` for a constant step | > 0 |
| `--epsilon` | exploration, default 0.2 | in [0, 1] |
| `--n-seeds` | seeds Q-learning and the sweep are repeated on | integer ≥ 2 |

The discount factor is γ = 0.95 everywhere.

The checkpoint is one JSON file (`shoplearn/checkpoint.py`): the table, the visit counts, the
state of both random streams, the state of the shop (stock, day of the episode, its own stream),
the settings and the number of days trained. It is written through a temporary file, so a reader
never sees half a checkpoint, and every field is checked when the file is read back.

## Layout

```
README.md   DESIGN.md   requirements.txt   requirements-dev.txt   pyproject.toml
lab08_core.py          the supplied shop, the three routes, the self-checks (unchanged)
shoplearn/
  __init__.py          the three functions, re-exported
  __main__.py          python -m shoplearn
  learners.py          bellman_backup, epsilon_greedy, q_update
  agent.py             the learner object and the training loop
  checkpoint.py        the format, save and load, all of its checks
  cli.py               train, evaluate, compare, and how failures are reported
tests/                 the test suite
.github/workflows/ci.yml
```

`DESIGN.md` explains what is saved and what is recomputed, which tools I chose and why, and how
each failure is handled.
