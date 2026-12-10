# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| The table Q, 11 × 11 | saved | It is the result of every day so far. Getting it back without it means playing those days again. |
| Visit counts, one per (state, action) | saved | The step size of the next visit is `alpha / (1 + visits / half_life)`, so the counts are part of the state of the learner. |
| The agent's exploration stream | saved | `epsilon_greedy` draws from it. Restored, the next draw is the draw the interrupted session would have made. |
| The shop's demand stream | saved | The demand sequence must continue, not start over: the shop writes its own generator state. |
| Stock on the shelf and day of the episode | saved | A session can stop in the middle of a 100-day episode. Day 30 of 100 is not day 0, and the last day of an episode bootstraps like any other day. |
| `days_trained` | saved | `evaluate` reports it and every resume adds to it. |
| fee, seed, alpha, half-life, epsilon, gamma, capacity | saved | They are the settings the table belongs to. A resume is checked against them. |
| The greedy policy | recomputed | `argmax` over the legal orders of the table: it costs nothing and cannot drift from the table. |
| `score`, `optimum`, `regret` | recomputed | The shop's model is available to the program (`transition_model`, `exact_value`), so the exact value of a policy is computed in a millisecond. |
| The model P and R of the shop | recomputed | `transition_model(params)` is deterministic, and the fee is in the checkpoint. |

Why not save only the fee, the seed and the number of days, and replay them? Because the
checkpoint would then be a recipe instead of a result. The cost is real but small here: 10000
days take 0.37 s on this machine, so a replay of 10000 days is not the problem. What breaks is
everything else. First, the point of the lab: a session that replays is not a session that
remembers, and the assignment asks for the days not to be replayed — it is a property of the
program, not of its speed. Second, replaying A days to resume for B days would have to
reproduce every draw and every floating-point step of the earlier version of the code; a
refactor of the loop, a different numpy version or a different order of operations would
silently change the table of an old checkpoint. Third, answering `evaluate` would mean
training first. The table and the visit counts are facts; the days are only how they were made.

## 2. Tools and storage

**Checkpoint format: JSON through `tempfile` + `os.replace`.** One readable file with a
`format` name, a `version`, and every field spelled out. `-inf` (an order that does not fit) is
written as `null` and an infinite half-life as `null`, so `allow_nan=False` holds and the file
stays valid JSON for any reader. Floating-point values round-trip exactly through Python's
shortest `repr`, which is why a chunked run and a one-go run end with the same fingerprint.
Alternative considered: `numpy.savez` (compact, fast) — rejected because a binary file cannot be
read with a text editor, and "damaged" becomes hard to explain to the person who gets the
message. Also considered: `pickle` — rejected because reading a pickle executes code.

**Command line: `argparse` with a small `ArgumentParser` subclass** that raises instead of
calling `sys.exit`. Every wrong argument therefore leaves through the same one-line path as a
missing checkpoint, and `--out` is never written. Alternative considered: `click` — it prints
its own multi-line usage and exits by itself, which is more work to bend to one short message.

**Tests: `pytest`.** The suite leans on fixtures (`tmp_path`), on `monkeypatch` to count the
shops's `step` calls, and on `pytest.raises(match=...)` for the messages. The CLI tests run the
program as a subprocess, so what is tested is what a stranger runs. Alternative considered:
`unittest` — no fixtures, more boilerplate for the same coverage.

**Dependency pinning: `pip install -r requirements.txt` with `numpy==2.4.6`**, plus
`requirements-dev.txt` for `pytest==8.4.2` and `ruff==0.14.3`. The layout is flat (the package
sits in the repository root next to `lab08_core.py`), so nothing has to be installed as a
package and no build backend is involved. Alternative considered: `uv sync` with a `uv.lock` —
a better lock file, but it asks the person grading to have `uv` installed.

**CI: GitHub Actions**, one job on Python 3.12 that installs the pins, runs `ruff check .`,
runs `python -m pytest`, smoke-tests the three commands and checks that a missing checkpoint
exits non-zero. Alternative considered: a pre-commit hook only — it runs on the machine of
whoever remembers to install it, not on every push.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint missing | `shoplearn: no checkpoint at <path>`, exit 1 | `test_a_missing_file_is_reported`, `test_evaluate_a_missing_file` |
| Checkpoint truncated | `shoplearn: <path> is damaged: it is not readable JSON`, exit 1 | `test_a_truncated_file_is_reported` |
| Empty file | same message, exit 1 | `test_an_empty_file_is_reported` |
| Not a checkpoint at all (`format` missing or other) | `shoplearn: <path> is not a shoplearn checkpoint`, exit 1 | `test_a_damaged_field_is_reported` |
| Format version the code does not read | `<path> has format version 99, this program reads version 1`, exit 1 | `test_a_file_of_another_version` |
| A field damaged (fee as text, `alpha` 0, `epsilon` 1.5, negative days, table of the wrong shape, shop state that cannot be restored, exploration stream that cannot be restored) | `<path> is damaged: ...`, exit 1 | `test_a_damaged_field_is_reported`, `test_a_table_of_the_wrong_shape_is_reported` |
| Table does not hold `-inf` exactly where the order does not fit | `<path> is damaged: ...`, exit 1 | `test_a_number_where_an_order_does_not_fit_is_reported` |
| Argument missing or out of range (`--days 0`, `--fee -1`, `--alpha 0`, `--epsilon 2`, `--n-seeds 1`, no subcommand, unknown subcommand) | `shoplearn: argument --days: 0 is too small: the smallest allowed is 1`, exit 2 | `test_a_wrong_argument_is_reported` |
| Resume settings that do not match the file | `shoplearn: the resume settings do not match the checkpoint: --fee 300 but the checkpoint has fee 200`, exit 2, `--out` not written | `test_a_resume_that_does_not_match_its_checkpoint_writes_nothing` |
| `--out` in a directory that does not exist | `shoplearn: <path>/shop.json: No such file or directory`, exit 1 | `test_a_checkpoint_that_cannot_be_written_is_reported` |

No case above prints a traceback, and none of them creates the `--out` file.

One failure the program does **not** handle: a checkpoint that is well formed but wrong — a
table edited by hand into a plausible shape, or a file from a different shop pasted in. Every
field would pass, the program would evaluate it and report a score for a policy nobody trained.
Handling it would take a checksum: keep `sha256` of the canonical JSON body inside the file and
refuse a file whose body does not hash to it. That catches accidents, not a determined editor,
because the checksum can be recomputed too.

## 4. AI-use declaration

I used an AI coding assistant (Claude, in the Higgsfield Supercomputer chat) while building this
repository. It wrote most of the first draft of `shoplearn/` (the checkpoint format, the
training loop that mirrors `run_q_learning`, the command line and its error paths), the test
suite, the CI workflow, and the first drafts of this file and the README. The three functions in
`shoplearn/learners.py` are my Lab 07 function bodies; they pass the supplied
`check_bellman_backup` and `check_q_learning`. I read and edited everything, ran every command
whose output is quoted above, and I can explain every line and every number.
