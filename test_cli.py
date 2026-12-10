"""The program as somebody else runs it: the commands, and the failures they must report."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args: str, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    """Run ``python -m shoplearn`` exactly as the README says, from the repository root."""
    return subprocess.run([sys.executable, "-m", "shoplearn", *args], cwd=cwd,
                          capture_output=True, text=True, check=False)


def is_short_failure(result: subprocess.CompletedProcess[str]) -> bool:
    """Non-zero, a message on stderr, no traceback, nothing on stdout."""
    return (result.returncode != 0
            and result.stdout == ""
            and result.stderr.strip() != ""
            and "Traceback" not in result.stderr)


def test_train_then_evaluate(tmp_path):
    saved = tmp_path / "shop.json"
    trained = run("train", "--fee", "200", "--days", "200", "--seed", "0", "--out", str(saved))
    assert trained.returncode == 0, trained.stderr
    assert saved.is_file()

    report = run("evaluate", str(saved))
    assert report.returncode == 0, report.stderr
    payload = json.loads(report.stdout)
    assert report.stdout.strip().count("\n") == 0, "evaluate prints exactly one JSON object"
    for key in ("days_trained", "fee", "seed", "score", "optimum", "regret", "policy", "q_sha256"):
        assert key in payload
    assert payload["days_trained"] == 200
    assert payload["fee"] == 200 and payload["seed"] == 0
    assert len(payload["policy"]) == 11
    assert all(isinstance(order, int) for order in payload["policy"])
    assert abs(payload["regret"] - (payload["optimum"] - payload["score"])) < 1e-9
    assert len(payload["q_sha256"]) == 64


def test_two_sessions_through_the_cli_equal_one(tmp_path):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    whole = tmp_path / "whole.json"

    assert run("train", "--fee", "200", "--days", "80", "--seed", "3",
               "--out", str(first)).returncode == 0
    assert run("train", "--fee", "200", "--days", "70", "--seed", "3",
               "--resume", str(first), "--out", str(second)).returncode == 0
    assert run("train", "--fee", "200", "--days", "150", "--seed", "3",
               "--out", str(whole)).returncode == 0

    split = json.loads(run("evaluate", str(second)).stdout)
    once = json.loads(run("evaluate", str(whole)).stdout)
    assert split["days_trained"] == once["days_trained"] == 150
    assert split["q_sha256"] == once["q_sha256"]


def test_the_same_command_gives_the_same_table(tmp_path):
    for name in ("a", "b"):
        assert run("train", "--fee", "0", "--days", "60", "--seed", "1",
                   "--out", str(tmp_path / f"{name}.json")).returncode == 0
    first = json.loads(run("evaluate", str(tmp_path / "a.json")).stdout)
    second = json.loads(run("evaluate", str(tmp_path / "b.json")).stdout)
    assert first["q_sha256"] == second["q_sha256"]


def test_resume_keeps_the_optional_settings_of_the_checkpoint(tmp_path):
    saved = tmp_path / "settings.json"
    assert run("train", "--fee", "200", "--days", "30", "--seed", "0", "--alpha", "0.4",
               "--half-life", "inf", "--epsilon", "0.1", "--out", str(saved)).returncode == 0
    resumed = run("train", "--fee", "200", "--days", "30", "--seed", "0",
                  "--resume", str(saved), "--out", str(saved))
    assert resumed.returncode == 0, resumed.stderr
    payload = json.loads(run("evaluate", str(saved)).stdout)
    assert payload["days_trained"] == 60
    assert payload["alpha"] == 0.4
    assert payload["epsilon"] == 0.1
    assert payload["alpha_half_life"] == "inf"


def test_evaluate_a_missing_file(tmp_path):
    assert is_short_failure(run("evaluate", str(tmp_path / "nothing.json")))


def test_evaluate_a_damaged_file(tmp_path):
    broken = tmp_path / "broken.json"
    broken.write_text('{"format": "shoplearn-checkpoint", "version": 1, "fee"', encoding="utf-8")
    assert is_short_failure(run("evaluate", str(broken)))


def test_evaluate_a_file_of_another_version(tmp_path):
    saved = tmp_path / "shop.json"
    assert run("train", "--fee", "200", "--days", "10", "--seed", "0",
               "--out", str(saved)).returncode == 0
    payload = json.loads(saved.read_text(encoding="utf-8"))
    payload["version"] = 42
    saved.write_text(json.dumps(payload), encoding="utf-8")
    result = run("evaluate", str(saved))
    assert is_short_failure(result)
    assert "42" in result.stderr


@pytest.mark.parametrize("arguments", [
    ("train", "--fee", "200", "--days", "0", "--seed", "0", "--out", "x.json"),
    ("train", "--fee", "-1", "--days", "10", "--seed", "0", "--out", "x.json"),
    ("train", "--fee", "200", "--days", "10", "--seed", "-2", "--out", "x.json"),
    ("train", "--fee", "200", "--days", "10", "--seed", "0", "--alpha", "0", "--out", "x.json"),
    ("train", "--fee", "200", "--days", "10", "--seed", "0",
     "--half-life", "-1", "--out", "x.json"),
    ("train", "--fee", "200", "--days", "10", "--seed", "0", "--epsilon", "2", "--out", "x.json"),
    ("train", "--fee", "200", "--days", "10", "--out", "x.json"),
    ("compare", "--fee", "200", "--days", "10", "--n-seeds", "1"),
    ("frobnicate",),
])
def test_a_wrong_argument_is_reported(arguments):
    assert is_short_failure(run(*arguments))


def test_a_resume_that_does_not_match_its_checkpoint_writes_nothing(tmp_path):
    saved = tmp_path / "shop.json"
    target = tmp_path / "out.json"
    assert run("train", "--fee", "200", "--days", "20", "--seed", "0",
               "--out", str(saved)).returncode == 0
    result = run("train", "--fee", "300", "--days", "20", "--seed", "0",
                 "--resume", str(saved), "--out", str(target))
    assert is_short_failure(result)
    assert not target.exists()


def test_a_checkpoint_that_cannot_be_written_is_reported(tmp_path):
    result = run("train", "--fee", "200", "--days", "5", "--seed", "0",
                 "--out", str(tmp_path / "no-such-directory" / "shop.json"))
    assert is_short_failure(result)
    assert "no-such-directory" in result.stderr


def test_compare_prints_the_three_routes(tmp_path):
    result = run("compare", "--fee", "200", "--days", "200", "--n-seeds", "2")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["fee"] == 200 and payload["days"] == 200 and payload["n_seeds"] == 2
    names = [route["route"] for route in payload["routes"]]
    assert names == ["order-up-to sweep", "value iteration", "Q-learning"]
    for route in payload["routes"]:
        assert route["runs"] >= 1
        assert route["regret_mean"] >= -1e-6
    assert payload["routes"][1]["regret_mean"] == pytest.approx(0.0, abs=1e-6)
    assert payload["optimum"] == pytest.approx(payload["routes"][1]["score_mean"])


def test_the_program_runs_from_a_fresh_copy_of_the_repository(tmp_path):
    """A stranger's clone: copy what git tracks, then train and evaluate there."""
    listing = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True,
                             check=True)
    clone = tmp_path / "clone"
    for name in listing.stdout.split("\n"):
        if not name or name.startswith("."):
            continue
        source = ROOT / name
        destination = clone / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
    assert run("train", "--fee", "200", "--days", "30", "--seed", "0",
               "--out", "shop.json", cwd=clone).returncode == 0
    evaluated = run("evaluate", "shop.json", cwd=clone)
    assert evaluated.returncode == 0, evaluated.stderr
    assert json.loads(evaluated.stdout)["days_trained"] == 30
