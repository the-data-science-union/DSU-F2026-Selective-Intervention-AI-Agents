"""The PR gate on leaderboard rows must reject each malformed row it claims to.

A bad row does not raise when it is written; it surfaces as a nonsense results table at the
end of the quarter. These tests are the re-break for every rule in
`scripts/validate_leaderboard.py`: each one writes a row that is wrong in exactly one way and
asserts the validator exits non-zero and says why.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _validator():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "_vl", root / "scripts" / "validate_leaderboard.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GOOD_EST = {
    "person": "om",
    "study": "study-a",
    "model": "tarnet",
    "family": "neural",
    "n_train": 316,
    "n_eval": 396,
    "qini": 0.025,
    "qini_baseline": 0.0,
    "extra": {"qini_lift_ci": [-0.05, 0.1]},
    "provenance": {"git_commit": "abc1234"},
}

GOOD_POL = {
    "person": "shravani",
    "study": "study-b",
    "policy": "risk-threshold",
    "n_eval": 2319,
    "dr_value": 0.381,
    "mean_tokens": 143718.0,
    "intervention_rate": 0.15,
    "provenance": {"git_commit": "abc1234"},
}


def _write(tmp_path, est=(), pol=()):
    """`base` IS the leaderboard directory -- `leaderboard_dir(base)` returns it unchanged."""
    d = tmp_path / "leaderboard"
    d.mkdir(parents=True, exist_ok=True)
    for name, rows in (("estimators.jsonl", est), ("policies.jsonl", pol)):
        (d / name).write_text(
            "".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows),
            encoding="utf-8",
        )
    return d


def _run(tmp_path, monkeypatch, est=(), pol=()):
    mod = _validator()
    base = _write(tmp_path, est, pol)
    monkeypatch.setattr(mod.sys, "argv", ["validate_leaderboard.py", str(base)])
    return mod.main()


def test_accepts_well_formed_rows(tmp_path, monkeypatch, capsys):
    assert _run(tmp_path, monkeypatch, est=[GOOD_EST], pol=[GOOD_POL]) == 0
    assert "leaderboard OK" in capsys.readouterr().out


def test_accepts_an_empty_leaderboard(tmp_path, monkeypatch):
    """Before anyone submits, the gate must pass rather than block every PR."""
    assert _run(tmp_path, monkeypatch) == 0


@pytest.mark.parametrize(
    "mutate, expect",
    [
        # a rate given as a percent -- the mistake the schema docstring calls out
        (lambda r: {**r, "intervention_rate": 15.0}, "rate is a share"),
        # a policy value with no token cost is not an answer to H4
        (lambda r: {k: v for k, v in r.items() if k != "mean_tokens"}, "matched token budget"),
        # a study that does not exist
        (lambda r: {**r, "study": "study-c"}, "study must be"),
    ],
)
def test_rejects_bad_policy_rows(tmp_path, monkeypatch, capsys, mutate, expect):
    assert _run(tmp_path, monkeypatch, pol=[mutate(GOOD_POL)]) == 1
    assert expect in capsys.readouterr().err


@pytest.mark.parametrize(
    "mutate, expect",
    [
        (lambda r: {**r, "person": "ved2"}, "no training notebook"),
        (lambda r: {**r, "provenance": {}}, "provenance.git_commit"),
        (lambda r: {**r, "qini_lift_ci": [0, 1]}, "unknown field"),
        (lambda r: {k: v for k, v in r.items() if k != "n_train"}, "missing required field"),
    ],
)
def test_rejects_bad_estimator_rows(tmp_path, monkeypatch, capsys, mutate, expect):
    assert _run(tmp_path, monkeypatch, est=[mutate(GOOD_EST)]) == 1
    assert expect in capsys.readouterr().err


def test_rejects_a_hand_edited_line(tmp_path, monkeypatch, capsys):
    """Editing the JSONL by hand is how a row loses its provenance."""
    assert _run(tmp_path, monkeypatch, est=['{"person": "om", "model":']) == 1
    assert "not valid JSON" in capsys.readouterr().err


def test_a_resubmission_is_a_note_not_a_failure(tmp_path, monkeypatch, capsys):
    """Re-running a notebook appends a second row; the later one wins. That is by design."""
    first = {**GOOD_EST, "qini": 0.01}
    assert _run(tmp_path, monkeypatch, est=[first, GOOD_EST]) == 0
    out = capsys.readouterr().out
    assert "repeats" in out and "later row wins" in out


def test_every_member_has_a_notebook_and_stand_ins_derive_from_them():
    """`MEMBERS` must match the generator's ASSIGNMENTS, or a valid row gets rejected.

    `KNOWN_PEOPLE` is wider than `MEMBERS`: it also admits `om-for-<member>` stand-in rows,
    which the lead submits when running someone else's notebook so the report is complete.
    Asserting on `KNOWN_PEOPLE` directly broke the moment stand-ins were added -- the invariant
    worth holding is that the MEMBER set tracks the notebooks, and that every extra identity is
    a stand-in derived from one of them.
    """
    mod = _validator()
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "_gen", root / "scripts" / "make_training_notebooks.py"
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    members = {person for _, person, _, _, _ in gen.ASSIGNMENTS}
    assert mod.MEMBERS == members
    extras = mod.KNOWN_PEOPLE - members
    assert extras == {mod.STAND_IN_PREFIX + m for m in members}, (
        f"unexpected identities in KNOWN_PEOPLE: {sorted(extras)}. Every non-member identity "
        "must be a stand-in for a real member, or a typo in `person=` gets through."
    )


def test_a_stand_in_row_is_accepted_and_an_invented_identity_is_not(tmp_path, monkeypatch, capsys):
    """The stand-in prefix must not become a hole in the typo check."""
    good = {**GOOD_EST, "person": "om-for-ved"}
    assert _run(tmp_path, monkeypatch, est=[good]) == 0
    bad = {**GOOD_EST, "person": "om-for-nobody"}
    assert _run(tmp_path, monkeypatch, est=[bad]) == 1
    assert "no training notebook" in capsys.readouterr().err
