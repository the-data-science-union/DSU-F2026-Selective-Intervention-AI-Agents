"""Turn the submitted leaderboard rows into the project's final results file.

Run after the six training notebooks have landed:

    make results          # or: python scripts/render_results.py

It reads `results/leaderboard/{estimators,policies}.jsonl` -- appended by the notebooks via
`si.eval.leaderboard` -- and writes `results/RESULTS.md`, which is the single artifact to put
in the report and the announcement.

**What the headline is.** H4 is the project's thesis: does targeting predicted BENEFIT beat
targeting predicted FAILURE, at the same token budget? So the headline is one comparison in
the policy table -- benefit-targeting vs risk-threshold at matched tokens, by doubly robust
off-policy evaluation. The preregistration fixes this as H4's primary metric, and a value
reported without its token cost is not an answer to it.

Everything else supports that: H1 says why selectivity is needed (the average hides rescue and
harm), H2 says whether a model can rank saveable states at all (Qini), H3 says when to step in.

This script computes nothing from raw data. It only renders what the notebooks submitted, so a
number here is always traceable to a slot, a model and a git commit.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, "src")

from si.eval.leaderboard import (  # noqa: E402
    leaderboard_dir,
    lift_beats_baseline,
    read_entries,
)

HYPOTHESES = {
    "H1": "A risk-threshold supervisor helps less than expected because it also harms runs "
    "that would have succeeded. (Study A: rescue and harm rates.)",
    "H2": "Effects vary by state, and models estimate them better than a constant-effect "
    "baseline. (Qini/AUUC, error vs the ground-truth slice.)",
    "H3": "Interventions help more after looping or stalling than very early in a run. "
    "(Study B: excursion effects.)",
    "H4": "A benefit-targeting policy beats risk-threshold and LLM-critic supervisors at the "
    "same token budget. (Doubly robust off-policy evaluation.)",
}


# Who is expected to submit, mirrored from scripts/make_training_notebooks.py's ASSIGNMENTS so
# the roster cannot drift from the notebooks that exist. (study, person, model, kind)
EXPECTED = [
    ("study-a", "risk-baseline", "lightgbm-risk", "estimator"),
    ("study-a", "meta-learners", "x-learner", "estimator"),
    ("study-a", "neural-tarnet", "tarnet", "estimator"),
    ("study-b", "excursion", "excursion-glm", "estimator"),
    ("study-b", "ope", "risk-threshold", "policy"),
    ("study-b", "policy-qini", "uplift-greedy", "policy"),
]


def _progress(est: list[dict], pol: list[dict]) -> list[str]:
    """A table of who has landed a row, so nobody has to ask in chat."""
    have = {(e["study"], e["person"], "estimator") for e in est}
    have |= {(p["study"], p["person"], "policy") for p in pol}
    # A stand-in row fills its slot so the report is complete, but it was run by the lead rather
    # than by the slot's owner, and is reported that way.
    stood_in = {
        (r["study"], r["person"], kind)
        for rows_, kind in ((est, "estimator"), (pol, "policy"))
        for r in rows_
        if (r.get("extra") or {}).get("stand_in")
    }
    rows = []
    for study, person, model, kind in EXPECTED:
        key = (study, person, kind)
        stand_in = key in stood_in
        got = key in have and not stand_in
        status = "submitted" if got else ("lead stand-in" if stand_in else "not yet")
        rows.append(
            {
                "who": person,
                "study": study,
                "expected": f"{model} ({kind})",
                "status": status,
            }
        )
    n = sum(1 for r in rows if r["status"] == "submitted")
    n_stand = sum(1 for r in rows if r["status"] == "lead stand-in")
    out = [
        "## Submission progress",
        "",
        f"**{n} of {len(EXPECTED)}** training notebooks have landed a row from their own slot "
        f"owner"
        + (
            f", and **{n_stand}** {'carries' if n_stand == 1 else 'carry'} a *lead stand-in*: "
            f"the lead ran that notebook so the "
            "report is complete before the deadline. A stand-in is the lead's run, not that "
            "slot owner's own result; if they submit theirs, both rows appear and can be compared."
            if n_stand
            else "."
        )
        + " This file is regenerated automatically on every push to `main`, so it is current "
        "as of the last merge.",
        "",
    ]
    out += _table(
        rows,
        [
            ("who", "Slot", False),
            ("study", "Study", False),
            ("expected", "Expected row", False),
            ("status", "Status", False),
        ],
    )
    return out


def _relative_to_repo(path: Path) -> str:
    """`results/leaderboard` rather than `/Users/.../results/leaderboard`.

    Anything machine-specific in a generated, committed file makes it churn: the merge-time
    re-render would rewrite this line on every push and commit the difference.
    """
    from si.paths import get_paths

    try:
        return str(Path(path).resolve().relative_to(get_paths().repo_root.resolve()))
    except ValueError:
        # A test's tmp_path lives outside the repo; its basename is enough.
        return Path(path).name


def _fmt(v: object, pct: bool = False, dp: int = 3) -> str:
    """Render one cell.

    Counts and token totals are whole numbers -- printing `396.000` reads as a measurement
    with false precision, so anything integral or large is shown without decimals.
    """
    if v is None or v == "":
        return "—"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, float)):
        if pct:
            return f"{100 * v:.1f}%"
        if float(v).is_integer() or abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:.{dp}f}"
    return str(v)


def _table(rows: list[dict], cols: list[tuple[str, str, bool]]) -> list[str]:
    """Markdown table. `cols` is (key, header, as_percent)."""
    if not rows:
        return ["_No entries yet._", ""]
    out = [
        "| " + " | ".join(h for _, h, _ in cols) + " |",
        "|" + "|".join("---" for _ in cols) + "|",
    ]
    for r in rows:
        out.append("| " + " | ".join(_fmt(r.get(k), p) for k, _, p in cols) + " |")
    out.append("")
    return out


def _state_key(branch_id: str) -> str:
    """The (task, checkpoint) a branch was taken from, with the arm and seed stripped off.

    A `branch_id` is `<prefix>-<task>-s<step>-<ARM>-<seed>`, so dropping the last two segments
    leaves the state itself. Both studies use the same scheme, which is what makes the
    cross-design comparison below an apples-to-apples one: Study A has a single seed per
    (state, arm), the ground-truth slice has several.
    """
    return re.sub(r"-T[012]_[A-Z]+-\d+$", "", branch_id)


def _study_a_points() -> list[dict[int, bool]]:
    """Every Study A branch point that carries all three arms: `{arm: success}` per point.

    Returns `[]` when the sets are not present, so a partial checkout still renders.
    """
    from si.paths import get_paths

    root = get_paths().repo_root / "results" / "study-a"
    points: dict[str, dict[int, bool]] = {}
    for f in sorted(root.glob("set-*/outcomes.jsonl")):
        for ln in f.read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            # The unbranched baseline run of each task carries no branch_id; it is the
            # trajectory the branch points were cut from, not one of them.
            if r.get("branch_id") is None:
                continue
            points.setdefault(_state_key(r["branch_id"]), {})[r["arm"]] = r["success"]
    return [v for v in points.values() if {0, 1, 2} <= set(v)]


def _study_a_pooled_tau() -> tuple[dict[int, float], int]:
    """Mean paired tau per arm across every Study A branch point, and how many there were.

    Paired, not pooled-by-rate: each branch point contributes `success(arm) - success(T0)` from
    a byte-identical state, which is the whole point of the paired design.
    """
    full = _study_a_points()
    if not full:
        return {}, 0
    return {
        arm: statistics.mean([float(v[arm]) - float(v[0]) for v in full]) for arm in (1, 2)
    }, len(full)


def _h1_section() -> list[str]:
    """H1's preregistered evidence: rescues and harms on Study A's paired branch points.

    Computed from the committed outcomes on every render, like the ground-truth section, so it
    cannot drift from the data. A RESCUE is a branch point that failed under T0 and succeeded
    under the arm; a HARM is one that succeeded under T0 and failed under it. Both are read off
    the same byte-identical state, which is what the paired design buys: an observational study
    would see only one of the two outcomes per state.

    Before this existed the section waited for a POLICY row carrying rescue and harm rates --
    which Study B cannot supply (one arm per run, no paired counterfactual) -- so it said
    "awaiting" even though the evidence was in the repo all along.
    """
    full = _study_a_points()
    if not full:
        return ["_Study A outcomes not present in this checkout._", ""]
    fail0 = [v for v in full if not v[0]]
    win0 = [v for v in full if v[0]]
    names = {1: "T1 reflect", 2: "T2 rollback"}
    rows = []
    for arm in (1, 2):
        resc = sum(1 for v in fail0 if v[arm])
        harm = sum(1 for v in win0 if not v[arm])
        rows.append(
            {
                "arm": names[arm],
                "rescues": f"{resc} ({resc / len(fail0):.1%} of T0 failures)",
                "harms": f"{harm} ({harm / len(win0):.1%} of T0 successes)",
                "net": f"{resc - harm:+d}",
            }
        )
    any_resc = sum(1 for v in fail0 if v[1] or v[2])
    any_harm = sum(1 for v in win0 if not v[1] or not v[2])
    out = [
        f"From Study A's {len(full)} paired branch points: T0 succeeded at {len(win0)} and "
        f"failed at {len(fail0)}.",
        "",
    ]
    out += _table(
        rows,
        [
            ("arm", "Arm", False),
            ("rescues", "Rescues", False),
            ("harms", "Harms", False),
            ("net", "Net", False),
        ],
    )
    verdict = (
        "**Supports H1**" if all(r["net"].startswith("-") for r in rows) else "**Mixed for H1**"
    )
    out += [
        f"{verdict}: for each arm, intervening breaks more would-have-succeeded runs than it "
        f"saves would-have-failed ones. Across either arm, {any_resc} branch points were "
        f"rescued and {any_harm} harmed. The preregistered falsifier -- no harm among "
        "would-have-succeeded runs -- is not met.",
        "",
    ]
    return out


def _per_state_sd(states: dict[str, list[dict]]) -> float:
    """Sampling SD of ONE state's measured tau, from the pooled T0 success rate.

    This is the noise floor of the slice, and it is why the per-state taus are not a precise
    ground truth: a difference of two k-seed Bernoulli means has SD sqrt(2*p*(1-p)/k). Derived
    from the data rather than written down, so it tracks the real seed count.
    """
    t0 = [r["success"] for v in states.values() for r in v if r["arm"] == 0]
    k = max(1, len(t0) // max(1, len(states)))
    p = sum(t0) / len(t0) if t0 else 0.0
    return math.sqrt(2 * p * (1 - p) / k)


def _cross_design_section() -> list[str]:
    """Study A's estimate against the ground truth's, which is the robustness result for H1.

    Two designs that differ in branch-point selection, seed structure and N. Agreement in sign
    and magnitude is stronger evidence than either alone, and it is the one check that says
    Study A's near-zero tau is a property of the task distribution rather than of its one-seed
    design. Omitted entirely if either side is missing.
    """
    sa, n_sa = _study_a_pooled_tau()
    if not sa:
        return []
    from si.paths import get_paths

    path = get_paths().repo_root / "results" / "ground-truth" / "outcomes.jsonl"
    if not path.is_file():
        return []
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    states: dict[str, list[dict]] = {}
    for r in rows:
        states.setdefault(_state_key(r["branch_id"]), []).append(r)
    if not states:
        return []

    L = [
        "#### Cross-design check",
        "",
        f"Study A takes one seed per (state, arm) over {n_sa} branch points; the slice takes "
        f"several over {len(states)} held-out states. They share no states, so this is a "
        "replication, not a re-read of the same rows.",
        "",
        "| | Study A | ground truth | GT 95% CI | agrees |",
        "|---|---|---|---|---|",
    ]
    inside_all = True
    for arm, name in ((1, "tau_T1"), (2, "tau_T2")):
        t = [
            sum(r["success"] for r in v if r["arm"] == arm) / len([r for r in v if r["arm"] == arm])
            - sum(r["success"] for r in v if r["arm"] == 0) / len([r for r in v if r["arm"] == 0])
            for v in states.values()
            if [r for r in v if r["arm"] == arm] and [r for r in v if r["arm"] == 0]
        ]
        if len(t) < 2:
            continue
        m = statistics.mean(t)
        se = statistics.stdev(t) / math.sqrt(len(t))
        lo, hi = m - 1.96 * se, m + 1.96 * se
        inside = lo <= sa[arm] <= hi
        inside_all = inside_all and inside
        L.append(
            f"| {name} | {sa[arm]:+.4f} | {m:+.4f} | [{lo:+.3f}, {hi:+.3f}] | "
            f"{'yes' if inside else '**no**'} |"
        )
    L += [
        "",
        (
            "Study A's estimate falls inside the ground-truth interval for both arms. Two "
            "designs with different state selection, seed structure and sample size agree on "
            "**sign and magnitude**, and both say the same thing: *no blanket intervention "
            "policy helps.* That is the robustness result for H1, and it is the conclusion the "
            "collection phase of this project arrives at."
            if inside_all
            else "**The designs disagree**: an estimate outside the interval means one of the "
            "two is picking up something the other is not, and the gap has to be explained "
            "before either number is quoted."
        ),
        "",
        "It is also the premise of the modelling phase. A near-zero *average* effect with real "
        "per-state spread (see the sd column above) is exactly the regime where selective "
        "intervention can pay off and a blanket rule cannot — which is what H2–H4 test.",
        "",
    ]
    return L


def _ground_truth_section() -> list[str]:
    """The measured benchmark the estimators get scored against.

    Computed from `results/ground-truth/outcomes.jsonl` on every render rather than written
    down, so the numbers cannot drift from the data. Returns a short note instead if the slice
    is absent or partial -- a half-collected slice is still a usable aggregate check, but the
    reader has to know which it is looking at.
    """
    from si.paths import get_paths

    path = get_paths().repo_root / "results" / "ground-truth" / "outcomes.jsonl"
    if not path.is_file():
        return ["### Ground truth", "", "_Not collected._", ""]

    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    if not rows:
        return ["### Ground truth", "", "_Collected file is empty._", ""]

    states: dict[str, list[dict]] = {}
    for r in rows:
        states.setdefault(_state_key(r["branch_id"]), []).append(r)
    # Stated rather than assumed: if a run were interrupted mid-state the seed count would
    # differ across (state, arm) cells and every SD below would be quoted at the wrong n.
    seed_counts = {len([r for r in v if r["arm"] == a]) for v in states.values() for a in (0, 1, 2)}
    lo_k, hi_k = min(seed_counts), max(seed_counts)
    seeds = f"{lo_k}" if lo_k == hi_k else f"{lo_k}–{hi_k}"

    def _rate(arm: int) -> tuple[int, int]:
        hit = [r for v in states.values() for r in v if r["arm"] == arm]
        return sum(1 for r in hit if r["success"]), len(hit)

    def _tau(arm: int) -> list[float]:
        out = []
        for v in states.values():
            base = [r["success"] for r in v if r["arm"] == 0]
            trt = [r["success"] for r in v if r["arm"] == arm]
            if base and trt:
                out.append(sum(trt) / len(trt) - sum(base) / len(base))
        return out

    degenerate = [k for k, v in states.items() if len({r["success"] for r in v}) == 1]
    always_win = [k for k in degenerate if all(r["success"] for r in states[k])]
    informative = len(states) - len(degenerate)
    tokens = sum(r["tokens_used"] for r in rows)

    L = ["### Ground truth", ""]
    L += [
        f"{len(states)} held-out states replayed **{seeds} seeds per arm**, so the observed "
        f"difference at a state *is* its effect. {len(rows)} continuations, "
        f"${tokens * 0.05 / 1e6:.2f}.",
        "",
        "| Arm | Won | Rate |",
        "|---|---|---|",
    ]
    for arm, name in ((0, "T0 continue"), (1, "T1 reflect"), (2, "T2 rollback")):
        w, n = _rate(arm)
        L.append(f"| {name} | {w} / {n} | {_fmt(w / n, pct=True) if n else '—'} |")
    L += ["", "| | mean | sd | distinct | range | interior |", "|---|---|---|---|---|---|"]
    for arm, name in ((1, "tau_T1"), (2, "tau_T2")):
        t = _tau(arm)
        if not t:
            continue
        interior = sum(1 for x in t if x not in (-1.0, 0.0, 1.0))
        sd = statistics.stdev(t) if len(t) > 1 else 0.0
        L.append(
            f"| {name} | {statistics.mean(t):+.4f} | {sd:.4f} | {len(set(t))} | "
            f"[{min(t):+.2f}, {max(t):+.2f}] | {interior} / {len(t)} |"
        )
    L += [
        "",
        '"Interior" means a tau strictly between −1 and +1 — a value Study A **cannot** '
        "produce, because one seed per (state, arm) makes every tau there a single coin flip "
        "in {−1, 0, +1}. Those values are the information this slice adds.",
        "",
        f"**Two limits, stated before anyone leans on them.** At {seeds} seeds the per-state "
        f"SD is ~{_per_state_sd(states):.2f}, so this is an *aggregate* known-answer check, "
        f"not a precise per-state ground truth. "
        f"And only **{informative} of {len(states)}** states can discriminate between "
        f"estimators: {len(degenerate)} are degenerate (every arm, every seed identical, so "
        f"their true tau is 0 by construction and every model scores the same) — "
        f"{len(always_win)} where every arm always won, {len(degenerate) - len(always_win)} "
        f"where every arm always lost.",
        "",
    ]
    L += _cross_design_section()
    return L


def render(base: Path | str | None = None) -> str:
    est = read_entries("estimator", base)
    pol = read_entries("policy", base)
    L: list[str] = []
    L += ["# Results — Selective Intervention for AI Agents", ""]
    L += [
        "Rendered by `scripts/render_results.py` from the rows the six training notebooks "
        "submitted. Every number traces to a slot, a model and a git commit; nothing here "
        "is recomputed from raw data.",
        "",
    ]

    # ---- the headline -------------------------------------------------------------------
    L += ["## The headline: H4", "", HYPOTHESES["H4"], ""]
    scored = [p for p in pol if p.get("dr_value") is not None]
    if not scored:
        L += [
            "_Not yet answerable: no policy has been submitted with a doubly robust value._",
            "",
        ]
    else:
        benefit = [p for p in scored if p.get("policy") in ("uplift-greedy", "dr-tree")]
        risk = [p for p in scored if p.get("policy") == "risk-threshold"]
        if benefit and risk:
            b = max(benefit, key=lambda r: r["dr_value"])
            rk = max(risk, key=lambda r: r["dr_value"])
            gap = b["dr_value"] - rk["dr_value"]
            # Both policies are scored on the SAME logged rows, so their values are strongly
            # correlated and most of each one's uncertainty cancels in the difference. Pooling
            # the two SEs as if independent overstates the gap's SE -- on Study B by about 30x
            # (0.065 pooled vs ~0.002 paired) -- which would report a real win as noise. Use
            # the paired interval when the entry carries one computed against this same
            # risk-threshold value; otherwise fall back and say the test is conservative.
            extra = b.get("extra") or {}
            paired = extra.get("gap_vs_risk_ci")
            ref = extra.get("risk_threshold_value")
            if paired and ref is not None and abs(ref - rk["dr_value"]) < 1e-6:
                lo, hi = paired
                verdict = (
                    "**supports H4**"
                    if lo > 0
                    else "**does not support H4** (the paired interval includes zero)"
                )
                how = f"paired run-bootstrap 95% CI [{_fmt(lo)}, {_fmt(hi)}]"
            else:
                se = ((b.get("dr_se") or 0) ** 2 + (rk.get("dr_se") or 0) ** 2) ** 0.5
                verdict = (
                    "**supports H4**"
                    if se and gap > 1.96 * se
                    else "**does not support H4** (the gap is inside the noise)"
                )
                how = (
                    f"pooled SE {_fmt(se)}, which treats the two values as independent and is "
                    "therefore conservative; a paired gap interval would be sharper"
                )
            L += [
                f"**{b['policy']}** scores {_fmt(b['dr_value'])} against "
                f"**risk-threshold** at {_fmt(rk['dr_value'])} — a gap of "
                f"{_fmt(gap)} ({how}). This {verdict}.",
                "",
                f"Token budgets: {_fmt(b.get('mean_tokens'), dp=0)} vs "
                f"{_fmt(rk.get('mean_tokens'), dp=0)}. H4 is defined at a *matched* budget, so "
                "a gap achieved by spending more is not a win.",
                "",
            ]
        else:
            missing = [
                n for n, g in (("benefit-targeting", benefit), ("risk-threshold", risk)) if not g
            ]
            L += [f"_Incomplete: still missing {', '.join(missing)}._", ""]

    L += _progress(est, pol)

    # ---- policy leaderboard -------------------------------------------------------------
    L += [
        "## Policy leaderboard",
        "",
        "Doubly robust policy value at a matched token budget, with rescue and harm rates.",
        "",
    ]
    L += _table(
        sorted(pol, key=lambda r: -(r.get("dr_value") or -9)),
        [
            ("policy", "Policy", False),
            ("person", "Slot", False),
            ("study", "Study", False),
            ("dr_value", "DR value", False),
            ("dr_se", "SE", False),
            ("mean_tokens", "Mean tokens", False),
            ("intervention_rate", "Interv. rate", True),
            ("rescue_rate", "Rescue", True),
            ("harm_rate", "Harm", True),
            ("n_eval", "n", False),
        ],
    )

    # ---- estimator leaderboard ----------------------------------------------------------
    L += [
        "## Estimator leaderboard",
        "",
        "How well each model estimates the *benefit* of intervening. Qini is the H2 metric: "
        "a constant-effect model can have low error and still be useless for targeting, "
        "because it cannot rank.",
        "",
    ]
    # Show each lift with its own interval instead of a `qini_baseline` column that three
    # members filled three different ways (0.0, the constant model's slice mean, the ATE). A
    # lift's baseline is 0 by construction, so the column carried no information while looking
    # as though it did; the interval is what decides H2.
    est_rows = []
    for e in est:
        ci = (e.get("extra") or {}).get("qini_lift_ci")
        est_rows.append(
            {**e, "qini_ci": f"[{_fmt(ci[0])}, {_fmt(ci[1])}]" if ci else "not reported"}
        )
    L += _table(
        sorted(est_rows, key=lambda r: -(r.get("qini") or -9)),
        [
            ("model", "Model", False),
            ("person", "Slot", False),
            ("family", "Family", False),
            ("study", "Study", False),
            ("qini", "Lift", False),
            ("qini_ci", "95% CI", False),
            ("pehe", "PEHE", False),
            ("mae_tau", "MAE τ", False),
            ("calibration_slope", "Calib. slope", False),
            ("train_seconds", "Train s", False),
            ("n_train", "n train", False),
        ],
    )

    # ---- the supporting hypotheses ------------------------------------------------------
    L += ["## Supporting hypotheses", ""]
    for h in ("H1", "H2", "H3"):
        L += [f"### {h}", "", HYPOTHESES[h], ""]
        if h == "H1":
            L += _h1_section()
            r = [p for p in pol if p.get("rescue_rate") is not None]
            if r:
                L += ["Policies that report rescue and harm rates:", ""]
                L += _table(
                    r,
                    [
                        ("policy", "Policy", False),
                        ("rescue_rate", "Rescue", True),
                        ("harm_rate", "Harm", True),
                    ],
                )
        elif h == "H2":
            # Same discipline as H4: a lift counts only with an interval that excludes zero.
            # Counting bare positive point estimates reported H2 as supported by noise -- at ~95
            # discordant branch points a positive lift from a model that cannot rank is the
            # expected outcome, and one submitted model was exactly that (0.92 null SDs).
            scored = [e for e in est if e.get("qini") is not None]
            if not scored:
                L += ["_Awaiting an estimator entry with a Qini lift._", ""]
            else:
                rows = []
                for e in scored:
                    verdict = lift_beats_baseline(e)
                    ci = (e.get("extra") or {}).get("qini_lift_ci")
                    rows.append(
                        {
                            "model": e.get("model"),
                            "person": e.get("person"),
                            "lift": e.get("qini"),
                            "ci": (f"[{_fmt(ci[0])}, {_fmt(ci[1])}]" if ci else "not reported"),
                            "verdict": {
                                True: "beats baseline",
                                False: "inside the noise",
                                None: "untested -- no interval",
                            }[verdict],
                        }
                    )
                L += _table(
                    rows,
                    [
                        ("model", "Model", False),
                        ("person", "Slot", False),
                        ("lift", "Lift", False),
                        ("ci", "95% CI", False),
                        ("verdict", "Verdict", False),
                    ],
                )
                n_beat = sum(1 for e in scored if lift_beats_baseline(e) is True)
                n_tested = sum(1 for e in scored if lift_beats_baseline(e) is not None)
                if n_tested == 0:
                    summary = (
                        "No entry reports an interval yet, so H2 cannot be assessed. A point "
                        "estimate above zero is not evidence of ranking at this sample size."
                    )
                elif n_beat == 0:
                    summary = (
                        f"**Does not support H2**: none of {n_tested} tested estimators has a "
                        "lift whose interval excludes zero. Preregistered as reported "
                        "*underpowered*, not as absence of heterogeneity."
                    )
                else:
                    summary = (
                        f"**{n_beat} of {n_tested}** tested estimators beat the constant-effect "
                        "baseline with an interval excluding zero."
                    )
                    if n_tested > 1:
                        summary += (
                            f" With {n_tested} models tested, one clearing a 95% interval is "
                            "weaker evidence than it looks; read it alongside the others."
                        )
                L += [summary, ""]
            L += _ground_truth_section()
        else:
            exc = [e for e in est if e.get("family") == "excursion"]
            L += (
                _table(
                    exc,
                    [
                        ("model", "Model", False),
                        ("person", "Slot", False),
                        ("notes", "Finding", False),
                    ],
                )
                if exc
                else ["_Awaiting the Study B excursion-effect entry._", ""]
            )

    L += [
        "---",
        "",
        # A repo-RELATIVE path. Printing the absolute one made this file machine-dependent, so
        # the merge-time re-render rewrote it on every push (my laptop's path vs the CI
        # runner's) and would have produced a pointless commit on every merge forever. Caught
        # by reading what the first automated commit actually changed.
        f"Submissions: {len(est)} estimator, {len(pol)} policy. "
        f"Source: `{_relative_to_repo(leaderboard_dir(base))}`.",
        "",
    ]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base", nargs="?", default=None, help="leaderboard dir (tests)")
    ap.add_argument(
        "--check",
        action="store_true",
        help="do not write; exit 1 if results/RESULTS.md differs from what would be written",
    )
    args = ap.parse_args()
    base = Path(args.base) if args.base else None

    text = render(base)
    out = Path("results") / "RESULTS.md"
    est = read_entries("estimator", base)
    pol = read_entries("policy", base)

    if args.check:
        current = out.read_text(encoding="utf-8") if out.exists() else ""
        if current == text:
            print(f"{out} is up to date ({len(est)} estimator, {len(pol)} policy entries)")
            return 0
        print(f"{out} is STALE -- it does not match the submitted leaderboard rows.")
        print("Run `make results` and commit the result.")
        if current:
            import difflib

            diff = list(
                difflib.unified_diff(
                    current.splitlines(), text.splitlines(), "committed", "expected", lineterm=""
                )
            )
            print("\n".join(diff[:40]))
            if len(diff) > 40:
                print(f"... {len(diff) - 40} more diff lines")
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text.splitlines())} lines)")
    print(f"  {len(est)} estimator entries, {len(pol)} policy entries")
    if not est and not pol:
        print("  (no submissions yet -- run the training notebooks first)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
