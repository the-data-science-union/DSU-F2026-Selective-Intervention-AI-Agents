"""Turn the members' leaderboard rows into the project's final results file.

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
number here is always traceable to a member, a model and a git commit.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "src")

from si.eval.leaderboard import leaderboard_dir, read_entries  # noqa: E402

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


def render(base: Path | str | None = None) -> str:
    est = read_entries("estimator", base)
    pol = read_entries("policy", base)
    L: list[str] = []
    L += ["# Results — Selective Intervention for AI Agents", ""]
    L += [
        "Rendered by `scripts/render_results.py` from the rows the six training notebooks "
        "submitted. Every number traces to a member, a model and a git commit; nothing here "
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
            se = ((b.get("dr_se") or 0) ** 2 + (rk.get("dr_se") or 0) ** 2) ** 0.5
            verdict = (
                "**supports H4**"
                if se and gap > 1.96 * se
                else "**does not support H4** (the gap is inside the noise)"
            )
            L += [
                f"**{b['policy']}** scores {_fmt(b['dr_value'])} against "
                f"**risk-threshold** at {_fmt(rk['dr_value'])} — a gap of "
                f"{_fmt(gap)} (pooled SE {_fmt(se)}). This {verdict}.",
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
            ("person", "By", False),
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
    L += _table(
        sorted(est, key=lambda r: -(r.get("qini") or -9)),
        [
            ("model", "Model", False),
            ("person", "By", False),
            ("family", "Family", False),
            ("study", "Study", False),
            ("qini", "Qini", False),
            ("qini_baseline", "Qini (const.)", False),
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
            r = [p for p in pol if p.get("rescue_rate") is not None]
            if r:
                L += _table(
                    r,
                    [
                        ("policy", "Policy", False),
                        ("rescue_rate", "Rescue", True),
                        ("harm_rate", "Harm", True),
                    ],
                )
            else:
                L += ["_Awaiting a policy entry carrying rescue and harm rates._", ""]
        elif h == "H2":
            beat = [
                e
                for e in est
                if e.get("qini") is not None
                and e.get("qini_baseline") is not None
                and e["qini"] > e["qini_baseline"]
            ]
            L += [
                f"{len(beat)} of {len([e for e in est if e.get('qini') is not None])} "
                "submitted estimators beat the constant-effect baseline on Qini.",
                "",
            ]
        else:
            exc = [e for e in est if e.get("family") == "excursion"]
            L += (
                _table(
                    exc,
                    [
                        ("model", "Model", False),
                        ("person", "By", False),
                        ("notes", "Finding", False),
                    ],
                )
                if exc
                else ["_Awaiting the Study B excursion-effect entry._", ""]
            )

    L += [
        "---",
        "",
        f"Submissions: {len(est)} estimator, {len(pol)} policy. Source: `{leaderboard_dir(base)}`.",
        "",
    ]
    return "\n".join(L)


def main() -> int:
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    text = render(base)
    out = Path("results") / "RESULTS.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text.splitlines())} lines)")
    est = read_entries("estimator", base)
    pol = read_entries("policy", base)
    print(f"  {len(est)} estimator entries, {len(pol)} policy entries")
    if not est and not pol:
        print("  (no submissions yet -- members run their notebooks first)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
