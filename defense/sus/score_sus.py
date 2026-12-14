#!/usr/bin/env python3
"""Score MedGuard SUS sessions from sus_results.csv. Honest reporting only."""
from __future__ import annotations

import csv
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "sus_results.csv"
OUT_MD = HERE / "SUS_RESULTS.md"


def parse_bool(v: str) -> int:
    v = (v or "").strip().lower()
    if v in {"1", "y", "yes", "true", "ok"}:
        return 1
    return 0


def sus_score(qs: list[int]) -> float:
    # Odd items: score - 1; even: 5 - score; sum * 2.5 → 0–100
    contrib = 0
    for i, s in enumerate(qs, start=1):
        if i % 2 == 1:
            contrib += s - 1
        else:
            contrib += 5 - s
    return contrib * 2.5


def main() -> None:
    rows = []
    with CSV_PATH.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if not row.get("participant_id") or row["participant_id"].startswith("#"):
                continue
            qs = [int(row[f"q{i}"]) for i in range(1, 11)]
            if any(q < 1 or q > 5 for q in qs):
                raise SystemExit(f"Bad Likert on {row['participant_id']}: {qs}")
            score = sus_score(qs)
            t_ok = [
                parse_bool(row["task1_ok"]),
                parse_bool(row["task2_ok"]),
                parse_bool(row["task3_ok"]),
            ]
            t_sec = [
                float(row["task1_sec"]),
                float(row["task2_sec"]),
                float(row["task3_sec"]),
            ]
            hints = [
                parse_bool(row["task1_hint"]),
                parse_bool(row["task2_hint"]),
                parse_bool(row["task3_hint"]),
            ]
            rows.append(
                {
                    "id": row["participant_id"].strip(),
                    "age": (row.get("age_band") or "").strip(),
                    "sus": score,
                    "completion": sum(t_ok) / 3.0,
                    "times": t_sec,
                    "hints": sum(hints),
                    "notes": (row.get("notes") or "").strip(),
                }
            )

    if not rows:
        OUT_MD.write_text(
            "# SUS results\n\n**n = 0** — no scored rows yet. Fill `sus_results.csv` after each session.\n",
            encoding="utf-8",
        )
        print("n=0 — wrote empty SUS_RESULTS.md")
        return

    scores = [r["sus"] for r in rows]
    completions = [r["completion"] for r in rows]
    all_times = [t for r in rows for t in r["times"]]
    med_t1 = statistics.median([r["times"][0] for r in rows])
    med_t2 = statistics.median([r["times"][1] for r in rows])
    med_t3 = statistics.median([r["times"][2] for r in rows])

    lines = [
        "# SUS results (auto-scored)",
        "",
        f"**n = {len(rows)}**",
        f"**Mean SUS = {statistics.mean(scores):.1f}** (range {min(scores):.0f}–{max(scores):.0f})",
        f"**Task completion rate = {100 * statistics.mean(completions):.0f}%** (mean of per-person 3-task success)",
        f"**Median time (s):** Task1 {med_t1:.0f} · Task2 {med_t2:.0f} · Task3 {med_t3:.0f}",
        f"**Hints given:** {sum(r['hints'] for r in rows)} across all sessions",
        "",
        "Industry rough benchmark often cited ~68; report your number honestly. **Do not write “validated.”**",
        "",
        "| ID | Age band | SUS | Tasks OK | Hints | Notes |",
        "|----|----------|-----|----------|-------|-------|",
    ]
    for r in rows:
        ok_pct = f"{100 * r['completion']:.0f}%"
        lines.append(
            f"| {r['id']} | {r['age'] or '—'} | {r['sus']:.0f} | {ok_pct} | {r['hints']} | {r['notes'] or '—'} |"
        )

    lines += [
        "",
        "## One-slide wording (copy)",
        "",
        f"Usability (SUS): n={len(rows)}, mean {statistics.mean(scores):.0f} "
        f"(range {min(scores):.0f}–{max(scores):.0f}); "
        f"task completion {100 * statistics.mean(completions):.0f}%; "
        f"median times T1/T2/T3 = {med_t1:.0f}/{med_t2:.0f}/{med_t3:.0f}s. "
        "Academic usability sample — not clinical validation.",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
