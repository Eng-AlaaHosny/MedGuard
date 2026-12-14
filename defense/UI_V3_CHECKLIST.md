# UI v3 checklist — 14 Dec 2026

Tag: `ui-v3-2026-12-14`  
Keep all **8** tabs (including Evidence).

## Confirmed

| # | Item | Result |
|---|------|--------|
| 1 | Server + models | Ready |
| 2 | Home | Loads; CTAs present |
| 3 | Warfarin + Aspirin | Danger / advise; evidence; confidence |
| 4 | Heatmap | Multi-drug pair matrix renders |
| 5 | KG API | Subgraph nodes/edges OK |
| 6 | Footer | Persistent disclaimer |
| 7 | Demo patient (empty → load) | 4 meds (Warfarin, Aspirin, Simvastatin, Amiodarone); Today ring **0 of 6 doses done** |
| 8 | Conflict before save + Cancel | Ibuprofen vs list → conflict cards; Cancel clears pending; med count unchanged |
| 9 | Allergy match | Warfarin allergy → `rule-based, not AI` chip; `drugMatchesAllergy` true |
| 10 | False-class wording | Vitamin C + Vitamin D → `false` / warning → banner **Potential interaction (model uncertainty)** (not bare “No interaction detected”) |
| 11 | Assistant disabled message | “optional chat assistant is not enabled…” |
| 12 | Server stopped | Banner: **Server not ready — cannot reach /api/health** (error class) |
| 13 | A+ text | `--text-scale` 1 → 1.25 |
| 14 | Evidence numbers | Per-class F1 + confusion matrices match `defense_eval.json` (e.g. false F1 0.8804, CM 1141) |

## Screenshots

`defense/screenshots/` — `01-home` … `08-about` (heatmap shot is `03-check-interactions-heatmap.png`).

## SUS

Pack ready: `defense/SUS_TEST_PACK.md` — recruit 6–10 people tonight.
