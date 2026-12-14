# SUS sessions — ~4 hours over 2 days

Server must be running: `http://127.0.0.1:8000/`  
Before each person: hard refresh → My medications → **Reset** → **Load demo patient**.

## Day 1 — Pilot + first block (~2 hours)

| Slot | ID | Who (your note only) | Done? |
|------|----|----------------------|-------|
| 0:00–0:20 | **P0 pilot** | Friend — fix wording after this | |
| 0:25–0:45 | P1 | | |
| 0:50–1:10 | P2 | | |
| 1:15–1:35 | P3 | | |
| 1:40–2:00 | P4 | | |
| Buffer | — | Fix any quick UI issues from problem log | |

## Day 2 — Finish sample (~2 hours)

| Slot | ID | Who (your note only) | Done? |
|------|----|----------------------|-------|
| 0:00–0:20 | P5 | | |
| 0:25–0:45 | P6 | | |
| 0:50–1:10 | P7 | | |
| 1:15–1:35 | P8 | | |
| 1:40–2:00 | P9 (optional P10) | Prefer age 50+ if possible | |
| End | — | Run `score_sus.py` → fill one-slide results | |

**Target:** at least **6** completed (P0 pilot can be excluded from mean if wording changed a lot; note that on the slide).

## After each person

1. Fill one row in `sus_results.csv`  
2. Add any friction to `problem_log.md`  
3. Paste the row here in chat if you want me to score/spot-check live
