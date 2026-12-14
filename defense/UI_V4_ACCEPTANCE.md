# UI v4 acceptance — 2026-12-14

**Course:** SE 4004 · **ID:** 220717702  
**Tag:** `ui-v4-2026-12-14`  
**Build:** `backend/app/static/demo.html`

## Feature checks

| Item | Result |
|------|--------|
| Demo patient from empty storage | Pass (Warfarin, Aspirin, Simvastatin, Amiodarone) |
| Add conflicting drug + sticky Save/Cancel | Pass |
| Cancel clears pending | Pass |
| Allergy warning (rule-based) | Pass |
| “false” / head-disagreement pair (Warfarin+Ibuprofen) | Pass — disagree note + no Advisory in banner |
| DrugBank reference strip when edge + quiet/false | Pass on Warfarin+Ibuprofen |
| Offline assistant copy | Pass |
| Server ready banner | Pass |
| A+ text size | Pass (100% → 112%) |
| Use / Learn nav groups | Pass |
| Add button on Check tab | Pass |
| Reset only in danger zone + confirm | Pass |
| Edit times → Today updates | Pass (07:30) |
| 4-drug analyze progress counts | Pass (1…6 of 6) |
| `alert(` in demo.html | **0** |

## Live demo pairs ×5 (warm server)

| Pair | Stable labels | Latency (ms) | Notes |
|------|---------------|--------------|-------|
| Warfarin + Aspirin | advise / danger · KG edge | 240–264 | Success demo |
| Warfarin + Ibuprofen | false / danger · KG edge | 234–254 | Head disagreement + reference strip |
| St John’s Wort + Warfarin | false / safe · **no local KG edge** | 236–256 | True miss; strip N/A without edge |

Vitamin C + Vitamin D probe: false / warning (false alarm; do not demo as success).

## Honest gaps still noted

- Local KG has **no** known_interaction edge for “St John’s Wort” + Warfarin under that string — reference strip cannot appear for that probe.
- SUS sessions still **not done** (heuristic review instead).
- After this tag: **do not change code** until after defense unless a critical blocker appears.
