# UI v5 acceptance — inference trace stepper

**Course:** SE 4004 · **ID:** 220717702  
**Branch:** `ui-v5` · **Tag:** `ui-v5-2026-12-14`  
**Fallback:** `ui-v4-2026-12-14` (present v5 only if this file’s checks stay green)

## What shipped

- Backend: optional `trace: true` on `/api/analyze` → real timings, tokens, spans, pooling, architecture dims, rule flags. Default path unchanged (`trace` is null).
- Frontend: “How this was computed” stages 1–10, time-split bar, amber missing-data cards, “Show how this was computed” from Check / multi / add-medicine.
- Amber example: `Vitamin D — Lipinski features missing → zero vector used`.

## Checks

| Item | Result |
|------|--------|
| Request without `trace` | `trace: null` |
| Warfarin + Aspirin + Show how… | Button present; stages 1–10 rendered |
| Time bar + total_ms | Pass (real server timings) |
| Pooling | span-mean for both drugs |
| Template sentence amber (stage 2) | Pass |
| Fusion dims labeled fixed (KG 128 / Lipinski 5) | Pass |
| Dual forward flag | true |
| Amber Lipinski missing (Vitamin C+D) | Pass on results + pipeline |
| Live pairs ×5 | Stable labels (below) |

## Live pairs ×5

| Pair | Labels | Trace |
|------|--------|-------|
| Warfarin + Aspirin | advise / danger | yes · ~236–260 ms server |
| Warfarin + Ibuprofen | false / danger | yes |
| St John’s Wort + Warfarin | false / safe | yes |

## Examiner script (~60s)

1. Check interactions → Warfarin + Aspirin → Analyze.  
2. Click **Show how this was computed**.  
3. Walk stages 1→10 (template → tokens → span-mean → KG/Lipinski → fusion dims → two forwards → heads).

## Honesty

- Missing numbers show **not measured** (never invented).  
- Architecture dims are **fixed**, not per-request measurements.  
- v4 remains the safe demo if anything regresses.
