# One-slide error analysis (corrected categories)

**Course:** SE 4004 · **Student ID:** 220717702

## Title
Error analysis — three different failure modes (live demo probes)

Do **not** mix these categories. Several “false + danger” cases are **not** misses.

**Before calling a “real interaction”:** cross-check DrugBank / local KG edge. True miss = documented interaction called safe. Head disagreement = interaction head says false while severity still warns (UI shows safer warning + “Model heads disagree”).

---

## 1 · False alarms (severity over-prediction)

| Pair | Model | Note |
|------|-------|------|
| Vitamin C + Vitamin D | false / **warning** | No meaningful DDI; severity over-called |
| Multivitamin + Loratadine | advise / **danger** | Routine OTC; danger over-called |
| Loratadine + Cetirizine | advise / **danger** | Duplicate antihistamine → caution at most, not danger |

**Spoken:** “Vitamin C and Vitamin D is a false alarm. We do not hide it.”

---

## 2 · True miss (under-call of risk)

| Pair | Model | Note |
|------|-------|------|
| St John’s Wort + Warfarin | effect / **safe** | Documented DrugBank/clinical interaction; model says **safe** — worst safety case (UI should show DrugBank reference strip when KG edge exists) |

**Spoken:** “This is the case we treat as a true miss.”

---

## 3 · Head disagreement (not a miss)

| Pair | Model | Note |
|------|-------|------|
| Warfarin + Ibuprofen | **false** / danger | Heads contradict; banner still warns |
| Amiodarone + Digoxin | **false** / danger | Same pattern |

**Why this is not a miss:** severity drives the banner, so the user still sees a warning.

**Architecture note (hypothesis, not a finding):** interaction and severity sit on **separate checkpoints** with **no consistency layer** (“heads are independent” — May report). Working hypothesis: that setup allows contradictory labels.

**UI policy (what you say):** when the heads disagree, we show the **safer warning** plus the **DrugBank reference** where available. The UI may show “Potential interaction (model uncertainty)” instead of a bare “no interaction” when severity is not safe.

---

## Demo policy

| Use for | Pair |
|---------|------|
| Live success walkthrough | Warfarin + Aspirin (etc.) |
| False-alarm talk | Vitamin C + Vitamin D |
| True-miss talk | St John’s Wort + Warfarin |
| Head-disagreement talk | Warfarin + Ibuprofen or Amiodarone + Digoxin |
