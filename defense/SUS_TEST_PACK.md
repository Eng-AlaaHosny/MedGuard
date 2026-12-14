# MedGuard SUS test pack (defense week)

**Recruit:** 6–10 people (classmates, friends, family OK). Prefer at least 2 people 50+.  
**Time per person:** ~12–18 minutes  
**Device:** your defense laptop at `http://127.0.0.1:8000/` (server running).  
**Before each session:** hard-refresh; on **My medications** click **Reset**, then **Load demo patient** so everyone starts from the same list.  
**Never** ask participants for real medication information — demo patient only.

---

## Session rules (follow every time)

1. **Pilot first.** Run one friend as P0. Fix any task wording that confused them. Then run the other 5–9.
2. **Don’t help.** If stuck, note *where* and *how long*. Let them struggle ~**60 seconds** before a hint, and **record that you hinted**.
3. **Demo patient only.** No real meds, allergies, or health data.
4. **Verbal consent.** “This is an academic usability test, anonymous (P1, P2…), not medical advice. You can stop anytime. OK?”
5. **Anonymous IDs only** (P1…P10). No names on sheets.
6. **Log every problem.** Quick fixes before Friday freeze. Slide line: *Found problem → fixed → re-tested*.
7. **Report honestly.** n, mean SUS, range, task completion rate, median time per task. **Do not write “validated.”**

---

## Script for the facilitator (you)

1. Consent (verbal). Assign ID Pn.
2. Open Home. Do **not** coach unless stuck >60s.
3. Run the three timed tasks (stopwatch).
4. Hand the SUS form (paper).
5. Thank them. Fill observation sheet.

---

## Three timed tasks (demo patient only)

| # | Task | Success | Time | Hint? (Y/N) |
|---|------|---------|------|-------------|
| 1 | Confirm the demo patient list is loaded. Open **Today**. Say the progress ring text (e.g. “0 of 6 doses done”). | Ring readable; list present | | |
| 2 | **Check interactions:** analyse **Warfarin + Aspirin**. Point to severity, what to do, and one evidence line. | Banner + guidance + evidence | | |
| 3 | Add **Ibuprofen**, wait for conflict cards (danger should appear **first**), then **Cancel** without saving. | Cards ordered danger→…; Cancel clears | | |

**Observation codes:** H = hesitated · A = asked for help · E = error recovered · S = succeeded first try · Hint = you intervened after ~60s

---

## System Usability Scale (10 statements)

Score each **1–5**: 1 = Strongly disagree … 5 = Strongly agree

1. I think that I would like to use this system frequently.  
2. I found the system unnecessarily complex.  
3. I thought the system was easy to use.  
4. I think that I would need the support of a technical person to be able to use this system.  
5. I found the various functions in this system were well integrated.  
6. I thought there was too much inconsistency in this system.  
7. I would imagine that most people would learn to use this system very quickly.  
8. I found the system very cumbersome to use.  
9. I felt very confident using the system.  
10. I needed to learn a lot of things before I could get going with this system.

---

## Scoring (standard SUS)

- **Odd** items (1,3,5,7,9): `score − 1`  
- **Even** items (2,4,6,8,10): `5 − score`  
- Sum the ten contributions → multiply by **2.5** → SUS **0–100**

Report **mean**, **min**, **max**, **n**. Published studies often average around **~68** — treat your number as descriptive for a small student sample, not a product claim. **Do not say “validated.”**

---

## Observation sheet

| ID | Age band | T1 s | T2 s | T3 s | Completion (Y/N ×3) | Hints | Problems logged | SUS |
|----|----------|------|------|------|---------------------|-------|-----------------|-----|
| P0 (pilot) | | | | | | | | |
| P1 | | | | | | | | |
| P2 | | | | | | | | |
| P3 | | | | | | | | |
| P4 | | | | | | | | |
| P5 | | | | | | | | |
| P6 | | | | | | | | |
| P7 | | | | | | | | |
| P8 | | | | | | | | |
| P9 | | | | | | | | |

**Problem log (fix before Friday freeze):**

| # | Who | What broke / confused | Fix | Re-tested? |
|---|-----|------------------------|-----|------------|
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |

---

## One-slide results template

**Title:** Usability (SUS) — formative study (not validation)

- n = __ (pilot separate / included: __)  
- Mean SUS = __ (min __, max __); literature average ≈ 68 for context only  
- Task completion: __ / __ ; median times T1 __ · T2 __ · T3 __  
- What worked: …  
- Friction + fixes: “Found → fixed → re-tested” …  
- Limitation: small anonymous sample; demo patient only; **not** a clinical usability validation  

---

## Recruiting message

Hi — for my MedGuard graduation demo I need 10–15 minutes for a short usability test (3 tasks on a demo patient + a 10-question form). Academic only, anonymous, not medical advice, no real medication data. Can you do it tonight or tomorrow? Laptop provided.
