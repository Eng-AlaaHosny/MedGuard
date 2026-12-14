# MedGuard heuristic evaluation + task walkthrough + a11y

**Date:** 2026-12-14 · **UI:** `backend/app/static/demo.html` @ `http://127.0.0.1:8000/`  
**Method:** Nielsen’s 10 heuristics (all 8 tabs), expert task walkthrough (timed), elderly a11y goals check.  
**Severity:** 1 = minor · 2 = moderate · 3 = major (blocks goal / high confusion)

---

## Quick fixes applied this pass

| Fix | Heuristic |
|-----|-----------|
| Severity **colour + emoji icon** on My medications conflict cards (parity with Check) | Consistency / recognition |
| Global **`:focus-visible`** rings on tabs, buttons, inputs | Visibility of status / a11y |
| Tabs: **`aria-controls`**, panels **`role="tabpanel"`**, arrow-key roving tabindex | Standards / keyboard |
| Text size: **`aria-label`** on A±, live region on % label | Visibility / a11y |
| **Enter** in add-medication fields triggers Check | Error prevention / efficiency |

---

## Heuristic issues (one line each)

### 1. Visibility of system status
| Sev | Status | Issue |
|-----|--------|-------|
| 1 | fixed-ish | Health banner shows ready/loading/error (`aria-live`) — good. |
| 2 | known | Pair-check progress (“Checking pair 1 of N…”) is a quiet text span; easy to miss while waiting 5–10s. |
| 1 | known | Today ring updates, but marking Taken has no toast — only meta text + ring change. |

### 2. Match between system and real world
| Sev | Status | Issue |
|-----|--------|-------|
| 2 | known | Interaction labels like “Advisory / Monitoring required” vs severity “danger” can sound contradictory to lay users. |
| 1 | known | “Food note — your note only” is honest but easy to misread as clinical advice. |

### 3. User control and freedom
| Sev | Status | Issue |
|-----|--------|-------|
| 1 | ok | Cancel on pending add; Undo on Today after Taken/Skip. |
| 2 | known | Reset clears all meds with confirm — no granular “remove last add” undo. |
| 2 | known | No way to edit an existing medicine’s times without remove + re-add (re-runs all pair checks). |

### 4. Consistency and standards
| Sev | Status | Issue |
|-----|--------|-------|
| 2 | **fixed** | Patient conflict cards lacked icons while Check banner used colour+icon — now aligned. |
| 2 | known | Primary actions styled three ways (`btn-primary`, blue `patient-mini-btn`, `#analyze-btn`). |
| 1 | **fixed** | Tab widgets missing `aria-controls` / `tabpanel` — wired. |
| 2 | known | Home CTA “Check interactions” duplicates the tab name; “Check my medications” ≠ tab “My medications”. |

### 5. Error prevention
| Sev | Status | Issue |
|-----|--------|-------|
| 1 | ok | Analyze disabled until ≥2 drugs; duplicate med name blocked; active cap 12. |
| 2 | known | Validation uses browser `alert()` (blocks UI; no inline field errors). |
| 2 | known | HH:MM times are free text — typos (`8:00`, `8am`) fail with an alert rather than a forgiving parser. |
| 1 | **fixed** | Enter in name field did nothing — now runs Check. |
| 3 | known | Load demo / Reset sit adjacent; a slip + confirm habit could wipe a carefully built list (confirm helps, still risky). |

### 6. Recognition rather than recall
| Sev | Status | Issue |
|-----|--------|-------|
| 2 | known | Eight top-level tabs overload first-time (esp. elderly) users — defense vs patient IA conflict. |
| 2 | known | Check tab requires remembering to press Enter after each drug name (placeholder helps; no visible “Add” button). |
| 1 | ok | Demo patient + examples reduce blank-slate recall. |

### 7. Flexibility and efficiency of use
| Sev | Status | Issue |
|-----|--------|-------|
| 1 | **fixed** | Keyboard: tablist arrows + Enter-to-check on patient form. |
| 2 | known | Adding the nth medicine re-checks against all prior meds (latency grows; no “skip check, save anyway”). |

### 8. Aesthetic and minimalist design
| Sev | Status | Issue |
|-----|--------|-------|
| 2 | known | Evidence / About are dense academic tables — fine for defense, noisy if a patient lands there. |
| 1 | known | Persistent footer disclaimer + in-panel disclaimers repeat (safe medically, cluttered visually). |

### 9. Help users recognize, diagnose, and recover from errors
| Sev | Status | Issue |
|-----|--------|-------|
| 2 | known | API failures surface as `alert(err.message)` — no retry control in-page. |
| 1 | ok | KG tab has `role="alert"` error line. |
| 2 | known | “Data limited” chips appear, but users may not know what to do next. |

### 10. Help and documentation
| Sev | Status | Issue |
|-----|--------|-------|
| 2 | known | No short “first 60 seconds” tour; How it works is engineering, not task help. |
| 1 | ok | Inline hints on allergy rule, Today not-push, academic disclaimer. |

---

## Task walkthrough (expert path on live demo)

Server warm; text scale reset to 100% for counts. Times include model latency.

### Task A — Add three medicines (Warfarin, Aspirin, Ibuprofen)

| Metric | Result |
|--------|--------|
| **Clicks / key actions** | **13** (1× tab + per med: focus name, optional times edit, Check, Save) |
| **Time** | **~18 s** wall (1st add instant; 2nd pair-check ~6.1 s; 3rd ~1.0 s warm) |
| **Success** | Yes — 3 active meds |

**First-time confusion points**
1. “Check conflicts, then save” is two steps — users may expect one-click Save.
2. After Check, Save/Cancel appear *below* long conflict cards — easy to miss without scrolling.
3. Times default `08:00, 20:00` may be kept accidentally for drugs that aren’t BID.
4. Waiting on pair checks has weak progress affordance (severity 2).

### Task B — Check a conflict (Warfarin + Aspirin on Check interactions)

| Metric | Result |
|--------|--------|
| **Clicks / key actions** | **6** (tab + type/Enter ×2 + Analyze) |
| **Time** | **~1–3 s** warm (~0.3 s API measured) |
| **Success** | Yes — danger banner, colour + 🚨 icon, confidences shown |

**First-time confusion points**
1. No visible “Add drug” button — Enter-only is easy to miss.
2. Analyze stays disabled until two tags exist — unclear why if user typed but didn’t Enter.
3. “Danger” + “Advisory / Monitoring” wording tension (heuristic 2).

### Task C — Mark a dose taken

| Metric | Result |
|--------|--------|
| **Clicks / key actions** | **2** (Today tab + Taken) |
| **Time** | **&lt;1 s** |
| **Success** | Yes — ring “1 of 4 doses done · 1 taken” |

**First-time confusion points**
1. Today is empty until meds have times on My medications — link between tabs not obvious.
2. Multiple rows share the same clock time (e.g. several 08:00) — which pill is which relies on name only.
3. Undo exists but only after Taken/Skip; labelling is small.

---

## Accessibility check (elderly-user goals)

### Text-size toggle
| Item | Observed |
|------|----------|
| Control | A− / % / A+ in access bar (`role="group"`, labels on buttons) |
| Steps | **90% · 100% · 112% · 125%** (`TEXT_SCALE_STEPS`) |
| Base | `html` font-size `calc(18px * var(--text-scale))` → **18px @100%**, **22.5px @125%** |
| Persist | `localStorage` key `medguard_text_scale_v1` |
| Live feedback | Label updates (`aria-live="polite"` after fix) |

### Touch targets
| Control | Size (measured) | ≥44×44? |
|---------|-----------------|---------|
| Text size A± | 65×48 | Yes |
| Mode tabs | ~100–227 × 50 | Yes |
| Taken / Skip | 70×48 / 59×48 | Yes |
| Save / Cancel / Check / Load demo | height 48 | Yes |
| Analyze (when visible) | CSS min-height 52 | Yes (layout) |

**Result:** Visible primary controls meet **≥44px** height; no under-sized primary targets found in the audit sample.

### Colour + icon (not colour alone)
| Surface | Colour coding | Icon / text |
|---------|---------------|-------------|
| Check interactions severity banner | safe/caution/warning/danger backgrounds | ✅ ⚠️ 🔶 🚨 + bold label |
| My medications conflict cards | same severity backgrounds | **icons added this pass** + severity word |
| Allergy / data-limited | coloured chips | text labels (“Allergy”, “Data limited”) |
| Pair heatmap | cell colours | emoji / “?” in cells |

**Gap remaining (known, sev 2):** heatmap and some chips still lean on hue; icons help but are emoji (not guaranteed in all AT fonts).

---

## Slide-ready summary

> **Heuristic eval:** n issues logged with severity 1–3; quick fixes = conflict icons, focus rings, tab ARIA/keyboard, text-size labels, Enter-to-check. Remaining known issues: `alert()` validation, Enter-only drug add, 8-tab overload, weak wait feedback.  
> **Walkthrough:** Add 3 meds ~13 actions / ~18s; check conflict ~6 / ~2s; mark taken 2 / &lt;1s.  
> **A11y:** Text scale 90–125% (base 18px); touch targets ≥48px height; severity uses colour **and** icon.

**Do not claim “validated” or “WCAG AA certified”** — this is a defense-week expert review, not a formal audit.
