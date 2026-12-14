# Defense week scope freeze — 14–20 December 2026

**Course:** SE 4004 — Software Engineering Capstone Design II  
**Student:** Alaa Hosny (220717702)  
**Frozen:** Monday 14 Dec 2026  
**Code freeze:** Friday night 18 Dec 2026 — **no retraining of live checkpoints**

## In scope this week

1. Evidence pack (evaluation only, no training): per-class F1, confusion matrices, DrugBank rule baseline, modality sensitivity, bootstrap CIs, latency table.
2. UI alignment with proposal/reports (single `demo.html`).
3. Usability: SUS pack ready; **sessions not completed** — heuristic evaluation substituted (`defense/HEURISTIC_EVAL.md`). Demo video optional.
4. README / report updates, slides, rehearsal.

## Explicitly out of scope (future work only)

- React rewrite / shipping `patient-app` as live UI  
- Cloud deployment  
- Distillation / INT16  
- Turkish UI  
- Expanding DDInter coverage  
- Any retrain that overwrites or replaces `stage2_interaction_span.pt` / `stage3_severity_span.pt`

## Live system (do not change weights)

- Interaction: `stage2_interaction_span.pt`  
- NER + severity: `stage3_severity_span.pt`  
- Serving: two FP32 BERT forwards  
- Demo: FastAPI `backend/app/static/demo.html` at `http://127.0.0.1:8000/`

## Backup

- Git tag: `defense-week-freeze-2026-12-14`  
- Local artefact copy: `_defense_backup_2026-12-14/`  
- USB: run `scripts/copy_defense_backup_to_usb.ps1 -Destination E:\` when a drive is plugged in
