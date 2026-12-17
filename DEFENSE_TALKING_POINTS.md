# Defense talking points (keep this open while rehearsing)

**Course:** SE 4004 Capstone II · **Student ID:** 220717702  
**Metric source (say once):** headline F1 / recall / latency from pair-disjoint `defense_eval.json` (live span checkpoints).

## One-minute system pitch

MedGuard is an academic multi-task Bio_ClinicalBERT system for drug–drug interaction detection. It predicts interaction type and severity, enriched with DrugBank knowledge-graph embeddings and Lipinski chemistry features, and serves a browser demo with a medication list, interaction check, Today checklist, and an About model card.

## Quality-gate sentence

We measured compression and consolidation honestly. Dynamic INT8 and one-BERT-forward serving improved size or speed but failed severity/interaction quality under the demo’s span pooling, so the live system stays two FP32 span-trained checkpoints.

## Questions you will get

### “You targeted 80–85% F1 and got about 0.51.”

The target was **not met**. Pair-disjoint evaluation is stricter; the system is multi-task and end-to-end; SemEval papers use a different protocol. We do **not** claim state of the art. What we do claim: aligning train and serve pooling lifted held-out interaction macro-F1 from **0.20 → 0.51** and danger recall from **0.15 → 0.50**.

### “The UI sends a template sentence, not real text.”

Yes. **Update 17 Dec (corrects an earlier version of this answer):** the model was trained on real corpus sentences, so it is a sentence classifier. On the invented template sentence its output is driven mostly by the **wording**, not by the drug pair (template: 0 of 1,770 pairs safe, 1,602 danger; neutral sentence: 80/100 safe, even Warfarin + Aspirin). Do not say the model "relies on drug identity + KG + Lipinski". Mitigation: when DrugBank has no edge, the demo shows "No documented interaction (not proof of safety)" with the raw score visible; real sentences are never overridden. The modality sensitivity test (zero KG / Lipinski at inference) barely moves the scores; it is a sensitivity test, not a train-time ablation. Full slide: `defense/SLIDES_LIMITATION_AND_PROPOSAL_VS_DELIVERED.md`.

### “Is the KG or Lipinski actually helping?”

Show the sensitivity table from `defense_eval.json`. Admit a **train-time ablation** (retrain Stage 2 without those inputs) is future work.

### “Why two BERT forwards, and why isn’t it ONNX?”

Stage 2 and Stage 3 historically drifted; live serving still uses two span checkpoints because one-forward failed the demo quality gate. ONNX was never required to meet the **500 ms** latency target (~**0.24 s/pair** on CPU).

### “Severity is only 23% labelled and measured on 260 pairs.”

Correct. Show bootstrap CIs and call it a **data limit**, not a hidden modelling success.

### “Why isn’t it React or deployed?”

We chose a reliable single-file FastAPI demo for defense. The React folder is archived under `archive/patient-app/` as an earlier prototype. Cloud deployment is future work.

### “Is it safe?”

Disclaimers on every page; local-only storage; academic-only use. Update 17 Dec: when DrugBank has no edge the banner reads **“No documented interaction. This is not proof of safety.”** (not “safe”).

### Blueprint vs reality

Missing KG/Lipinski → **zero vectors + coverage flags / Data limited chip** (not mean imputation or hard refusal). Severity supervision from **DDInter**, not DrugBank keyword severity — deliberate.

## Proposal vs delivered (control the gap)

| Promised | Delivered | Honest gap |
|----------|-----------|------------|
| Multi-task DDI ML | Yes | — |
| KG + chemistry | Yes | Sensitivity, not full ablation yet |
| Compression/optimization | Measured; INT8/one-forward rejected | Live stays FP32 dual-forward |
| 80–85% F1 | Not met (~0.51 pair-disjoint interaction) | Say so first |
| Patient profile / Today | In demo.html | Rule-based allergy warning only |
| User testing with SUS | **Not done** (heuristic review instead) | Pack ready; no completed SUS sample |
| React / cloud | Not shipping | Archived prototype + future work |
