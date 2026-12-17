# MedGuard — Latest Progress Report

**Course:** SE 4004 — Software Engineering Capstone Design II  
**From:** Alaa Hosny · Student ID 220717702  
**Project:** MedGuard — multi-task Bio_ClinicalBERT for drug–drug interaction detection  
**Document type:** Progress note (not a final thesis)  
**Date:** 2 November 2026

---

## 1. Brief system recall and architecture

This section is only a short reminder of the system the later experiments act on.

MedGuard takes two drug names and predicts three outputs:

1. **NER** — drug mention spans (`O`, `B-DRUG`, `I-DRUG`)  
2. **Interaction type** — `false`, `mechanism`, `effect`, `advise`, `int`  
3. **Severity** — `safe`, `caution`, `warning`, `danger`  

**How one prediction is built**

```text
Input sentence with two drug names
        │
        ▼
Bio_ClinicalBERT token representations (768-d)
        │
        ├─ drug text vector: CLS  OR  span-mean of drug tokens
        ├─ DrugBank KG embedding (128-d, node2vec)
        └─ Lipinski features (5-d: MW, HBA, HBD, logP, Ro5)
        │
        ▼
concat per drug (768+128+5 = 901-d) → drug_fusion → 768-d
        │
        ▼
concat(drug_a, drug_b, sentence CLS) = 2304-d → pair_projection → 768-d
        │
        ├── NER head
        ├── Interaction head
        └── Severity head
```

**Training vs serving (important for this report)**

| Part | What happens |
|------|----------------|
| Offline training | 3 stages: Stage 1 NER → Stage 2 interaction → Stage 3 severity |
| Shared trunk | `drug_fusion` + `pair_projection` (and encoder in earlier stages) |
| Old serving | two FP32 checkpoints, because Stage 2 and Stage 3 drifted |
| Demo pooling | span-mean of drug names |
| Old training pooling for Stages 2–3 | CLS |

That is why the later sections discuss: CLS vs span, frozen trunk, one BERT forward, INT8, and span-consistent retraining. They are not separate from the architecture; they are interventions on this same pipeline.

Last-semester published scores (CLS report path): NER **0.9517**, interaction **0.4190**, severity **0.3602**. Severity labels cover **795 / 3411** pairs (**23.31%**) via DDInter.

---

## 2. What was done in the latest progress (in order)

### 2.1 Serving baseline (CLS vs span)

The report path used **CLS pooling**. The demo/API used **span-mean pooling**.

| Pooling | Interaction macro-F1 |
|---------|----------------------|
| CLS (report path) | 0.4190 |
| Span-mean (demo path) | 0.2103 |

Old two-checkpoint CPU cost: **845.4 MB** disk, **0.243 s/pair**, ~**1388 MB** RAM.

**Finding:** training and serving were not aligned. Compressing only the report path would optimize the wrong target.

### 2.2 Frozen-trunk Stage 3 (training experiment)

Stage 3 originally continued updating shared pair layers after Stage 2, producing two drifted checkpoints and forcing two BERT copies at serving.

Method: freeze encoder, NER, interaction head, and shared trunk; train severity only.  
Pre-set acceptance band: severity macro-F1 in **0.2915–0.4271** (95% bootstrap CI of original severity CLS score 0.3602).

| Result | Value |
|--------|-------|
| Severity macro-F1 | **0.3214** (inside band) |
| Checkpoint | `stage3_severity_frozen_trunk.pt` |

**Finding:** one shared trunk is acceptable for severity under that rule. This is a training result, not yet a full one-forward deployment.

### 2.3 Single-encoder inference (serving experiment)

| | Two forwards | One forward |
|--|--------------|-------------|
| Latency | 0.243 s | 0.121 s |
| RAM | ~1388 MB | ~1153 MB |

**Finding:** faster, but interaction quality under span pooling did not meet the deployment threshold (known interacting pairs often predicted `false`). Not deployed.

### 2.4 Dynamic INT8 post-training quantization

| | FP32 | INT8 |
|--|------|------|
| Disk | 422.7 MB | 171.0 MB (~2.5×) |
| Latency | 0.132 s | 0.066 s (~2×) |
| Severity span macro-F1 | 0.3173 | 0.1647 |
| Caution / warning / danger F1 | — | 0 |

**Finding:** size and speed targets were met; severity quality collapsed toward “safe”. INT8 was retained as an experiment file and **not** deployed. Live serving stays FP32.

### 2.5 Span-consistent retraining (deployed improvement)

Stages 2 and 3 were retrained with span-mean pooling to match the demo. Previous checkpoints were not overwritten.

Held-out evaluation (pairs absent from training):

| Metric | Before | After |
|--------|--------|-------|
| Interaction accuracy | 0.24 | **0.81** |
| Interaction macro-F1 | 0.2024 | **0.5098** |
| Severity macro-F1 | 0.3285 | **0.4421** |
| Danger recall | 0.15 | **0.50** |

Live checkpoints now:
- `stage2_interaction_span.pt`
- `stage3_severity_span.pt`

---

## 3. Justification of findings

The five steps should be read as separate questions, not one single failure or one single success.

1. **Span mismatch was the main demo quality issue.** Training used CLS; the API used span-mean. Aligning them produced the largest practical gain (interaction accuracy 0.24 → 0.81; danger recall 0.15 → 0.50 on held-out pairs).  
2. **Frozen trunk** answered a different question: can severity still train if shared layers stay frozen? It passed the pre-set severity band (0.3214 inside 0.2915–0.4271).  
3. **One-forward serving** is separate from frozen trunk. Speed improved (~2×), but interaction quality under span pooling blocked deployment.  
4. **INT8 PTQ** met size/latency targets (~2.5× smaller, ~2× faster) but destroyed caution/warning/danger (F1 = 0). Severity is class-imbalanced and sensitive to precision loss under post-training quantization.  
5. **Deployment rule:** keep an optimization only if quality gates hold. Two cost-saving methods failed gates and were not deployed; span retraining passed and is live.

**Clarification of metrics:** interaction accuracy improved from **24% to 81%**; danger recall from **15% to 50%**. Severity overall accuracy stayed near 60%, while severity macro-F1 rose from 0.3285 to 0.4421.

---

## 4. Comparison with literature (scope note)

Recent BioBERT-style DDI extraction systems on the DDIExtraction 2013 / SemEval benchmark often report interaction macro-F1 around **~0.80–0.84** for biomedical relation classification. Examples include BioBERT text baselines (~0.82), BioBERT with knowledge-graph augmentation (~0.83–0.84), and stronger variants such as R-BioBERT with BLSTM (~0.83 macro-F1 on SemEval 2013).

Those papers are useful references for the interaction-extraction component. However, they are not an identical experimental setting to MedGuard.

**Why direct SOTA matching is limited**
- Many SOTA papers optimize a single DDI relation-extraction task on the SemEval split.  
- MedGuard is multi-task: NER + interaction + severity in one staged system.  
- MedGuard adds DrugBank KG embeddings and Lipinski chemistry features at fusion time.  
- Severity supervision is incomplete (DDInter coverage 23.31%), which caps severity quality.  
- This progress phase also evaluates serving behavior (CLS vs span, held-out pairs, latency/size).

Therefore, MedGuard should not be marketed as beating SemEval leaderboard SOTA. The justified claim is that, inside this multi-task serving system, span-consistent training improved the live demo path, while compression experiments produced measurable efficiency gains with an explicit severity quality failure.

---

## 5. Current live system

| Head | Checkpoint | Notes |
|------|------------|-------|
| Interaction | `stage2_interaction_span.pt` | Span-trained FP32 |
| NER + severity | `stage3_severity_span.pt` | Span-trained FP32 |

Still two encoder forwards. INT8 and frozen-trunk files remain experiments only.

---

## 6. Next plan (agreed direction)

1. **Near term:** improve the user-experience / application side of the project.  
2. **Compression as a later side goal**, not the immediate blocker. Candidate methods discussed:
   - knowledge distillation (teacher–student), especially for computationally heavy parts  
   - milder quantization such as **INT16** if quantization is revisited  
3. Continue documenting results with pre-set quality gates before any deployment change.

---

## 7. Short summary

This progress cycle measured compression and optimization honestly, fixed the CLS/span train–serve mismatch with span-consistent retraining, and kept the live demo on full-precision span checkpoints. INT8 and one-forward serving improved cost metrics but failed quality gates, so they were not deployed. Next work focuses on user experience, with compression revisited later (distillation / INT16) as a final-stage side goal.

---

*Supporting local measurements: `backend/app/reports/serving_baseline.json`, `int8_baseline.json`, `span_disjoint_eval.json`. Earlier short summary file: `MedGuard_Compression_Results_T.pdf`.*
