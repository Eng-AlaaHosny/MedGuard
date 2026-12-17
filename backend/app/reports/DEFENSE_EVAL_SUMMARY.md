# Defense evaluation extras — summary

**Generated from:** `defense_eval.json`  
**Rule:** evaluation only — live checkpoints not retrained  
**Device:** CPU  

## Pair-disjoint span model (live)

| Head | n | Macro-F1 | 95% bootstrap CI | Extra |
|------|---|----------|------------------|-------|
| Interaction | 1,687 | **0.5098** | 0.4826 – 0.5380 | — |
| Severity | 260 | **0.4421** | 0.3868 – 0.5002 | Danger recall **0.50** (support 46) |

Severity CI is wide because n = 260 — say this openly.

### Interaction per-class F1

| Class | F1 | Support |
|-------|----|---------|
| false | 0.8804 | 1321 |
| mechanism | 0.5439 | 97 |
| effect | 0.6325 | 172 |
| advise | 0.4921 | 85 |
| int | 0.0000 | 12 |

### Severity per-class F1

| Class | F1 | Support |
|-------|----|---------|
| safe | 0.7863 | 149 |
| caution | 0.0714 | 7 |
| warning | 0.5273 | 58 |
| danger | 0.3833 | 46 |

Confusion matrices are in `defense_eval.json` under `interaction_span.confusion_matrix` and `severity_span.confusion_matrix`.

## Rule baseline (DrugBank edge → interaction)

Same 1,687 pair-disjoint pairs. Binary: gold positive = DDI label ≠ `false`; rule positive = KG edge exists.

| Metric | Value |
|--------|-------|
| Accuracy | 0.639 |
| Macro-F1 (binary) | 0.4936 |
| F1 (interaction class) | **0.2222** |

Neural 5-class macro-F1 (0.5098) is not the same metric as this binary rule F1 — still: the rule’s interaction-class F1 is weak, which supports keeping the learned model.

## Modality sensitivity (inference zero-out; not a full ablation)

Model was trained **with** KG + Lipinski. At inference we zero modalities:

| Variant | Interaction macro-F1 | Severity macro-F1 |
|---------|----------------------|-------------------|
| Full | 0.5098 | 0.4421 |
| Zero KG | 0.5093 | 0.4310 |
| Zero Lipinski | 0.5069 | 0.4520 |
| Zero both | 0.5011 | 0.4327 |

**Talking point:** on the demo’s template-sentence path, macro-F1 barely moves. That shows the KG and Lipinski inputs add little on this evaluation; the text of the sentence carries most of the signal. (Update 17 Dec: an earlier version of this line said "drug identity + text span"; the template-sentence scan showed that on names-only input the sentence wording, not the drug identity, dominates. See `defense/SLIDES_LIMITATION_AND_PROPOSAL_VS_DELIVERED.md`.) Do **not** over-claim that KG/Lipinski are useless — say a train-time ablation is future work, and KG still supplies evidence text in the UI.

## Latency vs 500 ms target

| Metric | Value |
|--------|-------|
| Dual FP32 forwards | **0.2475 s/pair** |
| Target | 0.500 s |
| Meets target without ONNX? | **Yes** |

## How to reproduce

```powershell
cd C:\Users\a\MedGuard-last\backend
$env:PYTHONUNBUFFERED='1'
& "C:\Users\a\medguard (8)\medguard\backend\venv\Scripts\python.exe" -u -m app.models.defense_eval
```
