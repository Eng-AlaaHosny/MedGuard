# Two defense slides (draft, 18 Dec 2026)

**Course:** SE 4004 · **Student ID:** 220717702
All numbers come from `backend/app/reports/defense_eval.json` / `DEFENSE_EVAL_SUMMARY.md` (pair-disjoint validation pairs, live span checkpoints) unless stated otherwise.
Note on wording: this is a **pair-disjoint validation split** of the DDI Corpus (15% of sentences, pairs not seen in training). It is not the official DDI test split. Do not call it "the test set".

---

# SLIDE A — Main limitation: the model reads sentences, the demo only has names

## On the slide (≤ 6 lines)

- MedGuard's labels come from **sentences** (DDI Corpus). The model is a **sentence classifier**; it was never trained to predict from two drug names alone.
- The demo only has names, so it sends a fixed template sentence. On that sentence the **wording dominates** the output.
- Measured (60 catalog drugs, 1,770 pairs, template sentence): severity = safe for **0** pairs, danger for **1,602**. A neutral sentence made 80/100 pairs safe, including Warfarin + Aspirin.
- Mitigation shipped: when DrugBank has **no edge** for the pair, the demo shows **"No documented interaction — not proof of safety"** and keeps the raw model score visible. Real sentences are never overridden.
- On **real sentences** the model works as evaluated: interaction macro-F1 **0.51** (95% CI 0.48–0.54, n = 1,687), severity macro-F1 **0.44** (n = 260), danger recall **0.50**.

## Spoken (about 60 seconds)

"The main limitation is a mismatch between how the model was trained and how the demo uses it. The labels in the DDI Corpus describe what a sentence says about two drugs, so the model is a sentence classifier. My demo only has two drug names, so it invents a sentence, and the model mostly reacts to that invented wording. I measured it: on 1,770 pairs the template made the severity head say danger for 1,602 and safe for none. A neutral sentence flipped that, and even made Warfarin and Aspirin safe. So the demo is not a faithful picture of the evaluation. The evaluation uses real corpus sentences, where the model reaches 0.51 interaction macro-F1 on pairs it never saw.

For the demo I added the hybrid fallback that my proposal named in section 8: if DrugBank has no interaction for the pair, the screen says 'no documented interaction' and 'not proof of safety', and the raw model score is still shown underneath. That is a knowledge-base verdict, not a neural one, and I say so. The Demo tab also has four real sentences from validation pairs, chosen by a fixed rule, including one the model gets wrong."

## What I tried to fix it (say if asked)

- **Changing the template sentence:** not a fix (a neutral sentence hides real interactions; measured above).
- **Retrieve-then-read** (feed the DrugBank edge description to the model as the sentence): tested on 114 pairs with DDInter severity labels. Severity agreement went from 21% (template) to 33% (DrugBank sentence). Modest gain, does not fix severity, so it is not deployed.
- **Names-only retraining:** the principled fix, but it needs new pair-level training and has a leakage risk (the node2vec embeddings are built from the same DrugBank edges). Not done within the deadline; listed as future work. No live checkpoint was retrained or overwritten.
- **KG / Lipinski help?** Zeroing them at inference barely changes scores (interaction 0.5098 to 0.5011, severity 0.4421 to 0.4327). This is an inference-time sensitivity test, not a train-time ablation, so I do not claim they are useless or useful.

## Other limitations to name (one line each)

- Severity labels exist for only about 23% of pairs (260 validation pairs); the severity CI is wide (0.39–0.50). Caution class F1 = 0.07 (support 7).
- "int" interaction class F1 = 0.00 (support 12).
- Interaction and severity are on separate checkpoints with no consistency layer; heads can disagree (e.g. Warfarin + Ibuprofen).
- Softmax confidences are flat (often 0.35–0.50) and not calibrated.
- Same pair can differ between UI template and raw API default sentence (e.g. Warfarin + Aspirin: danger vs safe). Do not demo through the raw API.
- Known miss: St John's Wort + Warfarin shown as safe (model says safe; no local edge).

---

# SLIDE B — Proposal vs delivered

State it first, before anyone asks.

| Proposal said | Delivered | Honest status |
|---------------|-----------|---------------|
| Multi-task DDI model (NER + interaction + severity) on Bio_ClinicalBERT | Yes, three-stage curriculum, two live FP32 span checkpoints | Delivered |
| Fusion with DrugBank KG embeddings and Lipinski features | Yes (901-d per drug) | Delivered. Contribution not proven: only inference-time sensitivity, no train-time ablation |
| 80–85% F1 | Interaction macro-F1 0.51, severity 0.44 | **Not met.** Stricter pair-disjoint evaluation; no SOTA claim |
| Fallback to hybrid ML + rule-based DrugBank lookup if performance falls short (§8) | Yes, since 17 Dec: "No documented interaction" on the template path | Delivered as a fallback, and used. The "safe-looking" verdict is the knowledge base's |
| Latency under 500 ms per pair | About 0.25 s per pair, CPU, FP32 | Met, without ONNX |
| ONNX / optimisation | INT8 and one-forward were measured and rejected on quality gates | Measured, **not deployed** |
| Attention mechanisms / explainability | Reference evidence (DrugBank text), "How this answer was built", trace | **Partly delivered.** No attention visualisation |
| Explanation generation | DrugBank description retrieval plus rule-based reason text | **Partly delivered.** Not generative |
| TWOSIDES side-effect data | Not used | **Not delivered** |
| "Data Unavailable" handling when a drug is missing (blueprint §3.3) | Zero vectors + modality flags; since 18 Dec, "Data unavailable" banner capped at caution on the template path | Partly delivered. Learned heads still predict when a drug is missing on real text |
| React front end, cloud deployment | Single-file FastAPI + HTML demo; React prototype archived | **Not shipping** |
| Automated tests (pytest) | Manual and scripted checks only | **Not delivered** |
| Usability study with SUS (10–15 participants) | Heuristic review; SUS pack ready; completed sample n = 0 | **Not done** |
| Patient profile / Today checklist | In demo (local only, rule-based allergy warning) | Delivered |

## Spoken (about 40 seconds)

"Here is what my proposal promised and what I delivered. The core model and the knowledge-graph and chemistry fusion are delivered. The 80 to 85 percent F1 target was not met; I get 0.51 under a stricter evaluation, and I do not claim state of the art. Latency is met without ONNX. Compression was measured and rejected on quality. Several items were not delivered: React and cloud deployment, automated tests, the SUS study with real participants, TWOSIDES, attention, and generative explanations. The hybrid fallback in section 8 of my proposal is the one I ended up needing, and it is now live."

## Before printing

- Check the exact wording of each "Proposal said" cell against the proposal PDF (attention, explanation generation, TWOSIDES, SUS 10–15, Data Unavailable §3.3). I wrote them from my notes of the PDF.
- Do not write "supervisor approved" anywhere unless he did.
