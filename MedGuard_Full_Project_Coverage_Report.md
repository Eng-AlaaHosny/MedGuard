# MedGuard — Full Project Coverage Report

**Document type:** Complete technical and product description (current system as of December 2026)  
**Course:** SE 4004 — Software Engineering Capstone Design II  
**Institution:** Muğla Sıtkı Koçman University — Faculty of Engineering, Software Engineering  
**Author:** Alaa Hosny Saber Hassouba  
**Student ID:** 220717702  
**Email:** alaahassouba@posta.mu.edu.tr  
**Instructor:** Doç. Dr. Selim Yılmaz  
**Repository:** https://github.com/Eng-AlaaHosny/MedGuard  
**Local working copy:** `C:\Users\a\MedGuard-last`  
**Date of this document:** 14 December 2026  

---

## Update 17 December 2026 (read before the rest of this document)

This document was written on 14 December. Three statements below are **superseded** by changes made on 17–18 December:

1. **The knowledge graph now overrides the model in one specific case.** The demo sends a fixed template sentence (“The combination of X and Y may result in a drug interaction.”). The model was trained on real corpus sentences, so on that template its severity output mostly reflects the wording, not the drug pair. When the **template sentence** is used, both drugs are in the DrugBank graph, and DrugBank has **no interaction edge**, the banner now reads **“No documented interaction”** (with “This is not proof of safety”) instead of the raw model severity. If a drug is missing from the graph, severity is capped at caution and labelled **“Data unavailable”**. This is the hybrid fallback described in §8 of the submitted proposal. Real sentences supplied by the caller are **never** overridden; the raw model output is kept in the trace (`rule_flags.model_severity_label`). Where this document says the KG “does not replace the neural severity head” (§7.2, §7.4, step 12 of the inference pipeline), read: *except on the template sentence when DrugBank has no edge*.
2. **The UI has four tabs, not three:** Demo, My meds, How it works, Evidence (this document describes an earlier three-tab layout).
3. **The Demo tab now also offers nine “No documented interaction” example pairs and four real-sentence examples** taken from validation pairs not seen in training (labelled with the dataset label and a match/miss mark; the advise-type example is a known miss).

The trained weights, checkpoints and reported metrics are unchanged.

---

## Safety disclaimer (read first)

MedGuard is an **academic demonstration and research system**. It must **not** be used for clinical decision-making, prescribing, deprescribing, dosing, or emergency triage. All model outputs, DrugBank text, and on-screen guidance require verification by a licensed healthcare professional. The patient medication list and “Today” checklist are local convenience features only; they are not notifications, not medical records, and not a substitute for a pharmacist or physician.

---

## Table of contents

1. Purpose of this document  
2. What MedGuard is (one-page mental model)  
3. Project history and current status  
4. Goals, non-goals, and academic constraints  
5. High-level system architecture  
6. Machine-learning model in detail  
7. Multi-modal fusion (text + knowledge graph + chemistry)  
8. Training curriculum (three stages)  
9. Entity linking and severity labelling  
10. Data sources and artefacts  
11. Training versus inference (pooling mismatch and fix)  
12. Serving and runtime loading  
13. REST API (every endpoint)  
14. Inference pipeline step by step  
15. Browser user interface (full walkthrough)  
16. Patient medication features (list, conflicts, Today)  
17. Quick pair check and multi-drug analysis  
18. Explainability panels and uncertainty display  
19. Optional Claude assistant layer  
20. Legacy React `patient-app` prototype  
21. Measured experiments (compression and optimization)  
22. Span-consistent retraining (deployed improvement)  
23. Quantitative results tables  
24. Checkpoint inventory  
25. How to run the project  
26. Project folder structure  
27. Known limitations  
28. What a reviewer would see if they opened the demo  
29. Next planned work  
30. Glossary  
31. References  

---

## 1. Purpose of this document

This report is written so that a reader who has **never opened the repository** can still understand:

- what the product does for a user sitting in front of the browser;  
- how the machine-learning system is built inside;  
- how data flows from raw corpora to a prediction;  
- what appears on every tab of the interface;  
- what experiments were tried, which succeeded, which failed quality gates, and what is live today;  
- how to start the server and reproduce the demo;  
- what is intentionally out of scope.

It deliberately over-explains. Where numbers exist from measured JSON reports, they are quoted. Where behaviour is UI-only (localStorage, tabs, buttons), it is described as a user would experience it.

---

## 2. What MedGuard is (one-page mental model)

MedGuard is a **drug–drug interaction (DDI) detection system** built around a multi-task clinical language model.

**User-facing idea.** A person enters two or more medication names. The system returns:

1. whether an interaction type is predicted (linguistic DDI category);  
2. how severe the risk looks (safe → danger);  
3. supporting DrugBank knowledge-graph text when a known edge exists;  
4. Lipinski physicochemical descriptors for each drug when available;  
5. plain-language “what to do” guidance;  
6. optional NER spans showing which words were treated as drug mentions.

**Technical idea.** One Bio_ClinicalBERT encoder produces token representations. For each named drug, the system builds a fused vector from (a) text, (b) a DrugBank graph embedding, and (c) Lipinski chemistry features. A pair vector feeds two classification heads (interaction and severity). A third head does token-level NER.

**Live runtime today (December 2026).** The FastAPI server loads **two** full-precision (FP32) span-trained checkpoints:

- `stage2_interaction_span.pt` — interaction type  
- `stage3_severity_span.pt` — NER + severity  

and runs **two** forward passes (one per checkpoint). Dynamic INT8 and single-encoder serving exist as **experiment artefacts only**; they are not what the demo loads.

**Primary UI.** Opening `http://127.0.0.1:8000/` serves `backend/app/static/demo.html` with tabs (see the 17 December update at the top; the layout below is the 14 December one, the current UI has four tabs: Demo, My meds, How it works, Evidence):

- **My medications** — local medication list with conflict checks at add time (18 Dec: saved first, with undo — see §16.2)  
- **Quick pair check** — academic pair / multi-pair analyzer + optional LLM chat  
- **Today** — local dose checklist for the calendar day  

---

## 3. Project history and current status

### 3.1 Academic framing

- Earlier course framing: SE 4003 Multidisciplinary Engineering Projects.  
- Current progress framing: SE 4004 Software Engineering Capstone Design II.  
- Author: Alaa Hosny (220717702).  
- Submitted GitHub repository: `Eng-AlaaHosny/MedGuard`.  
- Working folder used for continued development: `MedGuard-last` (clone of the submitted repo plus large local datasets and checkpoints that are not in git).

### 3.2 Last-semester baseline (published report path)

On a 15% validation split (sentence-level, `random_state=42`), with **CLS pooling** during training evaluation:

| Task | Macro-F1 |
|------|----------|
| NER (B-DRUG + I-DRUG only) | **0.9517** |
| Interaction type (5-class) | **0.4190** |
| Severity (4-class) | **0.3602** |

Severity supervision coverage via DDInter: **795 / 3,411** sentence pairs (**23.31%**). Reference entity-linking run id: `854063fe93f2b781`.

### 3.3 Capstone semester work (summary)

Teacher feedback emphasized: architecture felt complex; work should include **model compression / optimization** while keeping academic quality; later meeting emphasized **clarity and UX**, with compression as a continuing side goal.

Work actually completed and measured:

1. Serving-path baseline (CLS vs span).  
2. Frozen-trunk Stage 3 ablation.  
3. One-BERT-forward serving experiment.  
4. Dynamic INT8 post-training quantization.  
5. Span-consistent Stage 2 + Stage 3 retraining (deployed).  
6. Teacher-facing compression notes and a November progress report.  
7. Demo UX expansion: patient list, Today checklist, explainability (“How this answer was built”), honesty about model vs KG vs Lipinski.

### 3.4 Current status sentence

**MedGuard today is a running FastAPI academic demo with span-trained FP32 dual checkpoints, DrugBank KG + Lipinski enrichment, a four-tab browser UI (Demo / My meds / How it works / Evidence; three tabs as of 14 Dec), optional Claude tool-calling assistant, and a documented trail of compression experiments that were measured but mostly not deployed.**

---

## 4. Goals, non-goals, and academic constraints

### Goals

- Detect and classify drug–drug interactions from drug names (+ optional clinical text).  
- Predict clinical-style severity bands using DDInter-linked labels where available.  
- Enrich predictions with a DrugBank knowledge graph and Lipinski features.  
- Present results in a browser with enough explanation that a non-ML reader can follow.  
- Keep original academic checkpoints recoverable; never silently overwrite them.  
- Measure compression honestly and only deploy changes that pass quality gates.

### Non-goals (explicit)

- Not a production EHR, not FDA/CE certified software.  
- Not a replacement for DrugBank professional tools or clinical decision support.  
- Not “patient social profiles,” medication adherence coaching, or push notifications.  
- The separate React `patient-app/` folder is a **superseded prototype**, not the live presentation path.  
- DistilBERT / swapping away from Bio_ClinicalBERT was rejected as the main story.  
- Claiming SemEval leaderboard SOTA is out of scope (different task setting).

### Constraints kept across experiments

- Keep Bio_ClinicalBERT as the encoder.  
- Keep three heads: NER, interaction, severity.  
- Keep KG + Lipinski late fusion.  
- Keep staged training.  
- Prefer new checkpoint filenames over overwriting April baselines.

---

## 5. High-level system architecture

MedGuard has three logical layers.

### Layer A — Offline training and artefact build

1. Parse DDI Corpus XML → sentences, entities, interaction pairs.  
2. Parse DrugBank XML → SQLite (`drugbank.db`) with drugs, synonyms, interaction text.  
3. Ingest DDInter CSVs → vocabulary + severity lookup.  
4. Build NetworkX knowledge graph + node2vec embeddings → `knowledge_graph.pkl`.  
5. Load Lipinski CSV → feature table (raw + z-scored).  
6. Train Stage 1 → Stage 2 → Stage 3 (optionally with span pooling).  
7. Write checkpoints under `backend/app/models/checkpoints/`.  
8. Log entity-linker decisions into `linking_snapshots.sqlite`.

### Layer B — Online inference API

`backend/main.py` starts FastAPI, loads tokenizer + one or two `MedGuardModel` instances + KG + Lipinski, exposes:

- `POST /api/analyze`  
- `GET /api/health`  
- `GET /api/drugs`  
- `GET /api/assistant/status`  
- `POST /api/assistant/chat`  
- `GET /` → `demo.html`

### Layer C — Browser demonstration

`demo.html` is a single-page application (no React build step for the live demo). It calls the API, stores patient meds in `localStorage`, and renders banners, cards, charts, and guidance.

```text
Browser (demo.html)
    │  POST /api/analyze
    ▼
FastAPI routes.run_pair_inference
    │  tokenize + find spans
    │  KG embedding lookup
    │  Lipinski feature lookup
    ▼
MedGuardModel #1 (stage3_severity_span) → NER + severity
MedGuardModel #2 (stage2_interaction_span) → interaction
    │
    ▼
JSON response → UI banners / cards / technical details
```

---

## 6. Machine-learning model in detail

**File:** `backend/app/models/medguard_model.py`  
**Class:** `MedGuardModel`  
**Default encoder:** `emilyalsentzer/Bio_ClinicalBERT`  
**Hidden size:** 768  
**Default dropout:** 0.3  
**Max sequence length (train + serve):** 128 tokens  

### 6.1 Label spaces

| Head | Classes | Labels (index order) |
|------|---------|----------------------|
| NER | 3 | `O`, `B-DRUG`, `I-DRUG` |
| Interaction | 5 | `false`, `mechanism`, `effect`, `advise`, `int` |
| Severity | 4 | `safe`, `caution`, `warning`, `danger` |

### 6.2 Forward computation

1. Encoder produces `last_hidden_state` shaped `[batch, tokens, 768]`.  
2. Dropout is applied.  
3. **NER head:** linear `768 → 3` on every token.  
4. **Entity representation:** either the sentence CLS vector, or the **mean of tokens belonging to the drug span**.  
5. **Fusion per drug:** concatenate text (768) + KG (128) + Lipinski (5) = **901 dimensions**, then MLP (`Linear → GELU → Dropout`) back to **768**. Missing KG or Lipinski become zero vectors.  
6. **Pair representation:** concatenate `drug_a`, `drug_b`, and sentence CLS → **2304 dimensions**, then MLP to **768**.  
7. **Interaction head:** `768 → 5`.  
8. **Severity head:** `768 → 4`.  

### 6.3 Stage freezing logic

| Stage name | Trainable | Frozen |
|------------|-----------|--------|
| `ner` | Everything | — |
| `interaction` | fusion, pair projection, interaction head, severity head | encoder, NER head |
| `severity` | fusion, pair projection, severity head | encoder, NER, interaction head |
| `severity_frozen` | severity head only | everything else |

Important historical detail: original Stage 3 kept training `drug_fusion` and `pair_projection` while freezing the interaction head. That caused **representation drift** between the Stage 2 interaction checkpoint and the Stage 3 severity checkpoint, which is why the demo historically needed **two** loaded models.

---

## 7. Multi-modal fusion (text + knowledge graph + chemistry)

### 7.1 Text modality

Bio_ClinicalBERT contextual embeddings. At inference, drug identity in text is reinforced by **span-mean pooling** over the characters/tokens of each drug name inside the sentence.

### 7.2 Knowledge-graph modality

- Graph built from DrugBank interactions, seeded around DDI Corpus drug names.  
- Embeddings: **node2vec**, 128 dimensions, 200 walks × length 30, window 10.  
- Artefact: `knowledge_graph.pkl` (graph + embeddings + name maps).  
- Typical live graph scale (local full build): on the order of **~4,499 nodes** and **~811,621 edges** (exact counts depend on the local pickle).  
- At inference, names are resolved by direct lowercase match, KB normalization, or DrugBank synonym tables; then the 128-d embedding is fetched.  
- Separately, if a **direct edge** exists between the two drugs, its description and keyword-mapped severity are attached to the API response for UI evidence — this does **not** replace the neural severity head. (Update 17 Dec: exception — on the template sentence, when DrugBank has no edge, the displayed severity is “No documented interaction”; see the update note at the top.)

### 7.3 Lipinski modality

Five features from `DB_compounds_lipinski.csv`:

1. Molecular weight (MW)  
2. Hydrogen-bond acceptors (HBA)  
3. Hydrogen-bond donors (HBD)  
4. logP  
5. Rule-of-Five fulfilled flag (Ro5)  

For the **model**, continuous features are z-scored. For the **UI**, raw values are shown (MW, logP, HBA, HBD, Ro5) so the page does not display confusing negative “molecular weights.”

### 7.4 What predicts versus what explains

| Signal | Role |
|--------|------|
| Neural heads | **Prediction** of interaction type and severity |
| KG embedding | Input feature to fusion |
| KG edge description | **Reference / evidence** text in the UI |
| Lipinski vector | Input feature to fusion; raw values shown for transparency |

The UI section “How this answer was built” exists specifically so viewers do not think DrugBank is a second competing classifier.

---

## 8. Training curriculum (three stages)

**File:** `backend/app/models/trainer.py`  
**Command pattern (from `backend/`):**  
`python -m app.models.trainer --stage {1|2|3|all} [options]`

Validation split: **15%** of training sentences, `random_state=42` (sentence-level).

### 8.1 Stage 1 — NER

| Setting | Value |
|---------|-------|
| Epochs | 5 |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Loss | Weighted cross-entropy (downweight `O`) |
| Metric | Macro-F1 on B-DRUG + I-DRUG only |
| Output | `stage1_ner_best.pt` |

Trains the encoder and NER head on DDI Corpus token labels aligned via character offsets.

### 8.2 Stage 2 — Interaction type

| Setting | Value |
|---------|-------|
| Init | Stage 1 weights |
| Epochs | 10 |
| Batch size | 4 |
| Grad accumulation | 4 |
| Learning rate | 1e-4 |
| Freeze | Encoder + NER |
| Train | fusion, pair projection, interaction head (severity head also present) |
| Loss | Weighted CE over 5 DDI classes |
| Default output | `stage2_interaction_best.pt` |
| Span mode output | `stage2_interaction_span.pt` |

Labels come from DDI Corpus pair annotations (`false`, `mechanism`, `effect`, `advise`, `int`).

### 8.3 Stage 3 — Severity

| Setting | Value |
|---------|-------|
| Init | Stage 2 weights (or explicit `--init-ckpt`) |
| Epochs | 10 |
| Batch size | 4 |
| Grad accumulation | 4 |
| Learning rate | 1e-4 |
| Freeze | Encoder, NER, interaction head (unless frozen-trunk mode freezes more) |
| Loss | Balanced Softmax (logit adjustment for rare classes) |
| Default output | `stage3_severity_best.pt` |
| Span mode | `stage3_severity_span.pt` |
| Frozen trunk | `stage3_severity_frozen_trunk.pt` |

Severity labels are **not** taken directly from the DDI Corpus. They are assigned by linking drug mentions to DDInter and mapping DDInter levels:

| DDInter level | Model severity |
|---------------|----------------|
| (negative / false interaction) | `safe` |
| minor | `caution` |
| moderate | `warning` |
| major / contraindicated | `danger` |

Pairs that cannot be linked to a DDInter severity are **dropped** from Stage 3 positives (absence of evidence is not treated as “safe”). Negatives are subsampled with `neg_to_pos_ratio=1.0`.

### 8.4 Protected checkpoint names

The trainer refuses to overwrite these basenames:

- `stage1_ner_best.pt`  
- `stage2_interaction_best.pt`  
- `stage2_interaction_best_baseline_04190.pt`  
- `stage3_severity_best.pt`  
- `stage3_severity_frozen_trunk.pt`  
- `stage3_severity_frozen_trunk_int8.pt`  

New experiments must use new filenames (for example the `*_span.pt` files).

---

## 9. Entity linking and severity labelling

**File:** `backend/app/data/entity_linker.py`  
**Linker:** `DictionaryFirstLinker` — deterministic six-step chain (first match wins):

1. **class_routing** — drug-class phrases (e.g. “ACE inhibitor”) excluded from severity training.  
2. **ddinter_surface** — normalized name already in DDInter vocabulary.  
3. **DrugBank synonym path** — synonym → DrugBank id → best DDInter name.  
4. **KG maps** — knowledge-graph name maps → DDInter.  
5. **drugbank_only** — in DrugBank but not DDInter → excluded from Stage 3.  
6. **passthrough** — normalized raw string (often fails lookup).  

Normalisation helper: `normalize_kb_text()` in `kb_normalization.py` (lowercase, strip parentheses, punctuation cleanup, remove salt forms).

Every resolution can be audited in `linking_snapshots.sqlite` with a `run_id`. The published coverage statistics refer to run `854063fe93f2b781`.

---

## 10. Data sources and artefacts

| Source | Role |
|--------|------|
| DDI Corpus (SemEval-2013 Task 9 style XML) | NER + interaction supervision |
| DrugBank 5.0 XML → `drugbank.db` | Synonyms, interaction descriptions, KG seed |
| DDInter CSV files (`ddinter_code_*.csv`) | Severity supervision + vocabulary |
| Lipinski CSV (`DB_compounds_lipinski.csv`) | Chemistry features (shipped in repo) |
| `knowledge_graph.pkl` | Graph + node2vec embeddings |
| `linking_snapshots.sqlite` | Linker audit trail |

Large raw XML / DB / pickle / `.pt` files are **gitignored**. Checkpoints are downloaded from Google Drive (see `CHECKPOINTS.md`):  
https://drive.google.com/drive/folders/1qBovw44ooOrlT1yP_onUIVjUtQX2CEAq?usp=sharing

Approximate local scales observed during development (full data copy):

- `drugbank.db` ≈ 566 MB  
- DrugBank XML ≈ 1.8 GB  
- `knowledge_graph.pkl` ≈ 114 MB  
- Each FP32 checkpoint ≈ 423 MB  
- INT8 experiment file ≈ 171 MB  

---

## 11. Training versus inference (pooling mismatch and fix)

### 11.1 The mismatch

| Phase | How drug text was pooled historically |
|-------|----------------------------------------|
| Stages 2–3 training evaluation | **CLS** token (spans often not passed) |
| Live API / demo | **Span-mean** over drug-name tokens |

On the report interaction checkpoint (`…baseline_04190`), this changed interaction macro-F1 from **0.4190 (CLS)** to **0.2103 (span)**. Severity danger recall on the linked severity val set fell from **0.41 (CLS)** to **0.16 (span)**.

Compressing only the CLS report path would have optimized a path the demo did not use.

### 11.2 The fix (deployed)

Stages 2 and 3 were retrained with `--span-pooling`, writing new files:

- `stage2_interaction_span.pt`  
- `stage3_severity_span.pt`  

Best checkpoints under span mode are selected using **pair-disjoint** validation (pairs that do not appear in the training pair set), which is stricter than the leaked sentence split alone.

`main.py` prefers these span files at startup.

---

## 12. Serving and runtime loading

**Entry:** `backend/main.py`

### 12.1 Startup sequence

1. Load Bio_ClinicalBERT tokenizer.  
2. Instantiate `MedGuardModel`, load first available severity/NER checkpoint.  
3. Conditionally load a second model for interaction.  
4. Load `knowledge_graph.pkl` (or build a tiny demo graph if missing).  
5. Load Lipinski CSV.  
6. Bind host `127.0.0.1`, port **8000–8009** (or `PORT` env override).  
7. Serve `demo.html` at `/` and mount `/static`.

### 12.2 Checkpoint selection (current code)

**Main model candidates (first existing wins):**

1. `stage3_severity_span.pt`  
2. `stage3_severity_best.pt`  
3. `best_model_3heads.pt`  

**Interaction model:**

1. `stage2_interaction_span.pt` if present  
2. else `stage2_interaction_best.pt`  

**Special case:** if the main checkpoint basename is `stage3_severity_frozen_trunk.pt`, the server runs **one trunk** and does not load a second BERT. The live demo does **not** use that path.

### 12.3 Device and performance notes

- CUDA is used if available; otherwise CPU.  
- Historical CPU dual-forward latency ~**0.243 s/pair**.  
- Working set for dual FP32 load ~**1.4 GB** order of magnitude (plus OS overhead).  

---

## 13. REST API (every endpoint)

Base URL example: `http://127.0.0.1:8000`

### 13.1 `POST /api/analyze`

**Request JSON**

| Field | Required | Meaning |
|-------|----------|---------|
| `drug_a` | yes | First drug name |
| `drug_b` | yes | Second drug name |
| `text` | no | Clinical/context sentence; if omitted, API builds a synthetic sentence |

**Response highlights**

| Field | Meaning |
|-------|---------|
| `inference_text` | Actual text tokenized |
| `detected_entities` | NER spans |
| `interaction_type` | One of five DDI labels |
| `severity_label` | One of four severity labels |
| `severity_level` | 0–3 |
| `severity_color` | Hex colour for UI |
| `confidence` | Softmax maps for interaction and severity |
| `interaction_reason` | Human-readable reason paragraph |
| `evidence_text` / `evidence_source` | DrugBank edge text if any |
| `plain_guidance` | Action-oriented guidance string |
| `kg_context` | Graph status, resolved names, optional known edge |
| `lipinski_context` | Per-drug raw chemistry or unavailable |
| `modality_coverage` | Booleans: token span found, KG embedding, Lipinski |

### 13.2 `GET /api/health`

Reports whether model, interaction model, tokenizer, KG, Lipinski, and Anthropic assistant are ready.

### 13.3 `GET /api/drugs?limit=50`

Returns total count of names in the graph and a sample list (503 if KG missing).

### 13.4 `GET /api/assistant/status`

Reports whether the Anthropic SDK is installed, whether `ANTHROPIC_API_KEY` is set, and the default model name (`claude-3-5-haiku-20241022` unless overridden).

### 13.5 `POST /api/assistant/chat`

Accepts a chat `messages` array. The server may call tool `medguard_analyze_pair`, which internally calls the same `run_pair_inference()` as `/api/analyze`. Response includes `reply`, `model`, `tool_trace`, `stop_reason`.

### 13.6 Docs

Swagger UI: `/docs`

---

## 14. Inference pipeline step by step

Function: `run_pair_inference` in `backend/app/api/routes.py`.

1. **Choose text.** If the client sent `text`, use it. Else build:  
   `"{drug_a} and {drug_b} may interact. Concurrent use of {drug_a} with {drug_b} should be monitored."`  
   Note: the browser demo usually sends a different template:  
   `"The combination of {drugA} and {drugB} may result in a drug interaction."`  
   That difference matters; predictions can change with the sentence.

2. **Tokenize** with offset mapping, max length 128, padding to max length.

3. **Locate spans** for each drug name inside the text (case-insensitive substring → token indices).

4. **Resolve KG names** and fetch 128-d embeddings (or zeros / None → zeros in fusion).

5. **Resolve Lipinski DrugBank ids** and fetch 5-d features (model uses scaled features).

6. **Forward main model** → NER logits + severity logits (+ interaction if no separate model).

7. **Forward interaction model** if it is a distinct object → interaction logits.

8. **Softmax / argmax** → labels and confidence dictionaries.

9. **Build KG context card** (status strings such as known edge, both in graph but no edge, missing drugs, KG not loaded).

10. **Build Lipinski context** with **raw** display values.

11. **Build reason text.** Prefer DrugBank description when present. If the interaction head says `false` but DrugBank has an edge, append an honest note that the classifier did not assign a subtype.

12. **Build guidance.** Start from model severity; if KG severity rank is **stricter**, elevate the guidance text only (banner severity remains the model class). **Update 17 Dec:** on the template sentence, if both drugs are in the graph and DrugBank has no edge, the banner and guidance are replaced by “No documented interaction … not proof of safety” (`severity_source = kg_no_edge`); if a drug is missing from the graph, severity is capped at caution (`kg_data_unavailable`).

13. **Return** the full `DDIResponse` JSON.

---

## 15. Browser user interface (full walkthrough)

**File:** `backend/app/static/demo.html`  
**Title:** MedGuard — Drug Interaction Detector  
**Typography:** DM Serif Display (headings) + DM Sans (body)  
**Layout width:** ~860px centred content  
**Visual language:** blue academic header; severity colours green / amber / orange / red  

### 15.1 Header (always visible)

- Logo pill: **MedGuard AI** with a pulsing indicator.  
- Main heading: **Drug Interaction Detection**.  
- Subtitle explaining medication list + times + conflict checks using the same Bio_ClinicalBERT backend as the academic pair check.

### 15.2 Three tabs

| Tab label | Internal mode | Default |
|-----------|---------------|---------|
| My medications | `patient` | Yes |
| Quick pair check | `check` | No |
| Today | `today` | No |

Switching tabs shows/hides panels; Today refreshes the checklist; My medications refreshes the list.

### 15.3 Colour semantics

| Severity | Approximate UI colour | Meaning to the user |
|----------|----------------------|---------------------|
| Safe | Green | No high-risk signal from the model path |
| Caution | Amber | Use care; discuss |
| Warning | Orange | Meaningful risk |
| Danger | Red | High risk; seek professional guidance |

---

## 16. Patient medication features (list, conflicts, Today)

These features live **inside the same FastAPI demo page**. Data is stored only in the browser:

- `localStorage['medguard_patient_meds_v1']`  
- `localStorage['medguard_patient_today_v1']`  

Nothing is uploaded to a hospital server. Clearing site data clears the list.

### 16.1 My medications — list

- Shows each saved medication as a card: name, Active/Paused, optional note, time chips.  
- Actions: **Pause/Activate**, **Remove**.  
- Limit: **12 active** medications.  
- Empty state: “No medications yet. Add one below.”  
- Counter text example: `3 active / 4 total · limit 12 active`.

### 16.2 My medications — add with conflict check

> **Update 18 Dec 2026.** The flow below (“Check conflicts, then save” with Save/Cancel) is the 14 December design. The current UI is **save-then-check-with-undo**: the button is **Add**, the medicine is saved immediately, it is checked against every other active medicine straight away (up to **4 parallel** calls, not sequential), and the panel offers **“Undo — remove X”** instead of Save/Cancel. The conflict cards and the severity sort are unchanged. A separate **Check interactions** button under the log re-checks every pair and adds dose-timing notes. (Add-time checking was absent between 14 and 18 December; it was restored on 18 December.) The same correction applies to §§110, 778 and 948 of this document.

Fields:

- Medication name (required)  
- Note (optional)  
- Times (default `08:00, 20:00`; comma-separated HH:MM)

Primary button: **Check conflicts, then save**

Flow:

1. Validate name, at least one time, active cap, no duplicate name.  
2. If this is the first active medicine, skip API and offer immediate save.  
3. Otherwise, call `/api/analyze` **sequentially** against every other active medication.  
4. Show a pending panel sorted by severity: each conflict card shows severity, interaction type, reason, optional evidence, and “What to do”.  
5. User chooses **Save to my list** or **Cancel**.

Academic disclaimer on this tab reminds the user that times are self-entered and clinicians must confirm decisions.

### 16.3 Today checklist

- Builds today’s dose slots = every **active** medication × each of its times.  
- Sorted by time, then name.  
- Each row: time, name, status (Due / Marked taken / Marked skipped), buttons **Taken**, **Skip**, **Undo**.  
- Status map resets when the calendar day changes.  
- Explicitly **not** push notifications; the page must be open to use the checklist.

---

## 17. Quick pair check and multi-drug analysis

### 17.1 Quick-pick grid

A grid of common medication buttons (built from a curated in-page catalog of dozens of drugs with category colours: anticoagulants, NSAIDs, statins, ACE inhibitors, antibiotics, etc.). Clicking a button adds that drug as a tag.

### 17.2 Tag input + autocomplete

- Type a name and press Enter.  
- Autocomplete suggests up to 8 prefix matches from the catalog, excluding already selected tags.  
- Arrow keys / Enter / Escape supported.  
- Tags can be removed with ×.

### 17.3 Analyze Interactions

Button enables when **≥ 2** drugs are selected.

| Number of drugs | Behaviour |
|-----------------|-----------|
| 2 | One API call → single-pair results |
| 3+ | All unordered pairs analyzed in parallel → multi-pair dashboard |

Sentence sent by the UI:

`The combination of {A} and {B} may result in a drug interaction.`

### 17.4 Single-pair results (what the user sees)

1. **Severity banner** — e.g. `Danger — Pharmacokinetic / Mechanism-based`, with icon and severity level `/3`.  
2. **Summary card** — interaction reason; optional DrugBank evidence; “What to do” guidance.  
3. **How this answer was built** — clarifies model prediction vs KG reference vs Lipinski input; shows modality coverage pills (name found in text / KG embedding / Lipinski).  
4. **Technical details (collapsible)** — NER tags, KG status, interaction softmax bars, severity softmax bars, Lipinski table.

### 17.5 Friendly interaction labels

| Raw model label | Display label |
|-----------------|---------------|
| false | No interaction detected |
| mechanism | Pharmacokinetic / Mechanism-based |
| effect | Pharmacodynamic / Effect-based |
| advise | Advisory / Monitoring required |
| int | Interaction (generic) |

Special case: if interaction is `false` but severity is not `safe`, the UI may show **Potential interaction (model uncertainty)** instead of “No interaction detected.”

### 17.6 Multi-pair results

- Overall risk = maximum severity among pairs.  
- Counts: medications, pairs, how many pairs are caution+.  
- Top critical pairs (up to 3 with warning/danger).  
- Deduplicated risk themes.  
- Full pairwise card list with coloured left borders.

---

## 18. Explainability panels and uncertainty display

### 18.1 Uncertainty heuristic

Compute the gap between the top and second severity softmax probabilities. If gap **< 0.03**, show a subtitle:

**Uncertain: the top two severity classes are within 3 points.**

The headline still shows the top class; uncertainty is not used to rewrite the primary severity word into a fake “Uncertain” title (an earlier UI mistake that confused demos).

### 18.2 Why explainability was added

Teacher feedback and internal review both stressed that the page must not look like a mysterious black box, and must not imply that DrugBank cards are alternate model heads. The “How this answer was built” block is the product answer to that requirement.

---

## 19. Optional Claude assistant layer

**Files:** `backend/app/api/assistant_routes.py`, assistant card inside `demo.html` (Quick pair tab).

### Behaviour

- Requires `anthropic` package and environment variable `ANTHROPIC_API_KEY`.  
- Default model: `claude-3-5-haiku-20241022` (overridable).  
- For DDI questions, the model is instructed to call tool `medguard_analyze_pair`.  
- Tool output is the same structured JSON as `/api/analyze`.  
- Up to 6 tool rounds; answers must stay consistent with tool JSON; academic disclaimer required; no “start/stop this medicine” prescribing.

### UI state when key missing

Assistant panel shows disabled / not configured status. Structured Analyze Interactions still works fully without Claude.

### Chat UX

- Example prompt chips (warfarin + ibuprofen style questions, general education, follow-ups).  
- Message history kept in browser memory for the session (`assistantHistory`).  
- **Send** and **New chat** buttons.  
- Reply rendered as plain text; `tool_trace` is returned by the API but not prominently visualized in the demo page.

---

## 20. Legacy React `patient-app` prototype

**Folder:** `patient-app/`  
**Stack:** Vite + React + TypeScript, dev server typically on port 5173 with `/api` proxied to FastAPI.  
**Theme:** teal (Fraunces + Manrope), different from the blue FastAPI demo.

### What it implemented

- Medication list / add / today checklist with the **same localStorage keys**.  
- Conflict check via `/api/analyze` at add time (18 Dec: saved first, with undo — see §16.2).  
- Health banner requiring API readiness before add.

### What it does **not** include

- Quick pair technical analyzer  
- Claude assistant  
- Full “How this answer was built” / softmax charts  

### Status

README states it is **superseded**. Presentation should use `http://127.0.0.1:8000/` (FastAPI `demo.html`). The React folder remains as an earlier experiment.

---

## 21. Measured experiments (compression and optimization)

These experiments answer the teacher’s compression/optimization request with measured trade-offs. They are part of the project story even when not deployed.

### 21.1 Serving baseline (CLS vs span)

| Pooling | Interaction macro-F1 (report interaction file) |
|---------|--------------------------------------------------|
| CLS | 0.4190 |
| Span | 0.2103 |

Two-checkpoint CPU cost before changes: disk **845.4 MB**, latency **0.243 s/pair**, RAM ~**1388 MB**.

Split leakage note: **49.11%** of DDI val pairs also appear in train; **22.62%** for severity val pairs. Later span decisions therefore emphasize pair-disjoint scoring.

### 21.2 Frozen-trunk Stage 3 (training ablation)

Freeze encoder, NER, interaction head, and shared trunk; train severity only.  
Pre-registered acceptance band for severity macro-F1: **0.2915–0.4271** (bootstrap CI of original 0.3602).  
Result: **0.3214** → band passed. Artefact: `stage3_severity_frozen_trunk.pt`.

This justifies that severity *can* train on a frozen trunk. It is **not** automatically the same as shipping one BERT forward in the demo.

### 21.3 One BERT forward (serving consolidation)

Latency **0.243 → 0.121 s/pair**, RAM ~**1388 → 1153 MB**.  
Quality under span pooling was not demo-acceptable (known interacting pairs often predicted `false`). **Not deployed.**

### 21.4 Dynamic INT8 PTQ

Applied to linear layers of the frozen-trunk checkpoint (embeddings / LayerNorm / attention matmuls stay FP32).

| Metric | FP32 | INT8 |
|--------|------|------|
| Disk | 422.7 MB | 171.0 MB (~2.5×) |
| Latency (span) | 0.132 s | 0.066 s (~2×) |
| Severity span macro-F1 | 0.3173 | 0.1647 |
| Caution / warning / danger F1 | (non-zero historically) | **0** |

**Deployment decision:** keep INT8 file as evidence; **live demo stays FP32**.

### 21.5 Distillation

Skipped after the frozen-trunk gate passed and after review concluded that “distilling only tiny pair MLPs” would not be honest encoder compression. Encoder distillation remains future work if single-trunk serving is revisited.

---

## 22. Span-consistent retraining (deployed improvement)

### Motivation

Align training pooling with demo pooling; evaluate on pairs absent from training.

### Held-out (pair-disjoint) comparison — `span_disjoint_eval.json`

| Metric | Old demo checkpoints | Span-trained checkpoints |
|--------|----------------------|--------------------------|
| Interaction macro-F1 | 0.2024 | **0.5098** |
| Severity macro-F1 | 0.3285 | **0.4421** |
| Switch decision | — | both switches **true** |

Progress report also records on the held-out set:

| Metric | Before | After |
|--------|--------|-------|
| Interaction accuracy | 0.24 | **0.81** |
| Danger recall | 0.15 | **0.50** |

Disjoint sizes: **1687** interaction pairs, **260** severity pairs.

During training, Stage 2 span best pair-disjoint macro-F1 reached about **0.5332** (epoch 9); the formal switch decision uses the common evaluation script above.

### Live after switch

`main.py` loads `stage2_interaction_span.pt` and `stage3_severity_span.pt`. Original April files remain on disk untouched.

---

## 23. Quantitative results tables

### 23.1 Published last-semester (CLS report path)

| Head | Macro-F1 |
|------|----------|
| NER (B+I) | 0.9517 |
| Interaction | 0.4190 |
| Severity | 0.3602 |
| DDInter coverage | 795 / 3411 = 23.31% |

### 23.2 Serving baseline severity (stage3, linked val 336)

| Pooling | Macro-F1 | Bootstrap 95% CI |
|---------|----------|------------------|
| CLS | 0.3602 | 0.2915–0.4271 |
| Span | 0.3173 | 0.2714–0.3577 |

### 23.3 INT8 severity span collapse

Macro-F1 **0.1647**; caution/warning/danger F1 all **0**.

### 23.4 Span disjoint eval (deploy decision)

Interaction 0.2024 → 0.5098; severity 0.3285 → 0.4421.

Supporting JSON files:

- `backend/app/reports/serving_baseline.json`  
- `backend/app/reports/int8_baseline.json`  
- `backend/app/reports/span_disjoint_eval.json`  

---

## 24. Checkpoint inventory

Directory: `backend/app/models/checkpoints/` (gitignored; download via Drive).

| File | Role today |
|------|------------|
| `stage1_ner_best.pt` | Training chain init only |
| `stage2_interaction_best_baseline_04190.pt` | Report interaction reference (CLS 0.4190) |
| `stage2_interaction_best.pt` | Legacy April interaction weights |
| `stage2_interaction_span.pt` | **LIVE interaction** |
| `stage3_severity_best.pt` | Legacy April NER+severity |
| `stage3_severity_span.pt` | **LIVE NER + severity** |
| `stage3_severity_frozen_trunk.pt` | Experiment only |
| `stage3_severity_frozen_trunk_int8.pt` | Experiment only |
| `best_model_3heads.pt` | Optional legacy fallback |

---

## 25. How to run the project

### Requirements

- Python 3.11 recommended  
- Dependencies in `backend/requirements.txt` (torch, transformers, fastapi, uvicorn, etc.)  
- Optional `requirements-llm.txt` for Anthropic  
- Checkpoints placed under `backend/app/models/checkpoints/`  
- Optional full datasets for retraining  

### Typical Windows start (development machine used in this project)

```powershell
cd C:\Users\a\MedGuard-last\backend
$env:PYTHONUNBUFFERED='1'
& "C:\Users\a\medguard (8)\medguard\backend\venv\Scripts\python.exe" -u main.py
```

Then open: **http://localhost:8000/** (or the printed port if 8000 was busy).

### Verify

1. `GET /api/health` → models and tokenizer true.  
2. Quick pair check: Warfarin + Aspirin (or Phenytoin + Simvastatin) → non-empty banner.  
3. Technical details open → softmax bars + Lipinski raw numbers.  
4. My medications → add a drug against an existing one → conflict cards appear immediately after Add, with “Undo — remove X” (18 Dec; see §16.2).

### Retrain (high level)

```bash
cd backend
python -m app.data.drugbank_processor
python -m app.knowledge_graph.kg_builder_full
python -m app.models.trainer --stage all
# span-consistent path example:
python -m app.models.trainer --stage 2 --span-pooling
python -m app.models.trainer --stage 3 --span-pooling --init-ckpt .../stage2_interaction_span.pt --save-name stage3_severity_span.pt
```

---

## 26. Project folder structure

```text
MedGuard-last/
├── README.md
├── CHECKPOINTS.md
├── MedGuard_Report_220717702.pdf          # earlier full academic report
├── MedGuard_Compression_Results.md/.pdf   # compression study note
├── MedGuard_Compression_Results_T.pdf     # short teacher summary
├── MedGuard_Progress_Report_Nov2026.md/.pdf
├── MedGuard_Full_Project_Coverage_Report.md/.pdf  # this document
├── patient-app/                           # superseded React prototype
└── backend/
    ├── main.py
    ├── requirements.txt
    ├── requirements-llm.txt
    └── app/
        ├── api/
        │   ├── routes.py
        │   └── assistant_routes.py
        ├── models/
        │   ├── medguard_model.py
        │   ├── trainer.py
        │   ├── serving_baseline.py
        │   ├── int8_baseline.py
        │   ├── span_disjoint_eval.py
        │   └── checkpoints/             # *.pt (local / Drive)
        ├── data/
        │   ├── preprocessor.py
        │   ├── drugbank_processor.py
        │   ├── entity_linker.py
        │   ├── lipinski_processor.py
        │   ├── ddinter_vocabulary.py
        │   ├── kb_normalization.py
        │   ├── DB_compounds_lipinski.csv
        │   ├── ddinter_code_*.csv
        │   ├── drugbank.db              # local large artefact
        │   ├── knowledge_graph.pkl      # local large artefact
        │   └── DDICorpus/               # local corpus
        ├── knowledge_graph/
        │   ├── graph_builder.py
        │   └── kg_builder_full.py
        ├── reports/
        │   ├── serving_baseline.json
        │   ├── int8_baseline.json
        │   └── span_disjoint_eval.json
        └── static/
            └── demo.html                # LIVE UI
```

---

## 27. Known limitations

1. **DDInter coverage ~23%** limits severity learning.  
2. **Drug-class mentions** are excluded rather than expanded to ingredients.  
3. Historical **CLS vs span mismatch** hurt the old demo; fixed by span retraining, but older published CLS numbers are not identical to live span numbers.  
4. **Sentence-level split leakage** can inflate optimistic scores; pair-disjoint metrics are preferred for deployment decisions.  
5. **No probability calibration** (raw softmax).  
6. **No automated test suite / CI** in the academic repo.  
7. **Incomplete KG/Lipinski coverage** → zero vectors + modality flags.  
8. **No full modality ablation study** isolating text vs KG vs Lipinski contribution.  
9. **DrugBank keyword severity mapper** over-assigns “warning” on many edges; UI can look warning-heavy for KG cards.  
10. **Two BERT forwards** still used live (costly but quality-safer under current gates).  
11. **INT8 / one-forward** failed quality gates for severity/interaction under span serving.  
12. Patient list is **browser-local only**; not synced, not authenticated, not clinical-grade.  
13. Assistant disabled without API key.  
14. Academic English UI; not a multi-language product.

---

## 28. What a reviewer would see if they opened the demo

Imagine a laptop browser at `http://localhost:8000/`.

1. A blue academic header with **MedGuard AI**.  
2. Three tabs under the header.  
3. Default tab **My medications** with a disclaimer, empty or populated list, and an add form.  
4. Switch to **Quick pair check**: coloured quick-pick buttons, a tag box, Analyze button.  
5. Select Warfarin and Ibuprofen → Analyze → large coloured banner, guidance paragraph, expandable technical charts.  
6. Optionally open assistant examples if an API key is configured.  
7. Switch to **Today**: timed rows for active meds with Taken/Skip.  
8. `/docs` in another tab shows the OpenAPI contract.  

That is the current product surface.

---

## 29. Next planned work

From the November 2026 progress agreement and later UX work:

1. **Near term:** continue UX / application clarity (the demo already gained patient tabs + explainability; further polish and presentation packaging remain).  
2. **Later side goal:** revisit compression with methods that respect severity quality — especially **knowledge distillation** and milder quantization such as **INT16**, only with pre-set gates.  
3. Keep documenting every deployment change with before/after metrics.  
4. Optional engineering hygiene: reduce large artefacts in git history if any remain, expand DDInter coverage, calibration metrics, pharmacist evaluation study.

---

## 30. Glossary

| Term | Meaning |
|------|---------|
| Bio_ClinicalBERT | Clinical-domain BERT encoder used as MedGuard’s backbone |
| Macro-F1 | Average of per-class F1; treats rare classes equally |
| CLS pooling | Use the first transformer token as the sentence/drug proxy |
| Span-mean pooling | Average hidden states of tokens belonging to a drug mention |
| Frozen trunk | Train only severity head; freeze shared layers |
| One BERT forward | Serve all heads from one encoder pass |
| FP32 | Full-precision floating point weights (live demo) |
| Dynamic INT8 | Post-training 8-bit quantization of linear layers |
| DDInter | External DDI severity database used for Stage 3 labels |
| DrugBank | Drug knowledge base used for synonyms, edges, KG |
| Lipinski / Ro5 | Physicochemical Rule-of-Five style descriptors |
| Pair-disjoint val | Validation pairs that do not appear in the training pair set |
| localStorage | Browser key-value store used for patient meds / today checklist |

---

## 31. References

- Alsentzer, E., et al. (2019). Publicly available clinical BERT embeddings. *2nd Clinical NLP Workshop*.  
- Herrero-Zazo, M., et al. (2013). The DDI corpus. *Journal of Biomedical Informatics*.  
- Grover, A., & Leskovec, J. (2016). node2vec. *ACM SIGKDD*.  
- Lipinski, C.A., et al. (1997). Experimental and computational approaches to solubility/permeability. *Adv. Drug Deliv. Rev.*  
- Menon, A.K., et al. (2021). Long-tail learning via logit adjustment. *ICLR*.  
- Wishart, D.S., et al. (2018). DrugBank 5.0. *Nucleic Acids Research*.  
- Xiong, G., et al. (2022). DDInter. *Nucleic Acids Research*.  

---

## Closing statement

MedGuard is a complete academic stack: datasets → linker → multi-task Bio_ClinicalBERT with KG/Lipinski fusion → staged training → measured compression chapter → span-aligned deployed checkpoints → FastAPI → a three-tab browser experience that covers both academic pair analysis and lightweight personal medication list / today checklist features. Compression produced honest negative results on INT8 severity quality and on one-forward demo behaviour; those artefacts remain on disk. The live system prioritises prediction quality under span pooling and transparent UI explanation over unverified speed wins.

**End of full coverage report.**
