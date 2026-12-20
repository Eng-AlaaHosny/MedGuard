# MedGuard

**A multi-modal deep-learning system that reads a drug pair, finds the interaction type, and grades how serious it is — with the evidence shown next to every answer.**

MedGuard combines three sources of knowledge about each drug: the **clinical text** (Bio_ClinicalBERT), the **DrugBank interaction network** (node2vec graph embeddings) and the **chemistry** of the molecule (Lipinski descriptors). One network predicts drug mentions, a five-class interaction type and a four-level severity grade. A FastAPI service and a browser interface serve it on a CPU in about a quarter of a second per pair.

| | |
|---|---|
| **Course** | SE 4004 — Software Engineering Capstone Design II |
| **University** | Muğla Sıtkı Koçman University — Faculty of Engineering, Software Engineering |
| **Author** | Alaa Hosny Saber Hassouba (220717702) |
| **Supervisor** | Doç. Dr. Selim Yılmaz |
| **Year** | 2026 |

> **Not for clinical use.** MedGuard is an academic demonstration. Its predictions are not medical advice, and an absence of a warning is not proof that a combination is safe. Always confirm medicines with a clinician or pharmacist.

---

## Contents

- [What it does](#what-it-does)
- [Results](#results)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Using the demo](#using-the-demo)
- [API](#api)
- [Training from scratch](#training-from-scratch)
- [Reproducing the evaluation](#reproducing-the-evaluation)
- [Tests](#tests)
- [Data sources](#data-sources)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [References](#references)

---

## What it does

Give MedGuard two medicines (and, optionally, a sentence of clinical context). It returns:

| Output | Values | What it tells you |
|---|---|---|
| **Drug mentions (NER)** | `O`, `B-DRUG`, `I-DRUG` | Where the drugs are in the text |
| **Interaction type** | `false`, `mechanism`, `effect`, `advise`, `int` | What kind of interaction the sentence describes, or none |
| **Severity** | `safe`, `caution`, `warning`, `danger` | How serious the combination is |

Each answer is shown together with the **DrugBank description of the pair**, the **inputs that were available** for each drug, and an optional **11-step execution trace** of the request. The model's prediction and the database text are always kept visibly separate.

**Who it is for:** older adults and people on long-term medication who want to review what they take, and pharmacists or students who want to study which pairs interact and why.

---

## Results

All scores are **macro-F1** (every class counts equally, so rare classes matter). The headline numbers come from the **official DDIExtraction-2013 test split** — 1,299 sentences held out from training and from model selection, scored once with the deployed checkpoints.

| Task | MedGuard | Majority class | DrugBank edge lookup |
|---|---|---|---|
| Drug NER, token level (47,989 tokens) | **0.9625** | — | — |
| Interaction, 5 classes (5,716 pairs) | **0.5951** (95% CI 0.5665–0.6222) | 0.1813 | — |
| Interaction, yes / no | **0.7658** | 0.4532 | 0.4616 |
| Severity, 4 levels (614 pairs) | **0.4590** (95% CI 0.4178–0.4982) | 0.1667 | — |

- **No *danger* pair is called *safe*.** Of the 83 true *danger* pairs in the test split, 47 are recovered as *danger* and the other 36 are still flagged at an elevated level.
- **It holds up on unseen pairs.** About 31% of test pairs also occur somewhere in the training sentences. On the test pairs that never occur in training, interaction macro-F1 is **0.6182** (n = 3,948) and severity **0.4522** (n = 575).
- **Fast on a CPU.** Both forward passes in full precision take about **0.25 s per pair**, inside the 500 ms design target, without ONNX or quantization.

On the pair-disjoint **validation** split used for model selection, the deployed checkpoints score 0.5098 (interaction, n = 1,687) and 0.4421 (severity, n = 260).

### Two findings worth knowing

**A training–serving mismatch, found and fixed.** The original Stage 2 and 3 checkpoints were trained with `[CLS]` pooling while the API pooled the drug spans. This produced no error — only worse predictions: serving the `[CLS]`-trained interaction checkpoint through span pooling cut validation macro-F1 from 0.4190 to 0.2103. Retraining both stages with span pooling aligned the two paths and raised live validation macro-F1 from 0.2024 to **0.5098**.

**Speed-ups were measured against a quality gate and rejected.** INT8 quantization halved latency but collapsed *caution*, *warning* and *danger* to an F1 of 0, so it was declined. A shared single encoder pass was rejected for the same reason.

> The original proposal aimed for 80–85% F1. That target is **not** met: published systems fine-tune the whole Transformer for single-task relation extraction on gold entity spans, while MedGuard freezes the encoder after Stage 1 to fit a CPU budget, finds the drugs itself, and adds a severity task. Fine-tuning the encoder on a GPU is the most promising next step.

---

## How it works

```text
sentence ──► Bio_ClinicalBERT ──► token states ───────────────► NER head  (3)
                  │
                  ├─ span-mean pooling per drug ─► text vector   768
                  │       + DrugBank node2vec embedding          128   ──► drug fusion ─► 768  (per drug)
                  │       + Lipinski descriptors                   5
                  │
                  └─ [CLS] sentence vector 768
                                            [drug A ; drug B ; CLS]  2304 ──► pair projection ─► 768
                                                                                   ├──► interaction head (5)
                                                                                   └──► severity head    (4)
```

| Component | Detail |
|---|---|
| **Encoder** | [`emilyalsentzer/Bio_ClinicalBERT`](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT), hidden size 768, max length 128, dropout 0.3 |
| **Drug fusion** | `Linear(901→768) + GELU + Dropout`, shared across both drugs |
| **Pair projection** | `Linear(2304→768) + GELU + Dropout` |
| **Heads** | NER 768→3, interaction 768→5, severity 768→4 |
| **Size** | 110.8 M parameters, 97.8% of them in the pre-trained encoder |
| **Missing inputs** | A drug with no graph vector or no Lipinski row gets zeros, and the response says so (`modality_coverage`) |

### Three-stage curriculum

| Stage | Trains | Labels | Notes |
|---|---|---|---|
| **1** | Encoder + NER head | DDI Corpus token labels | Weighted cross-entropy down-weights `O`. The encoder and NER head are frozen afterwards |
| **2** | Drug fusion, pair projection, interaction head | DDI Corpus pair labels (5 classes) | Weighted cross-entropy |
| **3** | Severity head (and trunk) | DDInter risk levels linked to corpus pairs | Balanced Softmax for the rare *caution* class |

DDInter levels map to severity as: *no match / negative* → `safe`, `minor` → `caution`, `moderate` → `warning`, `major` / `contraindicated` → `danger`.

Severity labels are **imported**, because the DDI Corpus has none. A deterministic six-step entity linker (`entity_linker.py`) matches corpus drug strings to DDInter names; **804 of 3,411** positive training pairs (23.57%) receive a label. Drug-class phrases such as "ACE inhibitors" are deliberately excluded rather than guessed. Every resolution is logged to `linking_snapshots.sqlite` with a run id.

### Serving: two passes, one rule

At runtime the API loads two full-precision checkpoints and runs both on the same input:

| Checkpoint | Provides |
|---|---|
| `stage3_severity_span.pt` | NER + severity |
| `stage2_interaction_span.pt` | Interaction type |

**Names-only rule.** When the user picks two medicines without a clinical sentence, the front end builds the sentence *"The combination of X and Y may result in a drug interaction."* On this path only, if both drugs are known to the graph and DrugBank lists **no** interaction between them, the interface reports **"No interaction found"** and states that this is not proof of safety; the raw model probabilities stay available in the technical panel. If either drug is unknown, no severity verdict is shown at all. A sentence typed by the user is never overridden.

---

## Quick start

You can run the demo without training anything, provided you have the checkpoints.

**Requirements:** Python 3.11, about 2 GB of disk for weights and dependencies. A GPU is optional; CPU inference is the design target.

### 1. Install

```powershell
git clone https://github.com/Eng-AlaaHosny/MedGuard.git
cd MedGuard/backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux / macOS:

```bash
git clone https://github.com/Eng-AlaaHosny/MedGuard.git
cd MedGuard/backend
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Get the checkpoints

Model weights and the DrugBank files are too large for git. Download them from the [Google Drive folder](https://drive.google.com/drive/folders/1qBovw44ooOrlT1yP_onUIVjUtQX2CEAq?usp=sharing). The table in [`CHECKPOINTS.md`](CHECKPOINTS.md) says where each file goes. To run the demo you need:

- `stage2_interaction_span.pt` and `stage3_severity_span.pt` in `backend/app/models/checkpoints/`
- `drugbank.db` and `knowledge_graph.pkl` in `backend/app/data/`

### 3. Run

```bash
cd backend
python main.py
```

Open **http://127.0.0.1:8000**. If port 8000 is busy, the server takes the next free port from 8000 to 8009 (or set `PORT`) and prints the address.

| URL | What |
|---|---|
| `/` | The demo interface |
| `/docs` | Interactive API documentation (Swagger) |
| `/api/health` | Which components loaded |

> `knowledge_graph.pkl` and `drugbank.db` come from the Drive folder above. Without them the server falls back to a small demo graph, and predictions rely on the text and Lipinski inputs. To rebuild them from the DrugBank XML, see [Training from scratch](#training-from-scratch).

---

## Using the demo

The interface has four tabs:

| Tab | Purpose |
|---|---|
| **Demo** | Pick two or more medicines from a catalogue of 2,157 DrugBank compounds and check every pair, highest risk first |
| **My meds** | Keep a medication list in your browser. Nothing is sent to a server for storage |
| **How it works** | Step-by-step trace of the last check: tokens, pooling, graph and chemistry lookups, forward passes, decision rule |
| **Evidence** | The evaluation results and their limits |

For each pair the result card shows the **severity** and **interaction type** (model prediction), the **DrugBank description** (database text), the **confidence**, and an expandable technical panel with per-class probabilities and which inputs were available.

---

## API

All routes are under `/api`.

| Method | Route | Purpose |
|---|---|---|
| `POST` | `/api/analyze` | Analyse one drug pair |
| `GET` | `/api/health` | Component status |
| `GET` | `/api/drugs?limit=50` | Sample of drugs known to the graph |
| `GET` | `/api/kg/subgraph?drug_a=…&drug_b=…&limit=8` | Small DrugBank neighbourhood around two drugs |
| `GET` | `/api/assistant/status` | Whether the optional assistant is configured |
| `POST` | `/api/assistant/chat` | Optional conversational layer (see below) |

### `POST /api/analyze`

```json
{ "drug_a": "Warfarin", "drug_b": "Aspirin", "text": "", "trace": false }
```

| Field | Required | Description |
|---|---|---|
| `drug_a`, `drug_b` | Yes | Drug names (empty or missing names are rejected) |
| `text` | No | A clinical sentence. If empty, the template sentence is used |
| `trace` | No | `true` adds a `trace` object with timings, tokens and rule flags |

The response includes `interaction_type`, `severity_label`, `severity_color`, `confidence`, `detected_entities`, `kg_context` (the DrugBank evidence text), `lipinski_context`, `modality_coverage`, `plain_guidance` and `interaction_reason`. Class probabilities always sum to one.

### Optional assistant

`/api/assistant/chat` lets a language model call the same inference function as a tool and explain the result in plain language. It is **off by default** and only works if you install the extra dependency and set a key:

```bash
pip install -r requirements-llm.txt
export ANTHROPIC_API_KEY=...        # PowerShell: $env:ANTHROPIC_API_KEY="..."
# optional: ANTHROPIC_MODEL overrides the default model
```

Responses include a `tool_trace`, so you can see what was called.

---

## Training from scratch

Run everything from `backend/`. The DDI Corpus, DDInter tables and Lipinski table are in the repository. The DrugBank XML cannot be redistributed, so `drugbank.db` and `knowledge_graph.pkl` are provided on Drive instead (see [`CHECKPOINTS.md`](CHECKPOINTS.md)). Rebuilding them from scratch needs the XML from [go.drugbank.com](https://go.drugbank.com) (free academic account), placed as shown:

| Asset | Path | Purpose |
|---|---|---|
| DDI Corpus (SemEval-2013 Task 9) XML | `app/data/DDICorpus/` (included) | Stages 1–3 sentences and labels |
| DrugBank 5.0 XML | `app/data/drugbank_full.xml/full database.xml` (not included) | `drugbank.db` and the graph |
| DDInter CSVs | `app/data/ddinter_code_*.csv` (included) | Severity labels |
| Lipinski table | `app/data/DB_compounds_lipinski.csv` (included) | Chemistry features |

```bash
# 1. DrugBank XML -> SQLite
python -m app.data.drugbank_processor

# 2. Interaction graph + node2vec embeddings (128-d)
python -m app.knowledge_graph.kg_builder_full

# 3. Three-stage curriculum (all stages)
python -m app.models.trainer --stage all
```

Useful options: `--stage {1,2,3,all}`, `--epochs1/2/3`, `--model`, and `--span-pooling` (train and validate with the same span pooling used in serving; it saves a new file and refuses to overwrite the original checkpoint names). `--freeze-trunk` trains only the severity head in Stage 3.

| Setting | Stage 1 | Stage 2 | Stage 3 |
|---|---|---|---|
| Epochs | 5 | 10 | 10 |
| Batch size | 16 | 4 | 4 |
| Learning rate | 2e-5 | 1e-4 | 1e-4 |
| Gradient accumulation | — | 4 | 4 |
| Validation split | 15% | 15% | 15% |
| Loss | Weighted CE | Weighted CE | Balanced Softmax |

node2vec: 200 walks of length 30, window 10, 128 dimensions.

---

## Reproducing the evaluation

Evaluation scripts never train anything. They write JSON files to `backend/app/reports/`.

```bash
cd backend
python -m app.models.serving_baseline     # validation baselines, pooling mismatch, latency, memory
python -m app.models.span_disjoint_eval   # span-trained checkpoints on pair-disjoint validation
python -m app.models.defense_eval         # per-class F1, matched baseline, modality sensitivity, bootstrap CIs
python -m app.models.official_test_eval   # official test split
python -m app.models.official_test_extra_eval   # test-split NER and pair-disjoint test subsets
python -m app.models.int8_baseline        # the rejected INT8 experiment
```

| File | Contents |
|---|---|
| `official_test_eval.json` | Official test scores, confusion matrices, DrugBank-lookup baseline |
| `official_test_extra.json` | Test-split NER score and the pair-disjoint test subsets |
| `defense_eval.json` | Pair-disjoint validation results, sensitivity analysis, latency |
| `serving_baseline.json` | Pre-retraining baseline and the `[CLS]` versus span pooling comparison |
| `span_disjoint_eval.json`, `int8_baseline.json` | Retraining comparison, quantization experiment |

> Running the evaluation scripts appends rows to `app/data/linking_snapshots.sqlite`, the entity linker's audit log. This changes that file but no weights or results.

---

## Tests

The service has **22 automated API tests** (Python `unittest`). They start the real application with the deployed checkpoints and knowledge graph and check, among other things, that every component loads, that every response has valid labels with probabilities summing to one, that empty names are rejected, that repeated requests give identical answers, and that the serving rules hold: an unrecognised name never receives a severity above *caution*, a names-only pair with no DrugBank edge reports no interaction, and a sentence typed by the user is never overridden.

```bash
cd backend
python -m unittest discover -s tests -v
```

All 22 pass in about 27 seconds on CPU. The tests cover the API, not the training pipeline.

---

## Data sources

| Source | Role |
|---|---|
| **DDI Corpus** (SemEval-2013 Task 9) | 6,976 training and 1,299 test sentences with drug mentions and pair labels (false, mechanism, effect, advise, int) |
| **DrugBank 5.0** | 4,499 drugs and 811,621 interaction edges. Source of node2vec embeddings, reference evidence text and synonyms |
| **DDInter** | 119,973 unique graded drug pairs (6,061 minor, 88,524 moderate, 25,388 major). Source of severity labels |
| **Lipinski descriptors** | Molecular weight, H-bond acceptors and donors, logP and the rule-of-five flag for 2,647 compounds |

| Artefact | Role | In git? |
|---|---|---|
| `drugbank.db` | Drugs, synonyms and interactions | No (built locally) |
| `knowledge_graph.pkl` | Graph, embeddings and name maps | No (built locally) |
| `DB_compounds_lipinski.csv`, `ddinter_code_*.csv` | Chemistry and severity sources | Yes |
| `linking_snapshots.sqlite` | Entity-linker audit log | Yes |

---

## Project structure

```text
MedGuard/
├── README.md
├── CHECKPOINTS.md                  # where to get the model weights
├── thesis/                         # report source (main.tex, references.bib, figures)
└── backend/
    ├── main.py                     # FastAPI entry point; loads models and graph at start-up
    ├── requirements.txt
    ├── requirements-llm.txt        # optional assistant
    ├── tests/test_api.py           # 22 API tests
    └── app/
        ├── api/
        │   ├── routes.py           # /api/analyze, /health, /drugs, /kg/subgraph
        │   └── assistant_routes.py # optional assistant
        ├── models/
        │   ├── medguard_model.py   # the network
        │   ├── trainer.py          # three-stage training
        │   ├── serving_baseline.py, span_disjoint_eval.py,
        │   │   defense_eval.py, official_test_eval.py,
        │   │   official_test_extra_eval.py, int8_baseline.py
        │   └── checkpoints/        # weights (not in git)
        ├── data/
        │   ├── preprocessor.py, drugbank_processor.py, lipinski_processor.py
        │   ├── entity_linker.py, ddinter_vocabulary.py, kb_normalization.py
        │   └── DB_compounds_lipinski.csv, ddinter_code_*.csv
        ├── knowledge_graph/
        │   ├── graph_builder.py, kg_builder_full.py
        ├── reports/                # evaluation results (JSON)
        └── static/demo.html        # the browser interface
```

---

## Limitations

- **Scores are modest.** Interaction 0.5951 and severity 0.4590 macro-F1 are below the 80–85% proposal target. The encoder is frozen after Stage 1 and the checkpoints come from single-seed runs.
- **Severity supervision is thin.** Only 23.57% of positive training pairs could be linked to a DDInter grade, so *caution* is the weakest class (F1 0.2241) and *int* has few examples.
- **The knowledge-graph and chemistry inputs are supporting signals.** Zeroing them at inference changes macro-F1 by at most 0.011, and no train-time ablation was run, so their contribution is bounded, not proven.
- **Names-only queries are outside the training distribution.** They are handled by the explicit DrugBank rule above, not by the model alone, and pairs that DrugBank does not list are out of reach.
- **Pair overlap.** About 31% of test pairs (and 49% of the sentence-split validation pairs) also occur in training, which is why pair-disjoint scores are reported next to the official ones.
- **No probability calibration.** Confidences are raw softmax values.
- **Not clinically validated.** No participant study was run.

**Future work:** fine-tune the encoder end-to-end on a GPU, run train-time modality ablations, widen DDInter coverage (including drug classes), train on pair-level inputs so names-only queries no longer depend on phrasing, add calibration, and run a formal usability study.

---

## References

- Alsentzer, E., et al. (2019). Publicly available clinical BERT embeddings. *2nd Clinical NLP Workshop*.
- Herrero-Zazo, M., et al. (2013). The DDI corpus. *Journal of Biomedical Informatics*, 46(5), 914–920.
- Segura-Bedmar, I., et al. (2013). SemEval-2013 Task 9: Extraction of drug–drug interactions from biomedical texts. *SemEval 2013*.
- Grover, A., & Leskovec, J. (2016). node2vec: Scalable feature learning for networks. *ACM SIGKDD*.
- Lipinski, C. A., et al. (1997). Experimental and computational approaches to estimate solubility and permeability. *Adv. Drug Deliv. Rev.*, 23, 3–25.
- Menon, A. K., et al. (2021). Long-tail learning via logit adjustment. *ICLR*.
- Wishart, D. S., et al. (2018). DrugBank 5.0. *Nucleic Acids Research*, 46(D1), D1074–D1082.
- Xiong, G., et al. (2022). DDInter: an online drug–drug interaction database. *Nucleic Acids Research*, 50(D1), D1200–D1207.

---

## Author

**Alaa Hosny Saber Hassouba** · Student ID 220717702 · alaahassouba@posta.mu.edu.tr
Supervisor: Doç. Dr. Selim Yılmaz
Muğla Sıtkı Koçman University — Faculty of Engineering, Software Engineering
