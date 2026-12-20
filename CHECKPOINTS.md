# Model and data files (Google Drive)

https://drive.google.com/drive/folders/1qBovw44ooOrlT1yP_onUIVjUtQX2CEAq?usp=sharing

These files are too large for git, so they are shared through the Drive folder above.

| File | Put it in | What it is |
|---|---|---|
| `stage2_interaction_span.pt` | `backend/app/models/checkpoints/` | Interaction model (live) |
| `stage3_severity_span.pt` | `backend/app/models/checkpoints/` | Severity model (live) |
| `stage1_ner_best.pt` | `backend/app/models/checkpoints/` | Drug-mention (NER) model, used as the starting point when retraining |
| `drugbank.db` | `backend/app/data/` | Drug names, synonyms and interactions built from DrugBank |
| `knowledge_graph.pkl` | `backend/app/data/` | Knowledge graph with node2vec embeddings |

To run the demo you need the two live checkpoints, `drugbank.db` and `knowledge_graph.pkl`. Without the last two, the server starts with a small demo graph and the DrugBank evidence panel is limited.

After copying the files, run `python main.py` from `backend/` and open http://127.0.0.1:8000. `/api/health` shows which components loaded.
