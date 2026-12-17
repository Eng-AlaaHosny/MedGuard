# Checkpoint Files (Google Drive)
https://drive.google.com/drive/folders/1qBovw44ooOrlT1yP_onUIVjUtQX2CEAq?usp=sharing

Model checkpoint files are intentionally excluded from this repository.

Place downloaded files in:
backend/app/models/checkpoints/

Expected live files (preferred by `main.py`):
stage2_interaction_span.pt
stage3_severity_span.pt

Legacy / fallback / experiment files (do not overwrite during defense week):
stage1_ner_best.pt
stage2_interaction_best.pt
stage2_interaction_best_baseline_04190.pt
stage3_severity_best.pt
stage3_severity_frozen_trunk.pt
stage3_severity_frozen_trunk_int8.pt
best_model_3heads.pt