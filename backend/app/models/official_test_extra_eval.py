"""Evaluation only: NER on the official test split, plus pair-disjoint test subsets.

Writes backend/app/reports/official_test_extra.json. No training, no weight changes.
"""
import json
import os

import torch
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

from app.data.preprocessor import load_ddi_corpus
from app.models.defense_eval import pack_metrics, predict_pairs_mod
from app.models.serving_baseline import DDI_NAMES, MODEL_NAME, SEV_NAMES, load_model, pair_key, eval_ner
from app.models.trainer import (
    DDIDataset,
    SeverityDataset,
    build_stage3_resolver,
    load_kg_embeddings,
    load_kg_name_maps,
    load_lipinski_features,
    load_name_to_id_map,
    load_severity_from_ddinter,
)


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base, 'data')
    ckpt_dir = os.path.join(base, 'models', 'checkpoints')
    reports_dir = os.path.join(base, 'reports')
    ddi_ckpt = os.path.join(ckpt_dir, 'stage2_interaction_span.pt')
    sev_ckpt = os.path.join(ckpt_dir, 'stage3_severity_span.pt')
    kg_path = os.path.join(data_dir, 'knowledge_graph.pkl')

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_all, test_sents = load_ddi_corpus(os.path.join(data_dir, 'DDICorpus'))
    train_sents, _ = train_test_split(train_all, test_size=0.15, random_state=42)

    kg_embeddings = load_kg_embeddings(kg_path)
    kg_name_to_id, kg_id_to_name = load_kg_name_maps(kg_path)
    lipinski = load_lipinski_features(os.path.join(data_dir, 'DB_compounds_lipinski.csv'))
    name_to_id = load_name_to_id_map(os.path.join(data_dir, 'drugbank.db'))
    ddinter_paths = [os.path.join(data_dir, n) for n in os.listdir(data_dir)
                     if n.lower().startswith('ddinter_code_') and n.lower().endswith('.csv')]
    severity_lookup = load_severity_from_ddinter(ddinter_paths)
    resolve_name, _ = build_stage3_resolver(
        data_dir=data_dir, kg_name_to_id=kg_name_to_id, kg_id_to_name=kg_id_to_name,
        snapshot_db_path=os.path.join(data_dir, 'linking_snapshots.sqlite'),
        config_extra={'stage': 'official_test_extra', 'resolver_vocab': 'ddinter'},
    )

    train_ddi = DDIDataset(train_sents, tokenizer).samples
    test_ddi = DDIDataset(test_sents, tokenizer).samples
    train_sev = SeverityDataset(train_sents, tokenizer, severity_lookup, resolve_name).samples
    test_sev = SeverityDataset(test_sents, tokenizer, severity_lookup, resolve_name).samples
    train_ddi_keys = {pair_key(s['drug_a'], s['drug_b']) for s in train_ddi}
    train_sev_keys = {pair_key(s['drug_a'], s['drug_b']) for s in train_sev}

    out = {
        'split': 'official DDIExtraction-2013 test corpus (data/DDICorpus/Test)',
        'code_freeze_note': 'Evaluation only. Checkpoints not retrained or modified.',
        'test_sentences': len(test_sents),
    }

    print('=== severity model: NER on official test ===', flush=True)
    model_sev = load_model(sev_ckpt, device)
    out['ner_official_test'] = eval_ner(model_sev, test_sents, tokenizer, device)
    out['ner_official_test']['checkpoint'] = os.path.basename(sev_ckpt)
    print(out['ner_official_test'], flush=True)

    print('=== severity: pair-disjoint subset ===', flush=True)
    true_s, pred_s, _ = predict_pairs_mod(model_sev, test_sev, tokenizer, kg_embeddings,
                                          name_to_id, lipinski, device, 'severity')
    keep = [i for i, s in enumerate(test_sev) if pair_key(s['drug_a'], s['drug_b']) not in train_sev_keys]
    out['severity_pair_disjoint'] = pack_metrics([true_s[i] for i in keep], [pred_s[i] for i in keep], SEV_NAMES)
    out['severity_pair_disjoint']['n'] = len(keep)
    print('severity disjoint', out['severity_pair_disjoint']['macro_f1'], len(keep), flush=True)
    del model_sev

    print('=== interaction: pair-disjoint subset ===', flush=True)
    model_ddi = load_model(ddi_ckpt, device)
    true_d, pred_d, _ = predict_pairs_mod(model_ddi, test_ddi, tokenizer, kg_embeddings,
                                          name_to_id, lipinski, device, 'ddi')
    keep = [i for i, s in enumerate(test_ddi) if pair_key(s['drug_a'], s['drug_b']) not in train_ddi_keys]
    out['interaction_pair_disjoint'] = pack_metrics([true_d[i] for i in keep], [pred_d[i] for i in keep], DDI_NAMES)
    out['interaction_pair_disjoint']['n'] = len(keep)
    print('interaction disjoint', out['interaction_pair_disjoint']['macro_f1'], len(keep), flush=True)

    path = os.path.join(reports_dir, 'official_test_extra.json')
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=2)
    print('wrote', path, flush=True)


if __name__ == '__main__':
    main()

