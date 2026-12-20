"""Score the official DDIExtraction-2013 test split (evaluation only, no training).

The main training/evaluation scripts split the Train corpus 85/15 and report on the
15% validation part, which was also used to pick the best epoch. This script loads the
separate official Test corpus instead and scores the same live checkpoints on it.

Outputs backend/app/reports/official_test_eval.json.
"""
from __future__ import annotations

import json
import os

from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

from app.data.preprocessor import load_ddi_corpus
from app.models.defense_eval import (
    load_kg_edge_index,
    pack_metrics,
    predict_pairs_mod,
    rule_baseline,
)
from app.models.serving_baseline import DDI_NAMES, MODEL_NAME, SEV_NAMES, load_model, pair_key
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

import torch


def overlap_stats(test_samples, train_samples):
    """How many test pairs also occur as a pair in the training corpus."""
    train_pairs = {pair_key(s['drug_a'], s['drug_b']) for s in train_samples}
    shared = sum(1 for s in test_samples if pair_key(s['drug_a'], s['drug_b']) in train_pairs)
    return {
        'n_test': len(test_samples),
        'test_pairs_also_in_train': shared,
        'fraction': round(shared / max(1, len(test_samples)), 4),
        'note': 'Drug pairs recur across sentences in this corpus; the sentences themselves are disjoint.',
    }


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base, 'data')
    ckpt_dir = os.path.join(base, 'models', 'checkpoints')
    reports_dir = os.path.join(base, 'reports')
    os.makedirs(reports_dir, exist_ok=True)

    ddi_ckpt = os.path.join(ckpt_dir, 'stage2_interaction_span.pt')
    sev_ckpt = os.path.join(ckpt_dir, 'stage3_severity_span.pt')
    kg_path = os.path.join(data_dir, 'knowledge_graph.pkl')

    print('device', device, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_all, test_sents = load_ddi_corpus(os.path.join(data_dir, 'DDICorpus'))
    if not test_sents:
        raise SystemExit('Official test corpus not found under data/DDICorpus/Test')
    train_sents, _val_sents = train_test_split(train_all, test_size=0.15, random_state=42)

    kg_embeddings = load_kg_embeddings(kg_path)
    kg_name_to_id, kg_id_to_name = load_kg_name_maps(kg_path)
    lipinski = load_lipinski_features(os.path.join(data_dir, 'DB_compounds_lipinski.csv'))
    name_to_id = load_name_to_id_map(os.path.join(data_dir, 'drugbank.db'))
    ddinter_paths = [
        os.path.join(data_dir, name)
        for name in os.listdir(data_dir)
        if name.lower().startswith('ddinter_code_') and name.lower().endswith('.csv')
    ]
    severity_lookup = load_severity_from_ddinter(ddinter_paths)
    resolve_name, _ = build_stage3_resolver(
        data_dir=data_dir,
        kg_name_to_id=kg_name_to_id,
        kg_id_to_name=kg_id_to_name,
        snapshot_db_path=os.path.join(data_dir, 'linking_snapshots.sqlite'),
        config_extra={'stage': 'official_test_eval', 'resolver_vocab': 'ddinter'},
    )

    train_ddi = DDIDataset(train_sents, tokenizer).samples
    test_ddi = DDIDataset(test_sents, tokenizer).samples
    train_sev = SeverityDataset(train_sents, tokenizer, severity_lookup, resolve_name).samples
    test_sev = SeverityDataset(test_sents, tokenizer, severity_lookup, resolve_name).samples
    print(f'official test: DDI pairs {len(test_ddi)} | severity pairs {len(test_sev)}', flush=True)

    results = {
        'split': 'official DDIExtraction-2013 test corpus (data/DDICorpus/Test)',
        'device': device,
        'code_freeze_note': 'Evaluation only. Live checkpoints not retrained or modified.',
        'why': 'defense_eval.py and trainer.py both score the 15% validation split of Train, '
               'which was also used for epoch selection. This file scores the held-out official test split.',
        'test_sentences': len(test_sents),
        'train_sentences_used_for_fitting': len(train_sents),
        'checkpoints': {'interaction': ddi_ckpt, 'severity': sev_ckpt},
        'ddi_n': len(test_ddi),
        'severity_n': len(test_sev),
        'pair_overlap_interaction': overlap_stats(test_ddi, train_ddi),
        'pair_overlap_severity': overlap_stats(test_sev, train_sev),
    }

    print('=== rule baseline (official test) ===', flush=True)
    has_edge = load_kg_edge_index(kg_path)
    results['rule_baseline_drugbank_edge'] = rule_baseline(test_ddi, has_edge)
    print(json.dumps(results['rule_baseline_drugbank_edge']['macro_f1'], indent=2), flush=True)

    print('=== interaction span model (official test) ===', flush=True)
    model_ddi = load_model(ddi_ckpt, device)
    true_d, pred_d, meta_d = predict_pairs_mod(
        model_ddi, test_ddi, tokenizer, kg_embeddings, name_to_id, lipinski, device, 'ddi'
    )
    results['interaction_span'] = pack_metrics(true_d, pred_d, DDI_NAMES)
    results['interaction_span']['meta'] = meta_d
    print('interaction macro', results['interaction_span']['macro_f1'],
          'bootstrap', results['interaction_span']['bootstrap'], flush=True)
    del model_ddi

    print('=== severity span model (official test) ===', flush=True)
    model_sev = load_model(sev_ckpt, device)
    true_s, pred_s, meta_s = predict_pairs_mod(
        model_sev, test_sev, tokenizer, kg_embeddings, name_to_id, lipinski, device, 'severity'
    )
    results['severity_span'] = pack_metrics(true_s, pred_s, SEV_NAMES)
    results['severity_span']['meta'] = meta_s
    print('severity macro', results['severity_span']['macro_f1'],
          'bootstrap', results['severity_span']['bootstrap'], flush=True)

    out_path = os.path.join(reports_dir, 'official_test_eval.json')
    with open(out_path, 'w', encoding='utf-8') as handle:
        json.dump(results, handle, indent=2)
    print('wrote', out_path, flush=True)


if __name__ == '__main__':
    main()
