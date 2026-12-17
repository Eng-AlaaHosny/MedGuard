"""Defense-week evaluation extras (no training).

Outputs backend/app/reports/defense_eval.json with:
- pair-disjoint per-class F1 + confusion matrices (interaction + severity)
- DrugBank-edge rule baseline on the same 1687 DDI pairs
- modality sensitivity (zero KG / zero Lipinski at inference)
- bootstrap CIs on span-trained macro-F1
- latency vs 500 ms target (dual FP32 forwards)
"""
from __future__ import annotations

import json
import os
import pickle
import time
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

from app.data.preprocessor import load_ddi_corpus
from app.models.serving_baseline import (
    DDI_NAMES,
    MODEL_NAME,
    SEV_NAMES,
    bootstrap_macro,
    find_token_span,
    load_model,
    pair_key,
)
from app.models.span_disjoint_eval import disjoint
from app.models.trainer import (
    DDIDataset,
    SeverityDataset,
    build_stage3_resolver,
    kg_or_zero,
    lip_by_name_or_zero,
    load_kg_embeddings,
    load_kg_name_maps,
    load_lipinski_features,
    load_name_to_id_map,
    load_severity_from_ddinter,
    normalize_drug_name,
)


def predict_pairs_mod(
    model,
    samples,
    tokenizer,
    kg_embeddings,
    name_to_id,
    lipinski,
    device,
    head,
    batch_size=16,
    zero_kg=False,
    zero_lip=False,
    collect_labels=True,
):
    true, pred = [], []
    span_found = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = samples[start:start + batch_size]
            encodings = tokenizer(
                [s['text'] for s in batch],
                max_length=128,
                truncation=True,
                padding='max_length',
                return_offsets_mapping=True,
                return_tensors='pt',
            )
            ids = encodings['input_ids'].to(device)
            mask = encodings['attention_mask'].to(device)
            offsets = encodings['offset_mapping'].tolist()
            spans_a, spans_b = [], []
            for sample, off in zip(batch, offsets):
                sa = find_token_span(sample['drug_a'], off, sample['text'])
                sb = find_token_span(sample['drug_b'], off, sample['text'])
                spans_a.append(sa)
                spans_b.append(sb)
                if sa and sb:
                    span_found += 1
            if zero_kg:
                kg_a = torch.zeros(len(batch), 128, device=device)
                kg_b = torch.zeros(len(batch), 128, device=device)
            else:
                kg_a = torch.cat([kg_or_zero(s['drug_a'], kg_embeddings, device) for s in batch], dim=0)
                kg_b = torch.cat([kg_or_zero(s['drug_b'], kg_embeddings, device) for s in batch], dim=0)
            if zero_lip:
                lip_a = torch.zeros(len(batch), 5, device=device)
                lip_b = torch.zeros(len(batch), 5, device=device)
            else:
                lip_a = torch.cat([lip_by_name_or_zero(s['drug_a'], name_to_id, lipinski, device) for s in batch], dim=0)
                lip_b = torch.cat([lip_by_name_or_zero(s['drug_b'], name_to_id, lipinski, device) for s in batch], dim=0)
            out = model(
                input_ids=ids,
                attention_mask=mask,
                drug_a_spans=spans_a,
                drug_b_spans=spans_b,
                kg_embedding_a=kg_a,
                kg_embedding_b=kg_b,
                lipinski_feats_a=lip_a,
                lipinski_feats_b=lip_b,
            )
            logits = out['interaction_logits'] if head == 'ddi' else out['severity_logits']
            pred.extend(logits.argmax(-1).cpu().tolist())
            if collect_labels:
                label_key = 'label' if head == 'ddi' else 'severity_label'
                true.extend(int(s[label_key].item()) for s in batch)
            done = min(start + batch_size, len(samples))
            if done % 400 == 0 or done == len(samples):
                tag = 'full'
                if zero_kg and zero_lip:
                    tag = 'no_kg_no_lip'
                elif zero_kg:
                    tag = 'no_kg'
                elif zero_lip:
                    tag = 'no_lip'
                print(f'    {tag} {head}: {done}/{len(samples)}', flush=True)
    return true, pred, {'span_both_found': span_found, 'n': len(samples)}


def pack_metrics(true, pred, names):
    labels = list(range(len(names)))
    report = classification_report(true, pred, target_names=names, labels=labels, zero_division=0, output_dict=True)
    cm = confusion_matrix(true, pred, labels=labels).tolist()
    per_class = f1_score(true, pred, average=None, labels=labels, zero_division=0)
    support = Counter(true)
    macro = float(f1_score(true, pred, average='macro', zero_division=0, labels=labels))
    return {
        'macro_f1': round(macro, 4),
        'accuracy': round(float(report['accuracy']), 4),
        'per_class': {
            names[i]: {'f1': round(float(per_class[i]), 4), 'support': int(support.get(i, 0))}
            for i in labels
        },
        'confusion_matrix': {'labels': names, 'matrix': cm},
        'bootstrap': bootstrap_macro(true, pred, len(names)),
        'sklearn_report': {
            k: (
                {sk: (round(float(sv), 4) if isinstance(sv, (float, np.floating)) else sv) for sk, sv in v.items()}
                if isinstance(v, dict)
                else (round(float(v), 4) if isinstance(v, (float, np.floating, int)) else v)
            )
            for k, v in report.items()
        },
    }


def load_kg_edge_index(kg_path):
    with open(kg_path, 'rb') as handle:
        payload = pickle.load(handle)
    graph = payload['graph']
    name_to_id = payload.get('drug_name_to_id') or {}
    # lower-case name map
    lower_map = {str(k).lower(): v for k, v in name_to_id.items()}

    def has_edge(a, b):
        na, nb = normalize_drug_name(a), normalize_drug_name(b)
        id_a = lower_map.get(na) or lower_map.get(a.lower())
        id_b = lower_map.get(nb) or lower_map.get(b.lower())
        if id_a is None or id_b is None:
            return False
        return bool(graph.has_edge(id_a, id_b) or graph.has_edge(id_b, id_a))

    return has_edge


def rule_baseline(samples, has_edge):
    """Binary: gold interaction = label != false; rule = DrugBank edge exists."""
    y_true, y_pred = [], []
    for sample in samples:
        gold_pos = int(sample['label'].item()) != 0
        rule_pos = has_edge(sample['drug_a'], sample['drug_b'])
        y_true.append(1 if gold_pos else 0)
        y_pred.append(1 if rule_pos else 0)
    labels = [0, 1]
    names = ['no_interaction', 'interaction']
    report = classification_report(y_true, y_pred, target_names=names, labels=labels, zero_division=0, output_dict=True)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return {
        'definition': 'DrugBank KG edge exists -> predict interaction; else no_interaction. Gold positive = DDI label != false.',
        'n': len(samples),
        'edge_hits': int(sum(y_pred)),
        'gold_positives': int(sum(y_true)),
        'accuracy': round(float(report['accuracy']), 4),
        'macro_f1': round(float(f1_score(y_true, y_pred, average='macro', zero_division=0, labels=labels)), 4),
        'binary_f1_interaction': round(float(f1_score(y_true, y_pred, average='binary', zero_division=0, pos_label=1)), 4),
        'per_class': {
            names[i]: {
                'precision': round(float(report[names[i]]['precision']), 4),
                'recall': round(float(report[names[i]]['recall']), 4),
                'f1': round(float(report[names[i]]['f1-score']), 4),
                'support': int(report[names[i]]['support']),
            }
            for i in labels
        },
        'confusion_matrix': {'labels': names, 'matrix': cm},
        'note': 'Rule baseline is binary. Neural model reports 5-class macro-F1; do not equate the two numbers directly.',
    }


def measure_latency(model_sev, model_int, samples, tokenizer, kg_embeddings, name_to_id, lipinski, device, n=30):
    subset = samples[:n]
    # warmup — DDI samples have 'label' not 'severity_label'; skip label collection
    _ = predict_pairs_mod(
        model_sev, subset[:2], tokenizer, kg_embeddings, name_to_id, lipinski, device, 'severity',
        batch_size=1, collect_labels=False,
    )
    _ = predict_pairs_mod(
        model_int, subset[:2], tokenizer, kg_embeddings, name_to_id, lipinski, device, 'ddi',
        batch_size=1, collect_labels=False,
    )
    t0 = time.perf_counter()
    for sample in subset:
        _ = predict_pairs_mod(
            model_sev, [sample], tokenizer, kg_embeddings, name_to_id, lipinski, device, 'severity',
            batch_size=1, collect_labels=False,
        )
        _ = predict_pairs_mod(
            model_int, [sample], tokenizer, kg_embeddings, name_to_id, lipinski, device, 'ddi',
            batch_size=1, collect_labels=False,
        )
    elapsed = time.perf_counter() - t0
    per = elapsed / max(1, len(subset))
    return {
        'n_pairs': len(subset),
        'total_seconds': round(elapsed, 3),
        'seconds_per_pair_dual_forward': round(per, 4),
        'target_seconds': 0.5,
        'meets_500ms_target': bool(per < 0.5),
        'device': device,
        'note': 'Dual FP32 forwards (severity/NER checkpoint + interaction checkpoint), span pooling, batch size 1.',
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
    train_all, _ = load_ddi_corpus(os.path.join(data_dir, 'DDICorpus'))
    train_sents, val_sents = train_test_split(train_all, test_size=0.15, random_state=42)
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
        config_extra={'stage': 'defense_eval', 'resolver_vocab': 'ddinter'},
    )

    train_ddi = DDIDataset(train_sents, tokenizer).samples
    val_ddi = disjoint(train_ddi, DDIDataset(val_sents, tokenizer).samples)
    train_sev = SeverityDataset(train_sents, tokenizer, severity_lookup, resolve_name).samples
    val_sev = disjoint(train_sev, SeverityDataset(val_sents, tokenizer, severity_lookup, resolve_name).samples)
    print(f'disjoint DDI {len(val_ddi)} | disjoint severity {len(val_sev)}', flush=True)

    results = {
        'device': device,
        'code_freeze_note': 'Evaluation only. Live checkpoints not retrained.',
        'ddi_disjoint_n': len(val_ddi),
        'severity_disjoint_n': len(val_sev),
        'sentence_split_leak_note': 'Under the 15% sentence split, about 49% of DDI val pairs also appear in train; this script uses pair-disjoint subsets only.',
        'checkpoints': {'interaction': ddi_ckpt, 'severity': sev_ckpt},
    }

    print('=== rule baseline ===', flush=True)
    has_edge = load_kg_edge_index(kg_path)
    results['rule_baseline_drugbank_edge'] = rule_baseline(val_ddi, has_edge)
    print(json.dumps(results['rule_baseline_drugbank_edge'], indent=2), flush=True)

    print('=== interaction span model ===', flush=True)
    model_ddi = load_model(ddi_ckpt, device)
    true_d, pred_d, meta_d = predict_pairs_mod(
        model_ddi, val_ddi, tokenizer, kg_embeddings, name_to_id, lipinski, device, 'ddi'
    )
    results['interaction_span'] = pack_metrics(true_d, pred_d, DDI_NAMES)
    results['interaction_span']['meta'] = meta_d
    print('interaction macro', results['interaction_span']['macro_f1'], 'bootstrap', results['interaction_span']['bootstrap'], flush=True)

    print('=== interaction sensitivity ===', flush=True)
    sens = {}
    for key, zk, zl in [
        ('full', False, False),
        ('zero_kg', True, False),
        ('zero_lipinski', False, True),
        ('zero_kg_and_lipinski', True, True),
    ]:
        if key == 'full':
            sens[key] = {
                'macro_f1': results['interaction_span']['macro_f1'],
                'note': 'Same as interaction_span above.',
            }
            continue
        t, p, _ = predict_pairs_mod(
            model_ddi, val_ddi, tokenizer, kg_embeddings, name_to_id, lipinski, device, 'ddi', zero_kg=zk, zero_lip=zl
        )
        sens[key] = {
            'macro_f1': round(float(f1_score(t, p, average='macro', zero_division=0, labels=list(range(5)))), 4),
            'bootstrap': bootstrap_macro(t, p, 5),
        }
        print(key, sens[key]['macro_f1'], flush=True)
    results['modality_sensitivity_interaction'] = {
        'label': 'sensitivity analysis at inference (model trained WITH KG+Lipinski; zeroing is not a full ablation)',
        'variants': sens,
    }

    # free interaction model before severity if memory tight — keep for latency dual path
    print('=== severity span model ===', flush=True)
    model_sev = load_model(sev_ckpt, device)
    true_s, pred_s, meta_s = predict_pairs_mod(
        model_sev, val_sev, tokenizer, kg_embeddings, name_to_id, lipinski, device, 'severity'
    )
    results['severity_span'] = pack_metrics(true_s, pred_s, SEV_NAMES)
    results['severity_span']['meta'] = meta_s
    # danger recall
    danger_idx = 3
    danger_true = sum(1 for t in true_s if t == danger_idx)
    danger_hit = sum(1 for t, p in zip(true_s, pred_s) if t == danger_idx and p == danger_idx)
    results['severity_span']['danger_recall'] = round(danger_hit / max(1, danger_true), 4)
    results['severity_span']['danger_support'] = int(danger_true)
    print(
        'severity macro',
        results['severity_span']['macro_f1'],
        'danger_recall',
        results['severity_span']['danger_recall'],
        'bootstrap',
        results['severity_span']['bootstrap'],
        flush=True,
    )

    print('=== severity sensitivity ===', flush=True)
    sens_s = {}
    for key, zk, zl in [
        ('full', False, False),
        ('zero_kg', True, False),
        ('zero_lipinski', False, True),
        ('zero_kg_and_lipinski', True, True),
    ]:
        if key == 'full':
            sens_s[key] = {'macro_f1': results['severity_span']['macro_f1']}
            continue
        t, p, _ = predict_pairs_mod(
            model_sev, val_sev, tokenizer, kg_embeddings, name_to_id, lipinski, device, 'severity', zero_kg=zk, zero_lip=zl
        )
        sens_s[key] = {
            'macro_f1': round(float(f1_score(t, p, average='macro', zero_division=0, labels=list(range(4)))), 4),
            'bootstrap': bootstrap_macro(t, p, 4),
        }
        print(key, sens_s[key]['macro_f1'], flush=True)
    results['modality_sensitivity_severity'] = {
        'label': 'sensitivity analysis at inference (not a full ablation)',
        'variants': sens_s,
    }

    print('=== latency ===', flush=True)
    results['latency'] = measure_latency(
        model_sev, model_ddi, val_ddi, tokenizer, kg_embeddings, name_to_id, lipinski, device, n=30
    )
    print(json.dumps(results['latency'], indent=2), flush=True)

    out = os.path.join(reports_dir, 'defense_eval.json')
    with open(out, 'w', encoding='utf-8') as handle:
        json.dump(results, handle, indent=2)
    print('wrote', out, flush=True)


if __name__ == '__main__':
    main()
