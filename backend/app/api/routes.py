# this file defines api endpoints and runs model inference for drug pairs
import os
import pickle
import sqlite3
import time
import torch
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional, Tuple, Any
from app.models.medguard_model import MedGuardModel, DDI_LABELS, NER_LABELS, SEVERITY_LABELS, SEVERITY_COLORS, KG_DIM, LIPINSKI_DIM
from app.knowledge_graph.graph_builder import DrugKnowledgeGraph
from app.data.lipinski_processor import LipinskiProcessor
from app.data.kb_normalization import normalize_kb_text
router = APIRouter()
model: Optional[MedGuardModel] = None
interaction_model: Optional[MedGuardModel] = None
tokenizer = None
kg: Optional[DrugKnowledgeGraph] = None
lipinski: Optional[LipinskiProcessor] = None
MAX_LENGTH = 128
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
DRUGBANK_DB_PATH = os.path.join(DATA_DIR, 'drugbank.db')

# this class groups logic for DDIRequest
class DDIRequest(BaseModel):
    drug_a: str
    drug_b: str
    text: Optional[str] = ''
    # When true, response includes a `trace` object (timings, tokens, rule flags).
    # Default false keeps every existing client path unchanged.
    trace: Optional[bool] = False

# this class groups logic for DetectedEntity
class DetectedEntity(BaseModel):
    text: str
    start: int
    end: int
    label: str

# this class groups logic for DDIResponse
class DDIResponse(BaseModel):
    inference_text: str
    detected_entities: List[DetectedEntity]
    interaction_type: str
    interaction_type_idx: int
    interaction_source: str
    severity_label: str
    severity_level: int
    severity_color: str
    severity_source: str
    interaction_reason: str
    evidence_text: str
    evidence_source: str
    plain_guidance: str
    kg_context: Dict
    lipinski_context: Dict
    confidence: Dict
    modality_coverage: Dict
    trace: Optional[Dict[str, Any]] = None

# this function is used to get resources
def get_resources():
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail='Model is still loading — please retry in a moment.')
    return (model, interaction_model, tokenizer, kg, lipinski)

# this function is used to decode ner
def decode_ner(text: str, ner_logits: torch.Tensor, offset_mapping: List[tuple]) -> List[DetectedEntity]:
    predictions = ner_logits.argmax(dim=-1).squeeze(0).tolist()
    entities = []
    current_start: Optional[int] = None
    current_end: Optional[int] = None
    current_label: Optional[str] = None

    # this function is used to handle flush
    def flush():
        nonlocal current_start, current_end, current_label
        if current_start is not None:
            entities.append(DetectedEntity(text=text[current_start:current_end], start=current_start, end=current_end, label=current_label))
            current_start = current_end = current_label = None
    for idx, (token_start, token_end) in enumerate(offset_mapping):
        if token_start == 0 and token_end == 0:
            flush()
            continue
        label_name = NER_LABELS.get(predictions[idx], 'O')
        if label_name == 'B-DRUG':
            flush()
            current_start = token_start
            current_end = token_end
            current_label = 'B-DRUG'
        elif label_name == 'I-DRUG' and current_start is not None:
            current_end = token_end
        else:
            flush()
    flush()
    seen = set()
    unique = []
    for e in entities:
        key = (e.start, e.end)
        if key not in seen:
            seen.add(key)
            unique.append(e)
    return unique

# this function is used to find token span
def find_token_span(drug_name: str, offset_mapping: List[tuple], text: str) -> Optional[List[tuple]]:
    char_start = text.lower().find(drug_name.lower())
    if char_start == -1:
        return None
    char_end = char_start + len(drug_name)
    tok_start = tok_end = None
    for idx, (ts, te) in enumerate(offset_mapping):
        if ts == 0 and te == 0:
            continue
        if ts >= char_start and tok_start is None:
            tok_start = idx
        if te <= char_end:
            tok_end = idx
    if tok_start is not None and tok_end is not None:
        return [(tok_start, tok_end)]
    return None

# this function is used to get kg tensor
def get_kg_tensor(drug_name: str, graph: Optional[DrugKnowledgeGraph], device: str) -> Optional[torch.Tensor]:
    if graph is None:
        return None
    resolved_name = resolve_name_for_kg(drug_name, graph)
    emb = graph.get_drug_embedding(resolved_name)
    if emb is None:
        return None
    return torch.tensor(emb, dtype=torch.float32).unsqueeze(0).to(device)

# this function is used to resolve drug id
def resolve_drug_id(drug_name: str, graph: Optional[DrugKnowledgeGraph]) -> Optional[str]:
    if graph is None:
        return None
    resolved_name = resolve_name_for_kg(drug_name, graph)
    return graph.drug_name_to_id.get(resolved_name.lower())

# this function is used to resolve name for kg
def resolve_name_for_kg(drug_name: str, graph: Optional[DrugKnowledgeGraph]) -> str:
    if graph is None:
        return drug_name
    raw = (drug_name or '').strip()
    if not raw:
        return raw
    direct = raw.lower()
    if direct in graph.drug_name_to_id:
        return direct
    norm = normalize_kb_text(raw)
    if norm in graph.drug_name_to_id:
        return norm
    if not os.path.exists(DRUGBANK_DB_PATH):
        return norm
    try:
        with sqlite3.connect(DRUGBANK_DB_PATH) as conn:
            row = conn.execute('\n                SELECT d.name\n                FROM drugbank_synonyms s\n                JOIN drugs d ON d.id = s.drug_id\n                WHERE s.norm_text = ?\n                LIMIT 1\n                ', (norm,)).fetchone()
            if row and row[0]:
                candidate = normalize_kb_text(str(row[0]))
                if candidate in graph.drug_name_to_id:
                    return candidate
            syn_rows = conn.execute('\n                SELECT s2.norm_text\n                FROM drugbank_synonyms s\n                JOIN drugbank_synonyms s2 ON s2.drug_id = s.drug_id\n                WHERE s.norm_text = ?\n                ', (norm,)).fetchall()
            for syn_row in syn_rows:
                if not syn_row or not syn_row[0]:
                    continue
                syn_norm = normalize_kb_text(str(syn_row[0]))
                if syn_norm in graph.drug_name_to_id:
                    return syn_norm
    except Exception:
        pass
    return norm

# this function is used to get lipinski tensor
def get_lipinski_tensor(drug_name: str, lip: Optional[LipinskiProcessor], graph: Optional[DrugKnowledgeGraph], device: str) -> Optional[torch.Tensor]:
    if lip is None:
        return None
    drug_id = resolve_drug_id(drug_name, graph)
    if drug_id is None:
        return None
    feats = lip.get_features(drug_id)
    if feats is None:
        return None
    return torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(device)

# this function is used to build kg context
def build_kg_context(drug_a: str, drug_b: str, graph: Optional[DrugKnowledgeGraph]) -> Dict:
    if graph is None:
        return {'status': 'Knowledge Graph not loaded'}
    resolved_a = resolve_name_for_kg(drug_a, graph)
    resolved_b = resolve_name_for_kg(drug_b, graph)
    a_avail = graph.check_drug_available(resolved_a)
    b_avail = graph.check_drug_available(resolved_b)
    result = {'drug_a': drug_a, 'drug_b': drug_b, 'resolved_drug_a': resolved_a, 'resolved_drug_b': resolved_b, 'drug_a_in_graph': a_avail, 'drug_b_in_graph': b_avail}
    if not a_avail or not b_avail:
        missing = [d for d, av in [(drug_a, a_avail), (drug_b, b_avail)] if not av]
        result['status'] = f"Data Unavailable - {', '.join(missing)} not in KG"
        result['known_interaction'] = None
        return result
    interaction_info = graph.get_interaction_info(resolved_a, resolved_b)
    if interaction_info:
        sev_map = {0: 'safe', 1: 'caution', 2: 'warning', 3: 'danger'}
        result['status'] = 'Known interaction found in DrugBank KG'
        result['known_interaction'] = {'severity': interaction_info.get('severity', 0), 'severity_label': sev_map.get(interaction_info.get('severity', 0), 'unknown'), 'description': interaction_info.get('description', ''), 'type': interaction_info.get('interaction_type', '')}
    else:
        result['status'] = 'Both drugs in KG — no direct interaction edge'
        result['known_interaction'] = None
    return result
DDI_TYPE_DESCRIPTIONS = {'false': 'No known pharmacological interaction between these drugs.', 'mechanism': 'Pharmacokinetic interaction: one drug alters the absorption, distribution, metabolism, or excretion of the other.', 'effect': 'Pharmacodynamic interaction: combined use alters the therapeutic or adverse effects of one or both drugs.', 'advise': 'Clinical guidance exists for this combination; consult prescribing information.', 'int': 'An interaction is reported; mechanism or clinical significance is unspecified.'}
SEVERITY_GUIDANCE = {'safe': "No high-risk signal was detected for this pair. Continue routine monitoring and follow your clinician's advice.", 'caution': 'Use caution with this pair. Discuss with a clinician or pharmacist, especially if symptoms change.', 'warning': 'This pair may carry clinically meaningful risk. Contact your clinician/pharmacist before continuing or adding doses.', 'danger': 'This pair may be high risk. Seek urgent clinician/pharmacist guidance before use, and get immediate help for severe symptoms.'}
SEVERITY_RANK = {'safe': 0, 'caution': 1, 'warning': 2, 'danger': 3}

# this function is used to build interaction reason
def build_interaction_reason(interaction_type: str, kg_context: Dict, drug_a: str, drug_b: str, severity_label: str) -> str:
    pair = f'{drug_a} and {drug_b}'
    known = (kg_context or {}).get('known_interaction') if isinstance(kg_context, dict) else None
    if known and known.get('description'):
        reason = f'{pair}: {str(known.get("description")).strip()}'
        if interaction_type == 'false':
            reason += ' DrugBank records this interaction. The interaction classifier did not assign a subtype.'
        return reason
    base = DDI_TYPE_DESCRIPTIONS.get(interaction_type, 'Interaction detected.')
    reason = f'{pair}: {base}'
    if interaction_type == 'false' and severity_label in {'caution', 'warning', 'danger'}:
        reason = f'{pair}: The model flagged potential risk (severity: {severity_label}) even though the interaction subtype was not confidently classified.'
    return reason

# this function is used to extract pair evidence
def extract_pair_evidence(kg_context: Dict, severity_label: str) -> tuple[str, str]:
    known = (kg_context or {}).get('known_interaction') if isinstance(kg_context, dict) else None
    if known and known.get('description'):
        return (str(known.get('description')).strip(), 'kg_context')
    return ('', 'none')

# this function is used to build lipinski context
def build_lipinski_context(drug_a: str, drug_b: str, lip: Optional[LipinskiProcessor], graph: Optional[DrugKnowledgeGraph]) -> Dict:
    if lip is None:
        return {'status': 'Lipinski data not loaded'}
    result = {}
    for drug_name in [drug_a, drug_b]:
        drug_id = resolve_drug_id(drug_name, graph)
        if drug_id and lip.is_drug_available(drug_id):
            raw = lip.get_raw_features(drug_id)
            feats = raw if raw is not None else lip.get_features(drug_id)
            result[drug_name] = {'drugbank_id': drug_id, 'molecular_weight': round(float(feats[0]), 1), 'n_hba': int(round(float(feats[1]))), 'n_hbd': int(round(float(feats[2]))), 'logp': round(float(feats[3]), 2), 'ro5_fulfilled': bool(feats[4] > 0.5), 'available': True, 'values': 'raw'}
        else:
            result[drug_name] = {'available': False, 'status': 'Data Unavailable — drug not in Lipinski dataset'}
    return result

def _ms_since(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)

def _sync_device(device: str) -> None:
    if str(device).startswith('cuda') and torch.cuda.is_available():
        torch.cuda.synchronize()

def _token_trace(tokenizer, input_ids_1d, offset_mapping, attention_mask_1d) -> List[Dict[str, Any]]:
    """Real tokenizer pieces only (non-pad). Spans are token index inclusive ranges from offset map."""
    ids = input_ids_1d.tolist() if hasattr(input_ids_1d, 'tolist') else list(input_ids_1d)
    mask = attention_mask_1d.tolist() if hasattr(attention_mask_1d, 'tolist') else list(attention_mask_1d)
    pieces = tokenizer.convert_ids_to_tokens(ids)
    out = []
    for i, (tok, mid, off) in enumerate(zip(pieces, mask, offset_mapping)):
        if int(mid) == 0:
            continue
        ts, te = int(off[0]), int(off[1])
        out.append({'index': i, 'token': tok, 'id': int(ids[i]), 'char_start': ts, 'char_end': te})
    return out

# this function is used to handle run pair inference
def run_pair_inference(drug_a: str, drug_b: str, inference_text: Optional[str]=None, include_trace: bool=False) -> DDIResponse:
    m, im, t, graph, lip = get_resources()
    device = str(next(m.parameters()).device)
    drug_a = drug_a.strip()
    drug_b = drug_b.strip()
    if not drug_a or not drug_b:
        raise HTTPException(status_code=400, detail='Both drug_a and drug_b are required.')
    used_default_template = not (inference_text and inference_text.strip())
    # The demo UI sends this same sentence, so an empty request body and the UI take
    # one identical path: different wording gives a different prediction (the model
    # classifies the sentence), and two defaults would answer the same pair two ways.
    frontend_template = f'The combination of {drug_a} and {drug_b} may result in a drug interaction.'
    if inference_text and inference_text.strip():
        infer_txt = inference_text.strip()
    else:
        infer_txt = frontend_template
    is_template_sentence = used_default_template or infer_txt == frontend_template

    t_all = time.perf_counter()
    trace: Dict[str, Any] = {}

    t0 = time.perf_counter()
    encoding = t(infer_txt, return_tensors='pt', truncation=True, padding='max_length', max_length=MAX_LENGTH, return_offsets_mapping=True)
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    offset_mapping = encoding['offset_mapping'].squeeze(0).tolist()
    if include_trace:
        trace['tokenization_ms'] = _ms_since(t0)

    t0 = time.perf_counter()
    spans_a = find_token_span(drug_a, offset_mapping, infer_txt)
    spans_b = find_token_span(drug_b, offset_mapping, infer_txt)
    if include_trace:
        trace['span_lookup_ms'] = _ms_since(t0)

    t0 = time.perf_counter()
    kg_emb_a = get_kg_tensor(drug_a, graph, device)
    kg_emb_b = get_kg_tensor(drug_b, graph, device)
    lip_feats_a = get_lipinski_tensor(drug_a, lip, graph, device)
    lip_feats_b = get_lipinski_tensor(drug_b, lip, graph, device)
    if include_trace:
        trace['modality_lookup_ms'] = _ms_since(t0)

    modality_coverage = {drug_a: {'kg_embedding': kg_emb_a is not None, 'lipinski_features': lip_feats_a is not None, 'token_span_found': spans_a is not None}, drug_b: {'kg_embedding': kg_emb_b is not None, 'lipinski_features': lip_feats_b is not None, 'token_span_found': spans_b is not None}}

    dual_forward = not (im is None or im is m)
    with torch.no_grad():
        t0 = time.perf_counter()
        _sync_device(device)
        outputs = m(input_ids=input_ids, attention_mask=attention_mask, drug_a_spans=spans_a, drug_b_spans=spans_b, kg_embedding_a=kg_emb_a, kg_embedding_b=kg_emb_b, lipinski_feats_a=lip_feats_a, lipinski_feats_b=lip_feats_b)
        _sync_device(device)
        if include_trace:
            # Live demo: stage3 checkpoint owns NER + severity heads on this forward.
            trace['forward_ner_severity_ms'] = _ms_since(t0)
        if not dual_forward:
            interaction_outputs = outputs
            if include_trace:
                trace['forward_interaction_ms'] = trace.get('forward_ner_severity_ms')
                trace['dual_forward'] = False
        else:
            t0 = time.perf_counter()
            _sync_device(device)
            interaction_outputs = im(input_ids=input_ids, attention_mask=attention_mask, drug_a_spans=spans_a, drug_b_spans=spans_b, kg_embedding_a=kg_emb_a, kg_embedding_b=kg_emb_b, lipinski_feats_a=lip_feats_a, lipinski_feats_b=lip_feats_b)
            _sync_device(device)
            if include_trace:
                trace['forward_interaction_ms'] = _ms_since(t0)
                trace['dual_forward'] = True

    t0 = time.perf_counter()
    interaction_probs = torch.softmax(interaction_outputs['interaction_logits'], dim=-1).squeeze(0)
    interaction_idx = int(interaction_probs.argmax().item())
    interaction_type = DDI_LABELS.get(interaction_idx, 'false')
    interaction_source = 'model'
    severity_probs = torch.softmax(outputs['severity_logits'], dim=-1).squeeze(0)
    severity_idx = int(severity_probs.argmax().item())
    severity_label = SEVERITY_LABELS.get(severity_idx, 'safe')
    severity_color = SEVERITY_COLORS.get(severity_label, '#28a745')
    severity_source = 'model'
    entities = decode_ner(infer_txt, outputs['ner_logits'], offset_mapping)
    confidence = {'interaction': {DDI_LABELS[i]: round(float(interaction_probs[i].item()), 4) for i in range(len(DDI_LABELS))}, 'severity': {SEVERITY_LABELS[i]: round(float(severity_probs[i].item()), 4) for i in range(len(SEVERITY_LABELS))}}
    kg_context = build_kg_context(drug_a, drug_b, graph)
    model_severity_label = severity_label
    model_interaction_type = interaction_type
    kg_no_edge_note = ''
    # Hybrid fallback (proposal §8): on the names-only template sentence the learned heads
    # over-call risk, so when DrugBank has no interaction edge the model alone may not assert
    # caution/warning/danger. Caller-supplied real text is left to the model.
    if is_template_sentence and isinstance(kg_context, dict) and not kg_context.get('known_interaction') and SEVERITY_RANK.get(severity_label, 0) > 0:
        both_in_kg = bool(kg_context.get('drug_a_in_graph')) and bool(kg_context.get('drug_b_in_graph'))
        if both_in_kg:
            severity_label = 'safe'
            severity_idx = 0
            severity_source = 'kg_no_edge'
            kg_no_edge_note = f'No documented interaction in DrugBank. This is not proof of safety. (The model\'s {model_severity_label} score on the template sentence was overridden.)'
            if interaction_type != 'false':
                interaction_type = 'false'
                interaction_idx = next((i for i, l in DDI_LABELS.items() if l == 'false'), 0)
                interaction_source = 'kg_no_edge'
        elif SEVERITY_RANK.get(severity_label, 0) > SEVERITY_RANK['caution']:
            severity_label = 'caution'
            severity_idx = SEVERITY_RANK['caution']
            severity_source = 'kg_data_unavailable'
            kg_no_edge_note = f'Data unavailable: at least one drug is not in the DrugBank knowledge graph, so the model\'s {model_severity_label} score could not be verified; capped at caution.'
        severity_color = SEVERITY_COLORS.get(severity_label, '#28a745')
    lipinski_context = build_lipinski_context(drug_a, drug_b, lip, graph)
    interaction_reason = build_interaction_reason(interaction_type, kg_context, drug_a, drug_b, severity_label)
    if kg_no_edge_note:
        interaction_reason = f'{drug_a} and {drug_b}: {kg_no_edge_note}'
    evidence_text, evidence_source = extract_pair_evidence(kg_context, severity_label)
    guide_label = severity_label
    known = (kg_context or {}).get('known_interaction') if isinstance(kg_context, dict) else None
    if known:
        kg_label = known.get('severity_label') or 'safe'
        if SEVERITY_RANK.get(kg_label, 0) > SEVERITY_RANK.get(severity_label, 0):
            guide_label = kg_label
    plain_guidance = SEVERITY_GUIDANCE.get(guide_label, 'Discuss this combination with a clinician/pharmacist before use.')
    if severity_source == 'kg_no_edge':
        plain_guidance = 'No documented interaction was found in DrugBank for this pair. This is not proof of safety; confirm with a clinician or pharmacist.'
    elif severity_source == 'kg_data_unavailable':
        plain_guidance = 'Data unavailable for at least one medicine. Discuss this combination with a clinician or pharmacist before use.'
    if include_trace:
        trace['postprocess_ms'] = _ms_since(t0)
        trace['total_ms'] = _ms_since(t_all)
        pool_a = 'span-mean' if spans_a else 'CLS fallback (span not found)'
        pool_b = 'span-mean' if spans_b else 'CLS fallback (span not found)'
        trace['pooling'] = {'drug_a': pool_a, 'drug_b': pool_b, 'method_note': 'Live span-trained checkpoints use span-mean when the drug name is found in the inference text; otherwise CLS.'}
        trace['spans'] = {
            'drug_a': {'token_range': spans_a[0] if spans_a else None, 'found': spans_a is not None},
            'drug_b': {'token_range': spans_b[0] if spans_b else None, 'found': spans_b is not None},
        }
        trace['tokens'] = _token_trace(t, input_ids.squeeze(0).cpu(), offset_mapping, attention_mask.squeeze(0).cpu())
        trace['architecture'] = {
            'kg_dim': KG_DIM,
            'lipinski_dim': LIPINSKI_DIM,
            'max_length': MAX_LENGTH,
            'label': 'fixed architecture (not measured per request)',
        }
        trace['rule_flags'] = {
            'template_sentence': is_template_sentence,
            'kg_zero_vector_a': kg_emb_a is None,
            'kg_zero_vector_b': kg_emb_b is None,
            'lipinski_zero_vector_a': lip_feats_a is None,
            'lipinski_zero_vector_b': lip_feats_b is None,
            'span_missing_a': spans_a is None,
            'span_missing_b': spans_b is None,
            'dual_forward': dual_forward,
            'heads_disagree': interaction_type == 'false' and severity_label in {'caution', 'warning', 'danger'},
            'kg_edge_present': bool(known),
            'kg_calibrated': severity_source != 'model',
            'model_severity_label': model_severity_label,
            'model_interaction_type': model_interaction_type,
        }
        trace['device'] = device

    return DDIResponse(inference_text=infer_txt, detected_entities=entities, interaction_type=interaction_type, interaction_type_idx=interaction_idx, interaction_source=interaction_source, severity_label=severity_label, severity_level=severity_idx, severity_color=severity_color, severity_source=severity_source, interaction_reason=interaction_reason, evidence_text=evidence_text, evidence_source=evidence_source, plain_guidance=plain_guidance, kg_context=kg_context, lipinski_context=lipinski_context, confidence=confidence, modality_coverage=modality_coverage, trace=trace if include_trace else None)

@router.post('/analyze', response_model=DDIResponse)
# this async function is used to handle analyze interaction
async def analyze_interaction(request: DDIRequest):
    return run_pair_inference(request.drug_a, request.drug_b, request.text, include_trace=bool(request.trace))

@router.get('/health')
# this function is used to handle health check
def health_check():
    return {'status': 'ready' if model is not None else 'loading', 'model_loaded': model is not None, 'interaction_model_loaded': interaction_model is not None, 'tokenizer_loaded': tokenizer is not None, 'kg_loaded': kg is not None, 'lipinski_loaded': lipinski is not None, 'anthropic_assistant_configured': bool(os.environ.get('ANTHROPIC_API_KEY', '').strip())}

@router.get('/drugs')
# this function is used to list kg drugs
def list_kg_drugs(limit: int=50):
    if kg is None:
        raise HTTPException(status_code=503, detail='Knowledge Graph not loaded.')
    drugs = list(kg.drug_name_to_id.keys())[:limit]
    return {'count': len(kg.drug_name_to_id), 'sample': drugs}


@router.get('/kg/subgraph')
def kg_subgraph(drug_a: str, drug_b: str, limit: int = 8):
    """Return a small DrugBank neighbourhood around two drugs for the demo graph view."""
    if kg is None:
        raise HTTPException(status_code=503, detail='Knowledge Graph not loaded.')
    a = (drug_a or '').strip()
    b = (drug_b or '').strip()
    if not a or not b:
        raise HTTPException(status_code=400, detail='drug_a and drug_b are required.')
    limit = max(1, min(int(limit or 8), 20))
    resolved_a = resolve_name_for_kg(a, kg) or a
    resolved_b = resolve_name_for_kg(b, kg) or b
    payload = kg.build_pair_subgraph(resolved_a, resolved_b, limit=limit)
    payload['query_a'] = a
    payload['query_b'] = b
    payload['node_count'] = len(payload.get('nodes') or [])
    payload['edge_count'] = len(payload.get('edges') or [])
    if payload['node_count'] == 0:
        raise HTTPException(
            status_code=404,
            detail=f'Neither "{a}" nor "{b}" resolved to a node in the local DrugBank knowledge graph.',
        )
    return payload
