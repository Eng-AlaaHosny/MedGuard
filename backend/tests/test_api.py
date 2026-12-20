"""Automated API tests for MedGuard.

These tests start the real application in-process (real checkpoints, real
knowledge graph) and send requests to it. They only read: nothing is trained,
changed, or written. Run from the backend folder:

    python -m unittest discover -s tests -v

Startup loads two Bio_ClinicalBERT checkpoints, so the first test takes about
20 seconds on CPU.
"""
import os
import sys
import unittest

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from fastapi.testclient import TestClient  # noqa: E402

DDI_CLASSES = {"false", "mechanism", "effect", "advise", "int"}
SEVERITY_CLASSES = {"safe", "caution", "warning", "danger"}
RANK = {"safe": 0, "caution": 1, "warning": 2, "danger": 3}

_ctx = None
client = None


def setUpModule():
    """Start the app once for all tests (loads the models, graph, and tables)."""
    global _ctx, client
    from main import app

    _ctx = TestClient(app)
    client = _ctx.__enter__()


def tearDownModule():
    if _ctx is not None:
        _ctx.__exit__(None, None, None)


def analyze(drug_a, drug_b, text=None, trace=False):
    body = {"drug_a": drug_a, "drug_b": drug_b}
    if text:
        body["text"] = text
    if trace:
        body["trace"] = True
    return client.post("/api/analyze", json=body)


class ServiceTests(unittest.TestCase):
    """The service is up and everything it needs is loaded."""

    def test_health_reports_everything_loaded(self):
        r = client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        j = r.json()
        self.assertEqual(j["status"], "ready")
        for key in ("model_loaded", "interaction_model_loaded", "tokenizer_loaded",
                    "kg_loaded", "lipinski_loaded"):
            self.assertTrue(j[key], key)

    def test_drug_catalog_is_available(self):
        r = client.get("/api/drugs")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["count"] > 4000, True)

    def test_demo_page_is_served(self):
        r = client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("MedGuard", r.text)


class ResponseContractTests(unittest.TestCase):
    """Every answer has the same shape and valid values."""

    def setUp(self):
        self.j = analyze("warfarin", "aspirin").json()

    def test_labels_are_valid(self):
        self.assertIn(self.j["interaction_type"], DDI_CLASSES)
        self.assertIn(self.j["severity_label"], SEVERITY_CLASSES)

    def test_probabilities_sum_to_one(self):
        for head in ("interaction", "severity"):
            total = sum(self.j["confidence"][head].values())
            self.assertAlmostEqual(total, 1.0, delta=1e-3, msg=head)

    def test_probabilities_cover_every_class(self):
        self.assertEqual(set(self.j["confidence"]["interaction"]), DDI_CLASSES)
        self.assertEqual(set(self.j["confidence"]["severity"]), SEVERITY_CLASSES)

    def test_required_fields_present(self):
        for key in ("inference_text", "interaction_type", "severity_label", "severity_source",
                    "evidence_text", "plain_guidance", "kg_context", "modality_coverage",
                    "confidence"):
            self.assertIn(key, self.j)

    def test_same_request_gives_same_answer(self):
        again = analyze("warfarin", "aspirin").json()
        self.assertEqual(self.j["interaction_type"], again["interaction_type"])
        self.assertEqual(self.j["severity_label"], again["severity_label"])
        self.assertEqual(self.j["confidence"], again["confidence"])

    def test_drug_name_case_does_not_matter_for_lookup(self):
        upper = analyze("WARFARIN", "ASPIRIN").json()
        self.assertEqual(upper["kg_context"]["drug_a_in_graph"], True)
        self.assertEqual(upper["kg_context"]["drug_b_in_graph"], True)


class InputValidationTests(unittest.TestCase):
    def test_empty_first_drug_is_rejected(self):
        self.assertEqual(analyze("", "aspirin").status_code, 400)

    def test_empty_second_drug_is_rejected(self):
        self.assertEqual(analyze("warfarin", "   ").status_code, 400)

    def test_missing_field_is_rejected(self):
        r = client.post("/api/analyze", json={"drug_a": "warfarin"})
        self.assertEqual(r.status_code, 422)


class ServingRuleTests(unittest.TestCase):
    """The rules applied after the model's prediction."""

    def test_known_pair_keeps_model_prediction_and_shows_drugbank_evidence(self):
        j = analyze("warfarin", "aspirin").json()
        self.assertTrue(j["kg_context"]["drug_a_in_graph"])
        self.assertTrue(j["kg_context"]["drug_b_in_graph"])
        self.assertIsNotNone(j["kg_context"]["known_interaction"])
        self.assertEqual(j["severity_source"], "model")
        self.assertTrue(j["evidence_text"])

    def test_names_only_pair_without_drugbank_edge_reports_no_interaction(self):
        j = analyze("metformin", "acetaminophen").json()
        self.assertIsNone(j["kg_context"]["known_interaction"])
        self.assertEqual(j["severity_label"], "safe")
        self.assertEqual(j["severity_source"], "kg_no_edge")
        self.assertIn("not proof of safety", j["plain_guidance"].lower())

    def test_unknown_names_are_flagged_as_not_in_graph(self):
        j = analyze("zzqxv", "blorptan").json()
        self.assertFalse(j["kg_context"]["drug_a_in_graph"])
        self.assertFalse(j["kg_context"]["drug_b_in_graph"])
        self.assertFalse(j["modality_coverage"]["zzqxv"]["kg_embedding"])
        self.assertFalse(j["modality_coverage"]["blorptan"]["kg_embedding"])

    def test_unknown_names_never_get_a_high_severity(self):
        j = analyze("zzqxv", "blorptan").json()
        self.assertLessEqual(RANK[j["severity_label"]], RANK["caution"])

    def test_one_unknown_name_is_still_capped(self):
        j = analyze("warfarin", "blorptan").json()
        self.assertFalse(j["kg_context"]["drug_b_in_graph"])
        self.assertLessEqual(RANK[j["severity_label"]], RANK["caution"])

    def test_user_sentence_is_never_overridden_by_the_rule(self):
        text = "Metformin and acetaminophen were given together in this study."
        j = analyze("metformin", "acetaminophen", text=text).json()
        self.assertEqual(j["inference_text"], text)
        self.assertNotIn(j["severity_source"], ("kg_no_edge", "kg_data_unavailable"))
        self.assertEqual(j["interaction_source"], "model")


class TraceTests(unittest.TestCase):
    def test_trace_is_returned_only_when_requested(self):
        self.assertIsNone(analyze("warfarin", "aspirin").json().get("trace"))
        t = analyze("warfarin", "aspirin", trace=True).json()["trace"]
        for key in ("tokenization_ms", "forward_ner_severity_ms", "forward_interaction_ms",
                    "postprocess_ms", "total_ms"):
            self.assertIn(key, t)
        self.assertTrue(t["dual_forward"])

    def test_inference_is_fast_enough_on_cpu(self):
        t = analyze("warfarin", "aspirin", trace=True).json()["trace"]
        self.assertLess(t["total_ms"], 2000)


class KnowledgeGraphEndpointTests(unittest.TestCase):
    def test_subgraph_for_a_known_pair(self):
        r = client.get("/api/kg/subgraph", params={"drug_a": "warfarin", "drug_b": "aspirin"})
        self.assertEqual(r.status_code, 200)
        self.assertGreater(r.json()["node_count"], 0)

    def test_subgraph_requires_both_names(self):
        r = client.get("/api/kg/subgraph", params={"drug_a": "warfarin", "drug_b": " "})
        self.assertEqual(r.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
