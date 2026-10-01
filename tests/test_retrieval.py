"""Regression checks for retrieval ranking and metric definitions."""

import importlib.util
from pathlib import Path
import unittest
from contextlib import redirect_stdout
from io import StringIO


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("demo", ROOT / "examples/retrieval_baseline/demo.py")
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.documents = [
            {"id": "a", "title": "", "text": "alpha", "source": "a.md"},
            {"id": "b", "title": "", "text": "beta", "source": "b.md"},
        ]

    def test_matching_evidence_keeps_source(self):
        hits = demo.retrieve("alpha", self.documents, 1)
        self.assertEqual([hit["id"] for hit in hits], ["a"])
        self.assertEqual(hits[0]["source"], "a.md")

    def test_unknown_query_and_empty_corpus(self):
        self.assertEqual(demo.retrieve("gamma", self.documents), [])
        self.assertEqual(demo.retrieve("alpha", []), [])

    def test_recall_and_mrr_have_different_denominators(self):
        cases = [{"query": "alpha", "relevant_ids": ["a", "b"]},
                 {"query": "gamma", "relevant_ids": []}]
        with redirect_stdout(StringIO()):
            report = demo.evaluate(cases, self.documents, 1)
        self.assertEqual(report["macro_recall_at_k"], 0.5)
        self.assertEqual(report["mrr_at_k"], 1.0)
        self.assertEqual(report["unanswerable_empty_rate"], 1.0)

    def test_irrelevant_overlap_is_not_rejection(self):
        with redirect_stdout(StringIO()):
            report = demo.evaluate([{"query": "alpha gamma", "relevant_ids": []}], self.documents, 1)
        self.assertEqual(report["unanswerable_empty_rate"], 0.0)

    def test_first_relevant_result_at_rank_two(self):
        with redirect_stdout(StringIO()):
            report = demo.evaluate([{"query": "alpha beta", "relevant_ids": ["b"]}], self.documents, 2)
        self.assertEqual(report["macro_recall_at_k"], 1.0)
        self.assertEqual(report["mrr_at_k"], 0.5)

    def test_bundled_labels_reference_existing_documents(self):
        documents = demo.load_jsonl(demo.DATA / "documents.jsonl")
        ids = {doc["id"] for doc in documents}
        self.assertEqual(len(ids), len(documents))
        for case in demo.load_jsonl(demo.DATA / "queries.jsonl"):
            self.assertTrue(set(case["relevant_ids"]).issubset(ids))
        for doc in documents:
            self.assertTrue((ROOT / doc["source"]).is_file())


if __name__ == "__main__":
    unittest.main()
