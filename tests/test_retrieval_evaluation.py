"""Boundary checks for evaluation math and source/index integrity, without models."""

import unittest

from data.scripts.evaluate_retrieval import (
    macro_scores,
    score_at_k,
    validate_index_documents,
)


class ScoreAtKTests(unittest.TestCase):
    def test_partial_recall_uses_all_gold_and_fixed_k(self):
        actual = score_at_k(
            ["gold_a", "other_a", "other_b", "other_c", "other_d"],
            ["gold_a", "gold_b"],
            5,
        )
        self.assertEqual(actual, {"recall@5": 0.5, "precision@5": 0.2})

    def test_one_gold_can_have_full_recall_and_low_precision(self):
        # Precision's denominator stays K even when fewer than K IDs are returned.
        self.assertEqual(
            score_at_k(["gold"], ["gold"], 5),
            {"recall@5": 1.0, "precision@5": 0.2},
        )
        self.assertEqual(
            score_at_k(["gold"], ["gold"], 8),
            {"recall@8": 1.0, "precision@8": 0.125},
        )

    def test_failed_query_with_empty_retrieval_scores_zero(self):
        self.assertEqual(
            {
                **score_at_k([], ["gold_a", "gold_b"], 5),
                **score_at_k([], ["gold_a", "gold_b"], 8),
            },
            {
                "recall@5": 0.0,
                "precision@5": 0.0,
                "recall@8": 0.0,
                "precision@8": 0.0,
            },
        )

    def test_gold_at_rank_eight_does_not_count_in_top_five(self):
        retrieved = ["a", "b", "c", "d", "e", "f", "g", "gold"]
        self.assertEqual(
            score_at_k(retrieved, ["gold"], 5),
            {"recall@5": 0.0, "precision@5": 0.0},
        )
        self.assertEqual(
            score_at_k(retrieved, ["gold"], 8),
            {"recall@8": 1.0, "precision@8": 0.125},
        )

    def test_duplicate_retrieval_ids_are_rejected_even_beyond_k(self):
        with self.assertRaises(ValueError):
            score_at_k(["gold", "a", "b", "c", "d", "gold"], ["gold"], 5)

    def test_invalid_k_or_no_gold_is_rejected(self):
        for gold, k in ((["gold"], 0), (["gold"], -1), ([], 5)):
            with self.subTest(gold=gold, k=k), self.assertRaises(ValueError):
                score_at_k([], gold, k)


class MacroScoresTests(unittest.TestCase):
    def test_failed_query_stays_in_all_four_macro_denominators(self):
        rows = [
            {
                "error": None,
                "metrics": {
                    "recall@5": 0.5,
                    "precision@5": 0.2,
                    "recall@8": 1.0,
                    "precision@8": 0.25,
                },
            },
            {
                "error": "RuntimeError: retrieval failed",
                "metrics": {
                    "recall@5": 0.0,
                    "precision@5": 0.0,
                    "recall@8": 0.0,
                    "precision@8": 0.0,
                },
            },
        ]
        self.assertEqual(
            macro_scores(rows),
            {
                "recall@5": 0.25,
                "precision@5": 0.1,
                "recall@8": 0.5,
                "precision@8": 0.125,
            },
        )

    def test_empty_evaluation_is_rejected(self):
        with self.assertRaises(ValueError):
            macro_scores([])


class IndexDocumentValidationTests(unittest.TestCase):
    def setUp(self):
        self.source = [
            {
                "chunk_id": "product_a_faq_0",
                "product_id": "product_a",
                "type": "faq",
                "content": "How long can it be stored? Six months after opening.",
            },
            {
                "chunk_id": "product_b_review_0",
                "product_id": "product_b",
                "type": "review",
                "content": "I found the bottle too heavy to pour comfortably.",
            },
        ]
        self.stored = {
            "ids": ["product_a_faq_0", "product_b_review_0"],
            "documents": [
                "How long can it be stored? Six months after opening.",
                "I found the bottle too heavy to pour comfortably.",
            ],
            "metadatas": [
                {"product_id": "product_a", "type": "faq"},
                {"product_id": "product_b", "type": "review"},
            ],
        }

    def test_unmodified_source_documents_pass(self):
        self.assertIsNone(validate_index_documents(self.stored, self.source))

    def test_product_name_prefix_cannot_pass_as_raw_content_baseline(self):
        self.stored["documents"][0] = "Product A " + self.stored["documents"][0]
        with self.assertRaises(ValueError):
            validate_index_documents(self.stored, self.source)

    def test_missing_source_id_is_rejected(self):
        for field in ("ids", "documents", "metadatas"):
            self.stored[field].pop()
        with self.assertRaises(ValueError):
            validate_index_documents(self.stored, self.source)

    def test_replacing_an_id_is_rejected_even_when_counts_match(self):
        self.stored["ids"][1] = "unknown_review_0"
        with self.assertRaises(ValueError):
            validate_index_documents(self.stored, self.source)

    def test_wrong_product_ownership_is_rejected(self):
        self.stored["metadatas"][0]["product_id"] = "product_b"
        with self.assertRaises(ValueError):
            validate_index_documents(self.stored, self.source)

    def test_wrong_evidence_type_is_rejected(self):
        self.stored["metadatas"][0]["type"] = "review"
        with self.assertRaises(ValueError):
            validate_index_documents(self.stored, self.source)

    def test_complete_ids_with_truncated_parallel_arrays_are_rejected(self):
        # An ID-only check plus zip() would silently skip the unchecked tail.
        for field in ("documents", "metadatas"):
            with self.subTest(field=field):
                truncated = dict(self.stored)
                truncated[field] = self.stored[field][:-1]
                with self.assertRaises(ValueError):
                    validate_index_documents(truncated, self.source)


if __name__ == "__main__":
    unittest.main()
