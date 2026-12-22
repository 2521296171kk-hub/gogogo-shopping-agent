"""商品基线的标注粒度与独立评分边界，不加载模型。"""

from copy import deepcopy
import unittest

from data.scripts.evaluate_product_retrieval import (
    aggregate, derive_questions, stage_scores, validate_products, verify_scores,
)


class ProductBaselineTests(unittest.TestCase):
    def setUp(self):
        self.products = [{"product_id": "p1", "name": "Product 1", "brand": "Brand", "category": "Category",
            "sub_category": "Sub", "price_min": 10, "price_max": 20, "search_text": "Product 1 text"}]
        self.chunks = [{"chunk_id": "c1", "product_id": "p1"}]
        self.questions = [{"query_id": "q1", "query": "Question", "category": "Category", "query_style": "product_name",
            "question_type": "faq", "target_product_ids": ["p1"], "relevant_chunk_ids": ["c1"]}]

    def test_derive_entity_labels_without_rewriting_question_or_source(self):
        before = deepcopy(self.questions)
        result = derive_questions(self.questions, self.products, self.chunks)
        self.assertEqual(result[0]["relevant_product_ids"], ["p1"])
        self.assertEqual(result[0]["query"], self.questions[0]["query"])
        self.assertEqual(self.questions, before)
        self.assertNotIn("relevant_chunk_ids", result[0])

    def test_wrong_evidence_product_is_rejected(self):
        self.chunks[0]["product_id"] = "other"
        with self.assertRaises(ValueError):
            derive_questions(self.questions, self.products, self.chunks)

    def test_duplicate_target_or_query_and_missing_product_are_rejected(self):
        for targets, duplicate in ((["p1", "p1"], False), (["missing"], False), ([], False), (["p1"], True)):
            with self.subTest(targets=targets, duplicate=duplicate), self.assertRaises(ValueError):
                questions = deepcopy(self.questions)
                questions[0]["target_product_ids"] = targets
                derive_questions(questions * (2 if duplicate else 1), self.products, self.chunks)

    def test_short_results_keep_fixed_precision_denominator(self):
        self.assertEqual(stage_scores(["p1"], ["p1"], "reranked"),
            {"recall@3": 1.0, "precision@3": 1 / 3, "recall@5": 1.0, "precision@5": 0.2})

    def test_two_targets_one_hit_uses_product_gold_count(self):
        self.assertEqual(stage_scores(["p1"], ["p1", "p2"], "dense"),
            {"recall@10": 0.5, "precision@10": 0.1})

    def test_duplicate_candidate_is_rejected(self):
        with self.assertRaises(ValueError):
            stage_scores(["p1", "p1"], ["p1"], "dense")

    def test_failed_query_stays_in_macro_mean_and_fraction_verification(self):
        rows = []
        for qid, ids in (("q1", ["p1"]), ("q2", [])):
            stages = {s: [{"id": pid} for pid in ids] for s in ("dense", "after_category_filter", "reranked")}
            rows.append({"query_id": qid, "stages": stages,
                "metrics": {s: stage_scores(ids, ["p1"], s) for s in stages}})
        metrics = aggregate(rows)
        self.assertEqual(metrics["reranked"]["recall@5"], 0.5)
        self.assertEqual(metrics["reranked"]["precision@5"], 0.1)
        self.assertTrue(verify_scores(rows, {"q1": {"p1": 1}, "q2": {"p1": 1}}, metrics)["matches_independent_calculation"])
        rows[0]["metrics"]["dense"]["recall@10"] = 0
        with self.assertRaises(ValueError):
            verify_scores(rows, {"q1": {"p1": 1}, "q2": {"p1": 1}}, metrics)

    def test_product_index_identity_text_and_metadata_must_match(self):
        stored = {"ids": ["p1"], "documents": ["Product 1 text"],
                  "metadatas": [{k: v for k, v in self.products[0].items() if k not in ("product_id", "search_text")}]}
        self.assertIsNone(validate_products(stored, self.products))
        for field, value in (("ids", ["other"]), ("documents", ["changed"]), ("metadatas", [])):
            changed = deepcopy(stored)
            changed[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_products(changed, self.products)
        stored["metadatas"][0]["name"] = "Another product"
        with self.assertRaises(ValueError):
            validate_products(stored, self.products)


if __name__ == "__main__":
    unittest.main()
