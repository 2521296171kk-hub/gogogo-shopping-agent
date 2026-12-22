"""Check A/B experiment comparability without importing model or database clients."""

from copy import deepcopy
import unittest

from data.scripts import evaluate_retrieval as subject


def baseline_conditions():
    return {
        "db_path": "workspace/index_a",
        "collection": "chunks",
        "collection_count": 892,
        "collection_metadata": {"embedding_model": "same-model", "schema": "sku_v1"},
        "embedding_model": "same-model",
        "embedding_max_tokens": 512,
        "query_preprocessing": "none",
        "where": None,
        "n_results": 8,
        "rerank": False,
        "retrieval_result_cache": False,
        "query_embedding_cache": False,
        "remote_llm_calls": 0,
        "chunk_product_name_prefix": False,
    }


class ComparisonConditionTests(unittest.TestCase):
    def setUp(self):
        self.a = baseline_conditions()
        self.b = deepcopy(self.a)
        self.b["db_path"] = "workspace/index_b"
        self.b["chunk_product_name_prefix"] = True

    def test_only_database_path_and_product_name_prefix_may_differ(self):
        original = deepcopy((self.a, self.b))
        self.assertIsNone(subject.validate_comparison_conditions(self.a, self.b))
        self.assertEqual((self.a, self.b), original)

    def test_different_embedding_model_is_rejected(self):
        self.b["embedding_model"] = "different-model"
        with self.assertRaises(ValueError):
            subject.validate_comparison_conditions(self.a, self.b)

    def test_different_embedding_input_limit_is_rejected(self):
        self.b["embedding_max_tokens"] = 256
        with self.assertRaises(ValueError):
            subject.validate_comparison_conditions(self.a, self.b)

    def test_collection_name_count_and_metadata_cannot_change(self):
        for field, value in (
            ("collection", "products"),
            ("collection_count", 891),
            ("collection_metadata", {"embedding_model": "same-model", "schema": "new"}),
        ):
            with self.subTest(field=field):
                changed = deepcopy(self.b)
                changed[field] = value
                with self.assertRaises(ValueError):
                    subject.validate_comparison_conditions(self.a, changed)

    def test_hidden_product_type_or_category_filters_are_rejected(self):
        for where in (
            {"product_id": "gold_product"},
            {"type": "faq"},
            {"category": "beauty"},
        ):
            with self.subTest(where=where):
                changed = deepcopy(self.b)
                changed["where"] = where
                with self.assertRaises(ValueError):
                    subject.validate_comparison_conditions(self.a, changed)

    def test_query_rewriting_or_alias_expansion_is_rejected(self):
        for preprocessing in ("llm_rewrite", "alias_expansion"):
            with self.subTest(preprocessing=preprocessing):
                changed = deepcopy(self.b)
                changed["query_preprocessing"] = preprocessing
                with self.assertRaises(ValueError):
                    subject.validate_comparison_conditions(self.a, changed)

    def test_hidden_top_k_change_is_rejected(self):
        for n_results in (5, 20):
            with self.subTest(n_results=n_results):
                changed = deepcopy(self.b)
                changed["n_results"] = n_results
                with self.assertRaises(ValueError):
                    subject.validate_comparison_conditions(self.a, changed)

    def test_rerank_caches_and_remote_llm_calls_cannot_be_enabled(self):
        for field, value in (
            ("rerank", True),
            ("retrieval_result_cache", True),
            ("query_embedding_cache", True),
            ("remote_llm_calls", 1),
        ):
            with self.subTest(field=field):
                changed = deepcopy(self.b)
                changed[field] = value
                with self.assertRaises(ValueError):
                    subject.validate_comparison_conditions(self.a, changed)

    def test_missing_where_is_not_equivalent_to_explicit_no_filter(self):
        del self.b["where"]
        with self.assertRaises(ValueError):
            subject.validate_comparison_conditions(self.a, self.b)

    def test_both_missing_required_condition_is_not_proof_of_equality(self):
        del self.a["n_results"]
        del self.b["n_results"]
        with self.assertRaises(ValueError):
            subject.validate_comparison_conditions(self.a, self.b)


class VariantManifestTests(unittest.TestCase):
    def setUp(self):
        self.dataset = {
            "dataset_version": "recall30_v1",
            "evaluation_sha256": {
                "questions.jsonl": "questions-sha",
                "qrels.json": "qrels-sha",
            },
            "source_sha256": {
                "products.jsonl": "products-sha",
                "chunks.jsonl": "chunks-sha",
            },
        }
        self.baseline = {
            "conditions": baseline_conditions(),
            "dataset_version": "recall30_v1",
            "dataset_sha256": deepcopy(self.dataset["evaluation_sha256"]),
            "source_sha256": deepcopy(self.dataset["source_sha256"]),
            "versions": {
                "chromadb": "chroma-version-a",
                "sentence-transformers": "sentence-transformers-version-a",
                "transformers": "transformers-version-a",
                "torch": "torch-version-a",
                "numpy": "numpy-version-a",
            },
        }
        self.variant = {
            "schema_version": "chunk_product_name_v1",
            "collection": "chunks",
            "chunks": 892,
            "dataset_version": "recall30_v1",
            "dataset_sha256": deepcopy(self.dataset["evaluation_sha256"]),
            "source_sha256": deepcopy(self.dataset["source_sha256"]),
            "embedding_model": "same-model",
            "embedding_max_tokens": 512,
            "versions": deepcopy(self.baseline["versions"]),
        }

    def validate(self):
        return subject.validate_variant_manifest(self.variant, self.baseline, self.dataset)

    def test_matching_variant_manifest_passes_without_mutating_inputs(self):
        original = deepcopy((self.variant, self.baseline, self.dataset))
        self.assertIsNone(self.validate())
        self.assertEqual((self.variant, self.baseline, self.dataset), original)

    def test_baseline_sku_schema_cannot_impersonate_product_name_variant(self):
        self.variant["schema_version"] = "sku_v1"
        with self.assertRaises(ValueError):
            self.validate()

    def test_wrong_collection_or_chunk_count_is_rejected(self):
        for field, value in (("collection", "products"), ("chunks", 891)):
            with self.subTest(field=field):
                changed = deepcopy(self.variant)
                changed[field] = value
                with self.assertRaises(ValueError):
                    subject.validate_variant_manifest(changed, self.baseline, self.dataset)

    def test_dataset_version_must_match_variant_baseline_and_current_dataset(self):
        for side in ("variant", "baseline", "dataset"):
            with self.subTest(side=side):
                variant, baseline, dataset = deepcopy((self.variant, self.baseline, self.dataset))
                {"variant": variant, "baseline": baseline, "dataset": dataset}[side]["dataset_version"] = "recall30_v2"
                with self.assertRaises(ValueError):
                    subject.validate_variant_manifest(variant, baseline, dataset)

    def test_questions_and_qrels_hashes_must_match_all_three_records(self):
        for filename in ("questions.jsonl", "qrels.json"):
            for side in ("variant", "baseline", "dataset"):
                with self.subTest(filename=filename, side=side):
                    variant, baseline, dataset = deepcopy((self.variant, self.baseline, self.dataset))
                    record = {"variant": variant, "baseline": baseline, "dataset": dataset}[side]
                    field = "evaluation_sha256" if side == "dataset" else "dataset_sha256"
                    record[field][filename] = "changed-sha"
                    with self.assertRaises(ValueError):
                        subject.validate_variant_manifest(variant, baseline, dataset)

    def test_product_and_chunk_source_hashes_must_match_all_three_records(self):
        for filename in ("products.jsonl", "chunks.jsonl"):
            for side in ("variant", "baseline", "dataset"):
                with self.subTest(filename=filename, side=side):
                    variant, baseline, dataset = deepcopy((self.variant, self.baseline, self.dataset))
                    {"variant": variant, "baseline": baseline, "dataset": dataset}[side]["source_sha256"][filename] = "changed-sha"
                    with self.assertRaises(ValueError):
                        subject.validate_variant_manifest(variant, baseline, dataset)

    def test_different_variant_embedding_model_is_rejected(self):
        self.variant["embedding_model"] = "different-model"
        with self.assertRaises(ValueError):
            self.validate()

    def test_variant_input_limit_must_match_baseline(self):
        self.variant["embedding_max_tokens"] = 256
        with self.assertRaises(ValueError):
            self.validate()

    def test_equal_but_non_512_input_limits_are_still_rejected(self):
        self.variant["embedding_max_tokens"] = 256
        self.baseline["conditions"]["embedding_max_tokens"] = 256
        with self.assertRaises(ValueError):
            self.validate()

    def test_dependency_versions_cannot_change_or_disappear(self):
        for package in ("chromadb", "sentence-transformers", "transformers", "torch", "numpy"):
            for mutation in ("changed", "missing"):
                with self.subTest(package=package, mutation=mutation):
                    variant = deepcopy(self.variant)
                    if mutation == "changed":
                        variant["versions"][package] = "different-version"
                    else:
                        del variant["versions"][package]
                    with self.assertRaises(ValueError):
                        subject.validate_variant_manifest(variant, self.baseline, self.dataset)

    def test_missing_variant_fields_are_rejected(self):
        for field in (
            "schema_version", "collection", "chunks", "dataset_version",
            "dataset_sha256", "source_sha256", "embedding_model",
            "embedding_max_tokens", "versions",
        ):
            with self.subTest(field=field):
                variant = deepcopy(self.variant)
                del variant[field]
                with self.assertRaises(ValueError):
                    subject.validate_variant_manifest(variant, self.baseline, self.dataset)


if __name__ == "__main__":
    unittest.main()
