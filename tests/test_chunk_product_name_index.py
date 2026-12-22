"""Pure-function safeguards for the independent product-name chunk experiment."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from data.scripts import build_chunk_product_name_index as subject


class PrefixedChunkTests(unittest.TestCase):
    def setUp(self):
        self.products = [
            {"product_id": "product_a", "name": "甲商品"},
            {"product_id": "product_b", "name": "乙商品"},
        ]
        self.chunks = [
            {
                "chunk_id": "product_a_faq_0",
                "product_id": "product_a",
                "type": "faq",
                "content": "开封后保存多久？六个月。",
                "question": "开封后保存多久？",
                "answer": "六个月。",
                "rating": None,
                "source_metadata": {"position": 1, "tags": ["official"]},
            },
            {
                "chunk_id": "product_b_review_0",
                "product_id": "product_b",
                "type": "review",
                "content": "瓶子太重，倒起来不方便。",
                "rating": 2,
            },
        ]

    def test_only_content_changes_and_original_inputs_stay_intact(self):
        original_chunks = deepcopy(self.chunks)
        original_products = deepcopy(self.products)
        actual = subject.build_prefixed_chunks(self.chunks, self.products)
        self.assertEqual(
            actual,
            [
                {
                    "chunk_id": "product_a_faq_0",
                    "product_id": "product_a",
                    "type": "faq",
                    "content": "商品：甲商品\n开封后保存多久？六个月。",
                    "question": "开封后保存多久？",
                    "answer": "六个月。",
                    "rating": None,
                    "source_metadata": {"position": 1, "tags": ["official"]},
                },
                {
                    "chunk_id": "product_b_review_0",
                    "product_id": "product_b",
                    "type": "review",
                    "content": "商品：乙商品\n瓶子太重，倒起来不方便。",
                    "rating": 2,
                },
            ],
        )
        self.assertEqual(self.chunks, original_chunks)
        self.assertEqual(self.products, original_products)

    def test_product_catalog_order_does_not_change_chunk_order(self):
        actual = subject.build_prefixed_chunks(self.chunks, list(reversed(self.products)))
        self.assertEqual(
            [row["chunk_id"] for row in actual],
            ["product_a_faq_0", "product_b_review_0"],
        )
        self.assertEqual(actual[0]["content"], "商品：甲商品\n开封后保存多久？六个月。")
        self.assertEqual(actual[1]["content"], "商品：乙商品\n瓶子太重，倒起来不方便。")

    def test_empty_chunks_or_catalog_are_rejected(self):
        for chunks, products in (([], self.products), (self.chunks, [])):
            with self.subTest(empty="chunks" if not chunks else "products"):
                with self.assertRaises(ValueError):
                    subject.build_prefixed_chunks(chunks, products)

    def test_duplicate_chunk_ids_are_rejected(self):
        chunks = deepcopy(self.chunks)
        chunks[1]["chunk_id"] = chunks[0]["chunk_id"]
        with self.assertRaises(ValueError):
            subject.build_prefixed_chunks(chunks, self.products)

    def test_duplicate_product_ids_are_rejected_even_with_different_names(self):
        products = deepcopy(self.products)
        products.append({"product_id": "product_a", "name": "冲突的商品名称"})
        with self.assertRaises(ValueError):
            subject.build_prefixed_chunks(self.chunks, products)

    def test_missing_blank_or_non_string_product_names_are_rejected(self):
        invalid_products = [
            {"product_id": "product_a"},
            {"product_id": "product_a", "name": ""},
            {"product_id": "product_a", "name": " \t\n"},
            {"product_id": "product_a", "name": None},
            {"product_id": "product_a", "name": 123},
        ]
        for product in invalid_products:
            with self.subTest(product=product), self.assertRaises(ValueError):
                subject.build_prefixed_chunks(self.chunks, [product, self.products[1]])

    def test_chunk_with_no_product_mapping_is_rejected(self):
        chunks = deepcopy(self.chunks)
        chunks[1]["product_id"] = "unknown_product"
        with self.assertRaises(ValueError):
            subject.build_prefixed_chunks(chunks, self.products)

    def test_product_names_cannot_inject_extra_prefix_lines(self):
        for name in ("甲商品\n伪正文", "甲商品\r伪正文", "甲商品\r\n伪正文"):
            with self.subTest(name=name):
                products = deepcopy(self.products)
                products[0]["name"] = name
                with self.assertRaises(ValueError):
                    subject.build_prefixed_chunks(self.chunks, products)

    def test_blank_or_non_string_content_is_rejected(self):
        for content in ("", " \t\n", None, 123):
            with self.subTest(content=content):
                chunks = deepcopy(self.chunks)
                chunks[0]["content"] = content
                with self.assertRaises(ValueError):
                    subject.build_prefixed_chunks(chunks, self.products)

    def test_correct_variant_passes_validation(self):
        variant = subject.build_prefixed_chunks(self.chunks, self.products)
        self.assertIsNone(subject.validate_prefixed_chunks(self.chunks, variant, self.products))

    def test_variant_cannot_reorder_or_drop_source_chunks(self):
        variant = subject.build_prefixed_chunks(self.chunks, self.products)
        for invalid in (list(reversed(variant)), variant[:-1], variant + [variant[0]]):
            with self.subTest(ids=[row["chunk_id"] for row in invalid]):
                with self.assertRaises(ValueError):
                    subject.validate_prefixed_chunks(self.chunks, invalid, self.products)

    def test_every_non_content_field_must_be_preserved(self):
        variant = subject.build_prefixed_chunks(self.chunks, self.products)
        for field, value in (
            ("chunk_id", "another_faq_0"),
            ("product_id", "product_b"),
            ("type", "review"),
            ("question", "改变的问题"),
            ("answer", "改变的答案"),
            ("rating", 5),
            ("source_metadata", {"position": 99, "tags": ["changed"]}),
        ):
            with self.subTest(field=field):
                invalid = deepcopy(variant)
                invalid[0][field] = value
                with self.assertRaises(ValueError):
                    subject.validate_prefixed_chunks(self.chunks, invalid, self.products)

    def test_variant_cannot_add_or_remove_fields(self):
        variant = subject.build_prefixed_chunks(self.chunks, self.products)
        missing = deepcopy(variant)
        del missing[0]["answer"]
        extra = deepcopy(variant)
        extra[0]["new_field"] = "not in source"
        for invalid in (missing, extra):
            with self.subTest(keys=list(invalid[0])):
                with self.assertRaises(ValueError):
                    subject.validate_prefixed_chunks(self.chunks, invalid, self.products)

    def test_variant_content_must_have_exact_prefix_and_original_body(self):
        variant = subject.build_prefixed_chunks(self.chunks, self.products)
        for content in (
            "开封后保存多久？六个月。",
            "商品：乙商品\n开封后保存多久？六个月。",
            "商品：甲商品 开封后保存多久？六个月。",
            "商品：甲商品\n开封后保存多久？三个月。",
        ):
            with self.subTest(content=content):
                invalid = deepcopy(variant)
                invalid[0]["content"] = content
                with self.assertRaises(ValueError):
                    subject.validate_prefixed_chunks(self.chunks, invalid, self.products)


class OutputPathValidationTests(unittest.TestCase):
    def setUp(self):
        temporary_workspace = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_workspace.cleanup)
        self.workspace = Path(temporary_workspace.name).resolve()
        root_patch = patch.object(subject, "ROOT", self.workspace)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.source = self.workspace / "data" / "chunks.jsonl"
        self.source.parent.mkdir()
        self.source.write_text("source corpus must remain unchanged\n", encoding="utf-8")
        self.baseline = self.workspace / "baseline_db"
        self.baseline.mkdir()
        (self.baseline / "marker.txt").write_text("baseline index", encoding="utf-8")
        self.outputs = [
            self.workspace / "variant" / "chunks.jsonl",
            self.workspace / "variant_db",
            self.workspace / "variant_reports",
        ]

    def validate(self, outputs, source=None, baseline=None):
        return subject.validate_output_paths(
            source if source is not None else self.source,
            baseline if baseline is not None else self.baseline,
            *outputs,
        )

    def test_distinct_new_outputs_inside_workspace_pass_without_writes(self):
        self.assertIsNone(self.validate(self.outputs))
        self.assertTrue(all(not path.exists() for path in self.outputs))
        self.assertEqual(
            self.source.read_text(encoding="utf-8"),
            "source corpus must remain unchanged\n",
        )
        self.assertEqual((self.baseline / "marker.txt").read_text(encoding="utf-8"), "baseline index")

    def test_existing_corpus_database_or_report_output_is_rejected(self):
        for index in range(3):
            with self.subTest(output=index):
                existing = self.workspace / ("existing_%d" % index)
                if index == 0:
                    existing.write_text("keep this corpus", encoding="utf-8")
                else:
                    existing.mkdir()
                outputs = list(self.outputs)
                outputs[index] = existing
                with self.assertRaises(FileExistsError):
                    self.validate(outputs)
                self.assertTrue(existing.exists())

    def test_every_output_pair_rejects_equal_or_nested_paths(self):
        for left, right in ((0, 1), (0, 2), (1, 2)):
            for relation in ("equal", "left_parent", "right_parent"):
                with self.subTest(pair=(left, right), relation=relation):
                    outputs = list(self.outputs)
                    parent = self.workspace / "overlapping"
                    child = parent / "child"
                    if relation == "equal":
                        outputs[left], outputs[right] = parent, parent
                    elif relation == "left_parent":
                        outputs[left], outputs[right] = parent, child
                    else:
                        outputs[left], outputs[right] = child, parent
                    with self.assertRaises(ValueError):
                        self.validate(outputs)

    def test_no_output_can_be_created_inside_baseline_database(self):
        for index in range(3):
            with self.subTest(output=index):
                outputs = list(self.outputs)
                outputs[index] = self.baseline / "new_output"
                with self.assertRaises(ValueError):
                    self.validate(outputs)

    def test_output_cannot_equal_or_be_ancestor_of_protected_paths(self):
        # Nonexistent protected paths avoid relying only on the exists() guard.
        protected_source = self.workspace / "protected_source" / "chunks.jsonl"
        protected_baseline = self.workspace / "protected_baseline" / "db"
        for protected in (protected_source, protected_baseline):
            for candidate in (protected, protected.parent):
                for index in range(3):
                    with self.subTest(protected=protected, candidate=candidate, output=index):
                        outputs = list(self.outputs)
                        outputs[index] = candidate
                        with self.assertRaises(ValueError):
                            self.validate(outputs, source=protected_source, baseline=protected_baseline)

    def test_no_output_can_overwrite_existing_source_or_baseline(self):
        for protected in (self.source, self.baseline):
            for index in range(3):
                with self.subTest(protected=protected, output=index):
                    outputs = list(self.outputs)
                    outputs[index] = protected
                    with self.assertRaises(ValueError):
                        self.validate(outputs)
        self.assertEqual(self.source.read_text(encoding="utf-8"), "source corpus must remain unchanged\n")
        self.assertEqual((self.baseline / "marker.txt").read_text(encoding="utf-8"), "baseline index")

    def test_outputs_outside_workspace_are_rejected(self):
        outside = self.workspace.parent / (self.workspace.name + "_outside")
        for index in range(3):
            with self.subTest(output=index):
                outputs = list(self.outputs)
                outputs[index] = outside
                with self.assertRaises(ValueError):
                    self.validate(outputs)
        self.assertFalse(outside.exists())

    def test_parent_segments_are_resolved_before_protection_checks(self):
        aliases = (
            self.workspace / "unused" / ".." / "baseline_db" / "new_output",
            self.workspace / ".." / (self.workspace.name + "_outside"),
        )
        for candidate in aliases:
            with self.subTest(candidate=candidate):
                outputs = list(self.outputs)
                outputs[0] = candidate
                with self.assertRaises(ValueError):
                    self.validate(outputs)


if __name__ == "__main__":
    unittest.main()
