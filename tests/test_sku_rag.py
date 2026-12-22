"""SKU RAG 回归测试：隔离加载实际函数，不连接模型、Chroma 或 LLM。"""

import ast
from collections import OrderedDict
from copy import deepcopy
from decimal import Decimal, InvalidOperation
import hashlib
import json
from itertools import product as cartesian_product
from pathlib import Path
import pathlib
import re
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
BASELINE = json.loads((ROOT / "tests" / "fixtures" / "sku_rag_baseline.json").read_text(encoding="utf-8"))


def canonical_sha256(value):
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_isolated_settings(environment):
    """执行实际配置代码，仅替换 dotenv 加载及 getenv，禁止读取真实环境。"""
    path = ROOT / "server" / "config" / "settings.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    tree.body = [
        node for node in tree.body
        if not (isinstance(node, ast.ImportFrom) and node.module == "dotenv")
    ]
    load_dotenv = Mock()
    scope = {"__name__": "isolated_settings_test", "__file__": str(path), "load_dotenv": load_dotenv}
    with patch("os.getenv", side_effect=lambda name, default=None: environment.get(name, default)):
        exec(compile(tree, str(path), "exec"), scope)
    load_dotenv.assert_called_once_with()
    return scope


def load_functions(path, names, namespace=None, constants=()):
    """编译源码中的真实函数；跳过会读取配置或加载外部客户端的顶层代码。"""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    selected = []
    found = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            selected.append(node)
            found.add(node.name)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in constants for target in node.targets
        ):
            selected.append(node)
    missing = set(names) - found
    if missing:
        raise AssertionError(f"Missing functions in {path}: {sorted(missing)}")
    scope = {"__name__": "isolated_sku_rag_test", "__file__": str(path)}
    scope.update(namespace or {})
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(module, str(path), "exec"), scope)
    return scope


def clean_functions(enabled=True):
    path = ROOT / "data" / "scripts" / "clean.py"
    names = ["truncate", "clean_product", "build_spec_summary"]
    return load_functions(path, names, {"RAG_SKU_ENABLED": enabled})


def sku_formatter():
    return load_functions(
        ROOT / "server" / "rag" / "sku.py",
        ["format_sku_details"],
        {"Decimal": Decimal, "InvalidOperation": InvalidOperation},
    )["format_sku_details"]


def example_product():
    return deepcopy(BASELINE["sample_product"])


def context_functions(enabled=True):
    path = ROOT / "server" / "agent" / "orchestrator.py"
    names = ["_build_context", "_build_scenario_context", "generate"]
    names += ["_product_description", "_product_sku_context", "_narrowing_user_content", "_extract_product_ids_from_history"]
    return load_functions(
        path,
        names,
        {
            "RAG_SKU_ACTIVE": enabled,
            "format_sku_details": sku_formatter(),
            "time": time,
            "re": re,
            "logger": Mock(),
            "_extract_exclusions": Mock(return_value=[]),
            "_filter_products": lambda products, exclusions: products,
        },
        constants=["_SKU_CONTEXT_HINT"],
    )


class CleanProductTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = sorted((ROOT / "data" / "raw").glob("*/data/*.json"))
        cls.raw_products = [json.loads(path.read_text(encoding="utf-8")) for path in cls.paths]

    def test_disabled_output_matches_baseline_for_all_100_products(self):
        self.assertEqual(len(self.raw_products), 100)
        self.assertEqual({raw["product_id"] for raw in self.raw_products}, set(BASELINE["legacy_clean"]))
        current = clean_functions(enabled=False)["clean_product"]
        for raw in self.raw_products:
            with self.subTest(product_id=raw["product_id"]):
                products, chunks = current(deepcopy(raw))
                expected = BASELINE["legacy_clean"][raw["product_id"]]
                self.assertEqual(canonical_sha256(products), expected["products_sha256"])
                self.assertEqual(canonical_sha256(chunks), expected["chunks_sha256"])

    def test_enabled_preserves_all_skus_chunks_and_other_fields(self):
        current = clean_functions()["clean_product"]
        disabled = clean_functions(enabled=False)["clean_product"]
        for raw in self.raw_products:
            with self.subTest(product_id=raw["product_id"]):
                before = deepcopy(raw)
                products, chunks = current(raw)
                old_products, _ = disabled(deepcopy(raw))
                expected = BASELINE["legacy_clean"][raw["product_id"]]
                self.assertEqual(raw, before)
                self.assertEqual(canonical_sha256(chunks), expected["chunks_sha256"])
                self.assertEqual(products[0]["skus"], raw.get("skus", []))
                self.assertEqual(products[0]["description"], raw.get("rag_knowledge", {}).get("marketing_description", ""))
                restored = deepcopy(products)
                restored[0].pop("description")
                restored[0].pop("spec_summary")
                restored[0]["search_text"] = old_products[0]["search_text"]
                self.assertEqual(canonical_sha256(restored), expected["products_sha256"])

    def test_price_changes_do_not_change_summary_or_embedding_text(self):
        clean = clean_functions()["clean_product"]
        raw = next(item for item in self.raw_products if item["product_id"] == "p_beauty_001")
        changed = deepcopy(raw)
        for sku in changed["skus"]:
            sku["price"] += 123.45
        product = clean(deepcopy(raw))[0][0]
        updated = clean(changed)[0][0]
        self.assertEqual(updated["spec_summary"], product["spec_summary"])
        self.assertEqual(updated["search_text"], product["search_text"])
        self.assertNotEqual(updated["price_min"], product["price_min"])
        self.assertNotEqual(updated["skus"], product["skus"])

    def test_real_combinations_are_deduplicated_without_crossing_attributes(self):
        summarize = clean_functions()["build_spec_summary"]
        skus = [
            {"sku_id": "black_m", "properties": {"颜色": "黑", "尺码": "M"}, "price": 100},
            {"sku_id": "duplicate", "properties": {"尺码": "M", "颜色": "黑"}, "price": 120},
            {"sku_id": "white_l", "properties": {"颜色": "白", "尺码": "L"}, "price": 150},
            {"properties": {}},
        ]
        before = deepcopy(skus)
        summary = summarize(skus)
        self.assertEqual(summary.split("；"), ["颜色：黑、尺码：M", "颜色：白、尺码：L"])
        self.assertNotIn("颜色：黑、尺码：L", summary)
        self.assertNotIn("颜色：白、尺码：M", summary)
        self.assertNotIn("black_m", summary)
        self.assertNotIn("100", summary)
        self.assertEqual(skus, before)

    def test_summary_compression_preserves_exactly_the_available_combinations(self):
        summarize = clean_functions()["build_spec_summary"]
        skus = [
            {"properties": {"颜色": "黑", "尺码": "39"}},
            {"properties": {"颜色": "黑", "尺码": "40"}},
            {"properties": {"颜色": "白", "尺码": "42"}},
        ]
        summary = summarize(skus)
        expanded = set()
        for variant in summary.split("；"):
            fields = [field.split("：", 1) for field in variant.split("、")]
            keys = [key for key, value in fields]
            for values in cartesian_product(*(value.split("/") for key, value in fields)):
                expanded.add(tuple(sorted(zip(keys, values))))
        expected = {tuple(sorted(sku["properties"].items())) for sku in skus}
        self.assertEqual(expanded, expected)
        self.assertIn("39/40", summary)
        self.assertLess(len(summary), len("颜色：黑、尺码：39；颜色：黑、尺码：40；颜色：白、尺码：42"))

    def test_missing_skus_and_missing_properties_are_supported(self):
        scope = clean_functions()
        raw = {"product_id": "no_sku", "title": "无规格商品", "category": "其他", "rag_knowledge": {"marketing_description": "介绍"}}
        product = scope["clean_product"](raw)[0][0]
        self.assertEqual(product["skus"], [])
        self.assertEqual(product["spec_summary"], "")
        self.assertNotIn("可选规格", product["search_text"])
        self.assertEqual(scope["build_spec_summary"]([{}, {"properties": None}, {"properties": {"属性": ""}}]), "")

    def test_summary_precedes_marketing_description(self):
        clean = clean_functions()["clean_product"]
        raw = {"product_id": "long_description", "title": "商品", "category": "其他", "skus": [{"properties": {"容量": "1TB"}, "price": 10}], "rag_knowledge": {"marketing_description": "长介绍" * 200}}
        product = clean(raw)[0][0]
        self.assertLess(product["search_text"].index("1TB"), product["search_text"].index("长介绍"))


class SkuFormattingTests(unittest.TestCase):
    def setUp(self):
        self.formatter = sku_formatter()

    def test_each_sku_keeps_its_exact_properties_and_price(self):
        text = self.formatter(example_product()["skus"])
        lines = text.splitlines()
        line_30 = next(line for line in lines if "sku_30" in line)
        line_50 = next(line for line in lines if "sku_50" in line)
        self.assertIn("容量：30ml；版本：经典装；价格：¥720", line_30)
        self.assertNotIn("980", line_30)
        self.assertIn("容量：50ml；版本：加大装；价格：¥980", line_50)
        self.assertNotIn("720", line_50)

    def test_unknown_or_invalid_prices_are_not_displayed_as_zero(self):
        invalid_prices = [None, "", "unknown", -1, float("nan"), float("inf"), True]
        for price in invalid_prices:
            with self.subTest(price=repr(price)):
                text = self.formatter([{"properties": {"容量": "50ml"}, "price": price}])
                self.assertIn("价格未提供", text)
                self.assertNotIn("¥0", text)
                self.assertNotIn("None", text)
        self.assertIn("价格未提供", self.formatter([{"properties": {"容量": "50ml"}}]))

    def test_valid_zero_decimal_prices_and_empty_skus(self):
        self.assertIn("价格：¥0", self.formatter([{"price": 0}]))
        self.assertIn("价格：¥12.34", self.formatter([{"price": "12.3400"}]))
        self.assertIn("可选SKU：未提供", self.formatter([]))


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.product = example_product()
        self.chunks = deepcopy(BASELINE["sample_chunks"])

    def wire_retrieval(self, scope):
        result = {"products": [deepcopy(self.product)], "chunks": deepcopy(self.chunks), "groups": {"护肤": ["p_example"]}}
        scope["cached_retrieve"] = Mock(return_value=result)
        scope["cached_retrieve_scenario"] = Mock(return_value=result)

    def assert_full_skus(self, text):
        self.assertIn("容量：30ml；版本：经典装；价格：¥720", text)
        self.assertIn("容量：50ml；版本：加大装；价格：¥980", text)
        self.assertIn("sku_30", text)
        self.assertIn("sku_50", text)

    def test_normal_and_scenario_context_include_complete_skus_and_description(self):
        scope = context_functions()
        self.wire_retrieval(scope)
        normal = scope["_build_context"]("推荐精华", "推荐精华")[0]
        scenario = scope["_build_scenario_context"]("旅行搭配", "旅行")[0]
        for text in (normal, scenario):
            with self.subTest(context=text[:20]):
                self.assert_full_skus(text)
                self.assertIn(self.product["description"], text)
                self.assertNotIn(self.product["search_text"], text)
                self.assertIn("问答原文", text)

    def test_disabled_normal_and_scenario_context_match_original_exactly(self):
        current = context_functions(enabled=False)
        self.wire_retrieval(current)
        normal = current["_build_context"]("推荐精华", "检索词")
        scenario = current["_build_scenario_context"]("旅行搭配", "旅行")
        self.assertEqual(normal[0], BASELINE["legacy_context"]["normal"])
        self.assertEqual(scenario[0], BASELINE["legacy_context"]["scenario"])
        self.assertEqual(normal[1:], ([self.product], self.chunks, "检索词"))
        self.assertEqual(scenario[1:], ([self.product], self.chunks, "旅行搭配"))

    def test_followup_content_preserves_query_and_includes_skus_only_when_enabled(self):
        scope = context_functions()
        query = "50ml多少钱？"
        content = scope["_narrowing_user_content"](query, [self.product])
        self.assertIn(query, content)
        self.assert_full_skus(content)
        self.assertEqual(scope["_narrowing_user_content"](query, []), query)
        scope["RAG_SKU_ACTIVE"] = False
        self.assertEqual(scope["_narrowing_user_content"](query, [self.product]), query)

    def narrowing_messages(self, scope):
        create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="回答"))]))
        scope.update({
            "_is_greeting": lambda query: False,
            "_is_meta_question": lambda query: False,
            "_is_casual_chat": lambda query: False,
            "_rewrite_query": lambda query, history: (query, False, []),
            "_load_prompt": lambda name: "system prompt",
            "_llm_client": SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
            "LLM_MODEL": "test-model",
            "get_products_by_ids": Mock(return_value=[deepcopy(self.product)]),
        })
        history = [{"role": "assistant", "content": "之前推荐 <!--PRODUCT: p_example-->"}]
        self.assertEqual(scope["generate"]("50ml多少钱？", history), ("回答", []))
        return create.call_args.kwargs["messages"]

    def test_generate_followup_passes_metadata_skus_to_mock_llm(self):
        scope = context_functions()
        messages = self.narrowing_messages(scope)
        self.assert_full_skus(messages[-1]["content"])
        scope["get_products_by_ids"].assert_called_once_with(["p_example"])

    def test_disabled_generate_followup_messages_match_original(self):
        current = context_functions(enabled=False)
        self.assertEqual(self.narrowing_messages(current), BASELINE["legacy_followup_messages"])
        current["get_products_by_ids"].assert_not_called()


class RetrieverTests(unittest.TestCase):
    def test_both_return_paths_keep_full_text_enabled_and_200_characters_disabled(self):
        document = "完整商品检索文本" * 80
        skus = example_product()["skus"]
        meta = {"name": "商品", "description": "单独商品正文", "skus": json.dumps(skus, ensure_ascii=False)}
        collection = SimpleNamespace(
            query=Mock(return_value={"ids": [["p_example"]], "metadatas": [[meta]], "documents": [[document]], "distances": [[0.2]]}),
            get=Mock(return_value={"ids": ["p_example"], "metadatas": [meta], "documents": [document]}),
        )
        client = SimpleNamespace(get_collection=Mock(return_value=collection))
        ef = Mock(side_effect=AssertionError("Unexpected embedding call"))
        scope = load_functions(
            ROOT / "server" / "rag" / "retriever.py",
            ["search_products", "get_products_by_ids"],
            {"json": json, "RAG_SKU_ACTIVE": True, "_get_client": lambda: (client, ef), "_embedding_cache": OrderedDict({"query": [0.1]}), "_EMBEDDING_CACHE_MAX": 1024},
        )
        for enabled in (True, False):
            scope["RAG_SKU_ACTIVE"] = enabled
            results = [scope["search_products"]("query"), scope["get_products_by_ids"](["p_example"])]
            for result in results:
                with self.subTest(enabled=enabled, text_length=len(result[0]["search_text"])):
                    self.assertEqual(result[0]["search_text"], document if enabled else document[:200])
                    self.assertEqual(result[0]["skus"], skus)
                    self.assertEqual(result[0]["description"], "单独商品正文")
        ef.assert_not_called()


class EmbeddingConfigurationTests(unittest.TestCase):
    def configured_embedding(self, enhanced, supported):
        transformer = SimpleNamespace(auto_model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=supported)))
        model = SimpleNamespace(max_seq_length=128, _first_module=Mock(return_value=transformer))
        ef = SimpleNamespace(_model=model)
        constructor = Mock(return_value=ef)
        scope = load_functions(
            ROOT / "server" / "rag" / "embedding.py",
            ["create_embedding_function"],
            {"SentenceTransformerEmbeddingFunction": constructor, "SKU_EMBEDDING_MAX_TOKENS": 512},
        )
        actual = scope["create_embedding_function"]("example-model", sku_enhanced=enhanced)
        constructor.assert_called_once_with(model_name="example-model")
        self.assertIs(actual, ef)
        return model

    def test_disabled_embedding_keeps_default_128(self):
        model = self.configured_embedding(False, 512)
        self.assertEqual(model.max_seq_length, 128)
        model._first_module.assert_not_called()

    def test_enhanced_embedding_uses_512_for_supported_models(self):
        model = self.configured_embedding(True, 1024)
        self.assertEqual(model.max_seq_length, 512)

    def test_enhanced_embedding_respects_smaller_model_position_limit(self):
        model = self.configured_embedding(True, 256)
        self.assertEqual(model.max_seq_length, 256)


class IngestionGuardTests(unittest.TestCase):
    def assert_rejected_before_any_database_write(self, enabled, products):
        collection = Mock()
        client = Mock()
        client.get_or_create_collection.return_value = collection
        load_jsonl = Mock(return_value=products)
        scope = load_functions(
            ROOT / "data" / "scripts" / "ingest.py",
            ["ingest_products"],
            {"RAG_SKU_ENABLED": enabled, "DATA_DIR": ROOT / "data" / "processed", "load_jsonl": load_jsonl, "json": json},
        )
        with self.assertRaises(ValueError):
            scope["ingest_products"](client, Mock())
        load_jsonl.assert_called_once_with(ROOT / "data" / "processed" / "products.jsonl")
        client.get_or_create_collection.assert_not_called()
        collection.upsert.assert_not_called()
        self.assertEqual(client.mock_calls, [])

    def test_legacy_ingestion_rejects_enhanced_product_data(self):
        enhanced = example_product()
        enhanced["spec_summary"] = "容量：30ml/50ml"
        self.assert_rejected_before_any_database_write(False, [enhanced])

    def test_enhanced_ingestion_rejects_legacy_product_data(self):
        legacy = example_product()
        legacy.pop("description")
        self.assert_rejected_before_any_database_write(True, [legacy])

    def test_failed_embedding_setup_removes_ready_marker_and_preserves_legacy(self):
        with TemporaryDirectory(prefix="sku_rag_ingest_failure_") as directory:
            legacy = Path(directory) / "legacy"
            enhanced = Path(directory) / "enhanced"
            legacy.mkdir()
            enhanced.mkdir()
            sentinel = legacy / "legacy_sentinel.txt"
            sentinel.write_text("original legacy data", encoding="utf-8")
            marker = enhanced / "sku_index_ready.json"
            marker.write_text('{"schema_version": "sku_v1"}', encoding="utf-8")
            create_embedding = Mock(side_effect=RuntimeError("simulated model setup failure"))
            persistent_client = Mock()
            scope = load_functions(
                ROOT / "data" / "scripts" / "ingest.py",
                ["main"],
                {
                    "DB_DIR": enhanced,
                    "LEGACY_VECTOR_DB_PATH": str(legacy),
                    "RAG_SKU_ENABLED": True,
                    "EMBEDDING_MODEL": "test-model",
                    "pathlib": pathlib,
                    "create_embedding_function": create_embedding,
                    "chromadb": SimpleNamespace(PersistentClient=persistent_client),
                    "print": Mock(),
                },
            )
            with self.assertRaisesRegex(RuntimeError, "simulated model setup failure"):
                scope["main"]()
            self.assertFalse(marker.exists())
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "original legacy data")
            self.assertEqual(list(legacy.iterdir()), [sentinel])
            create_embedding.assert_called_once_with("test-model", sku_enhanced=True)
            persistent_client.assert_not_called()


class IndexActivationTests(unittest.TestCase):
    def valid_manifest(self):
        return {
            "schema_version": "sku_v1",
            "embedding_model": "shibing624/text2vec-base-chinese",
            "embedding_max_tokens": 512,
        }

    def configure_temporary_index(self, directory, manifest, enabled="true", sqlite=True):
        legacy = Path(directory) / "legacy"
        enhanced = Path(directory) / "enhanced"
        legacy.mkdir()
        enhanced.mkdir()
        if manifest is not None:
            content = manifest if isinstance(manifest, str) else json.dumps(manifest)
            (enhanced / "sku_index_ready.json").write_text(content, encoding="utf-8")
        if sqlite:
            (enhanced / "chroma.sqlite3").touch()
        settings = load_isolated_settings({
            "VECTOR_DB_PATH": str(legacy),
            "SKU_VECTOR_DB_PATH": str(enhanced),
            "RAG_SKU_ENABLED": enabled,
        })
        return settings, legacy, enhanced

    def test_absent_corrupt_or_incompatible_manifests_use_legacy_index(self):
        cases = {
            "missing": None,
            "corrupt_json": "{invalid json",
            "model_mismatch": {**self.valid_manifest(), "embedding_model": "other-model"},
            "schema_mismatch": {**self.valid_manifest(), "schema_version": "other-schema"},
            "length_mismatch": {**self.valid_manifest(), "embedding_max_tokens": 128},
        }
        for name, manifest in cases.items():
            with self.subTest(case=name), TemporaryDirectory(prefix="sku_rag_activation_") as directory:
                settings, legacy, _ = self.configure_temporary_index(directory, manifest)
                self.assertFalse(settings["RAG_SKU_ACTIVE"])
                self.assertEqual(settings["VECTOR_DB_PATH"], str(legacy))

    def test_matching_manifest_and_sqlite_activate_enhanced_index(self):
        with TemporaryDirectory(prefix="sku_rag_activation_") as directory:
            settings, _, enhanced = self.configure_temporary_index(directory, self.valid_manifest())
            self.assertTrue(settings["RAG_SKU_ACTIVE"])
            self.assertEqual(settings["VECTOR_DB_PATH"], str(enhanced))

    def test_matching_manifest_without_sqlite_keeps_legacy_index(self):
        with TemporaryDirectory(prefix="sku_rag_activation_") as directory:
            settings, legacy, _ = self.configure_temporary_index(directory, self.valid_manifest(), sqlite=False)
            self.assertFalse(settings["RAG_SKU_ACTIVE"])
            self.assertEqual(settings["VECTOR_DB_PATH"], str(legacy))

    def test_disabled_flag_keeps_legacy_index_even_when_enhanced_index_is_ready(self):
        with TemporaryDirectory(prefix="sku_rag_activation_") as directory:
            settings, legacy, _ = self.configure_temporary_index(directory, self.valid_manifest(), enabled="false")
            self.assertFalse(settings["RAG_SKU_ENABLED"])
            self.assertFalse(settings["RAG_SKU_ACTIVE"])
            self.assertEqual(settings["VECTOR_DB_PATH"], str(legacy))


if __name__ == "__main__":
    unittest.main()
