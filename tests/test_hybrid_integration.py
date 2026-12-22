"""Exercise real retrieval functions with isolated clients and no model/config imports."""

import ast
from collections import OrderedDict
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[1]
RETRIEVER = ROOT / "server/rag/retriever.py"


def load_lexical():
    """The lexical module only imports the standard library, never model settings."""
    path = ROOT / "server/rag/lexical.py"
    spec = importlib.util.spec_from_file_location("isolated_lexical_integration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LEXICAL = load_lexical()


def fake_rerank(query, documents, text_key="search_text", top_k=None):
    chosen = documents if top_k is None else documents[:top_k]
    return [{**document, "rerank_score": 1.0} for document in chosen]


def product(pid, distance=0.1, subcategory="Sub"):
    return {"id": pid, "name": pid, "search_text": f"Description for {pid}",
            "sub_category": subcategory, "distance": distance}


def load_functions(names, overrides=None):
    """Compile actual functions, omitting imports that load .env or model clients."""
    tree = ast.parse(RETRIEVER.read_text(encoding="utf-8"), filename=str(RETRIEVER))
    selected = [node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in selected} != set(names):
        raise AssertionError("Requested integration functions are missing")
    scope = {
        "__name__": "isolated_hybrid_integration",
        "hashlib": hashlib, "json": json, "_cache_re": re,
        "logger": Mock(), "DB_DIR": ROOT / "tmp/nonexistent_hybrid_test_db",
        "RAG_BM25_ENABLED": False, "BM25_K1": 1.5, "BM25_B": 0.75,
        "RRF_K": 60, "TOKENIZER_VERSION": LEXICAL.TOKENIZER_VERSION,
        "BM25Index": LEXICAL.BM25Index, "rrf_fuse": LEXICAL.rrf_fuse,
        "_bm25_index": None, "_bm25_index_key": None,
        "_bm25_corpus_signature": None,
        "_retrieve_cache": OrderedDict(), "_RETRIEVE_CACHE_MAX": 128,
        "search_products": Mock(return_value=[]),
        "search_products_bm25": Mock(return_value=[]),
        "search_products_hybrid": Mock(return_value=[]),
        "search_chunks": Mock(return_value=[]),
        "get_products_by_ids": Mock(return_value=[]),
        "_get_client": Mock(), "_get_bm25_index": Mock(),
        "_expand_aliases": Mock(return_value=("expanded query", False)),
        "_detect_subcategory": Mock(return_value="Sub"),
        "_filter_by_dominant_subcategory": Mock(side_effect=lambda items: items),
        "rerank": Mock(side_effect=fake_rerank),
    }
    scope.update(overrides or {})
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(RETRIEVER), "exec"), scope)
    return scope


class HybridRouteTests(unittest.TestCase):
    def test_disabled_retrieve_uses_dense_without_touching_hybrid_or_bm25(self):
        dense = [product("p1"), product("p2", 0.2)]
        scope = load_functions(["retrieve"], {"search_products": Mock(return_value=dense)})
        result = scope["retrieve"]("original query", n_products=5, n_chunks=8)
        scope["search_products"].assert_called_once_with(
            "expanded query", n_results=10, where={"sub_category": "Sub"})
        scope["search_products_hybrid"].assert_not_called()
        scope["search_products_bm25"].assert_not_called()
        self.assertEqual([item["id"] for item in result["products"]], ["p1", "p2"])

    def test_disabled_hybrid_api_returns_dense_and_does_not_build_lexical_index(self):
        dense = [product("p1")]
        scope = load_functions(["search_products_hybrid"],
                               {"search_products": Mock(return_value=dense)})
        trace = scope["search_products_hybrid"]("query", n_results=10, return_trace=True)
        self.assertIs(trace["products"], dense)
        self.assertEqual(trace["bm25"], [])
        self.assertIsNone(trace["fallback_error"])
        scope["search_products_bm25"].assert_not_called()
        scope["_get_bm25_index"].assert_not_called()

    def test_enabled_routes_share_query_filter_budget_and_do_not_expand_rerank_work(self):
        dense = [product(f"dense_{i}", (i + 1) / 10) for i in range(10)]
        lexical = [product(f"dense_{i}", None) for i in range(3)]
        lexical += [product(f"lexical_{i}", None) for i in range(7)]
        scope = load_functions(["retrieve", "search_products_hybrid"], {
            "RAG_BM25_ENABLED": True,
            "search_products": Mock(return_value=dense),
            "search_products_bm25": Mock(return_value=lexical),
        })
        source_dense, source_lexical = deepcopy(dense), deepcopy(lexical)
        result = scope["retrieve"]("original query", n_products=5, n_chunks=8)
        for route in ("search_products", "search_products_bm25"):
            scope[route].assert_called_once_with(
                "expanded query", n_results=10, where={"sub_category": "Sub"})
        rerank_call = scope["rerank"].call_args
        self.assertEqual(rerank_call.args[0], "original query")
        candidates = rerank_call.args[1]
        self.assertEqual(len(candidates), 10)
        self.assertEqual(len({item["id"] for item in candidates}), 10)
        self.assertEqual(rerank_call.kwargs, {"text_key": "search_text", "top_k": 5})
        self.assertEqual(len(result["products"]), 5)
        self.assertEqual(dense, source_dense)
        self.assertEqual(lexical, source_lexical)
        chunk_calls = scope["search_chunks"].call_args_list
        self.assertEqual(chunk_calls[0].args, ("expanded query",))
        self.assertEqual(chunk_calls[0].kwargs, {"n_results": 8})
        self.assertEqual([call.kwargs for call in chunk_calls[1:]], [
            {"n_results": 2, "where": {"product_id": item["id"]}}
            for item in result["products"][:3]
        ])

    def test_bm25_error_falls_back_to_dense_with_observable_reason(self):
        dense = [product("p1"), product("p2", 0.2)]
        scope = load_functions(["search_products_hybrid"], {
            "RAG_BM25_ENABLED": True, "search_products": Mock(return_value=dense),
            "search_products_bm25": Mock(side_effect=ValueError("bad lexical index")),
        })
        trace = scope["search_products_hybrid"]("query", return_trace=True)
        self.assertIs(trace["products"], dense)
        self.assertEqual(trace["bm25"], [])
        self.assertEqual(trace["fallback_error"], "ValueError: bad lexical index")
        scope["logger"].warning.assert_called_once()

    def test_rrf_error_also_preserves_dense_fallback(self):
        dense = [product("p1")]
        scope = load_functions(["search_products_hybrid"], {
            "RAG_BM25_ENABLED": True, "search_products": Mock(return_value=dense),
            "search_products_bm25": Mock(return_value=[product("p2", None)]),
            "rrf_fuse": Mock(side_effect=RuntimeError("fusion unavailable")),
        })
        trace = scope["search_products_hybrid"]("query", return_trace=True)
        self.assertIs(trace["products"], dense)
        self.assertIn("fusion unavailable", trace["fallback_error"])


class CategoryAndCacheTests(unittest.TestCase):
    def test_unknown_dense_distances_do_not_crash_or_enter_serialized_products(self):
        items = [product("a_unknown", None, "A"), product("a_known", 0.4, "A"),
                 product("a_other_unknown", None, "A"), product("b", 0.1, "B")]
        scope = load_functions(["_filter_by_dominant_subcategory"])
        result = scope["_filter_by_dominant_subcategory"](items)
        self.assertEqual([item["id"] for item in result],
                         ["a_known", "a_unknown", "a_other_unknown"])
        self.assertIsNone(result[1]["distance"])
        self.assertIsNone(result[2]["distance"])
        json.dumps(result, allow_nan=False)

    def test_dense_only_category_ties_still_favor_the_nearest_category(self):
        items = [product("a1", 0.2, "A"), product("b2", 0.4, "B"),
                 product("a2", 0.3, "A"), product("b1", 0.1, "B"),
                 product("a3", 0.5, "A"), product("b3", 0.6, "B")]
        scope = load_functions(["_filter_by_dominant_subcategory"])
        result = scope["_filter_by_dominant_subcategory"](items)
        self.assertEqual([item["id"] for item in result], ["b1", "b2", "b3"])

    def test_cache_key_separates_modes_parameters_tokenizer_database_and_index_version(self):
        with TemporaryDirectory() as directory:
            db = Path(directory)
            marker = db / "sku_index_ready.json"
            marker.write_bytes(b"index version one")
            scope = load_functions(["_normalize_query", "_cache_key"], {"DB_DIR": db})
            original = scope["_cache_key"]("Query", 5, 8)
            variants = {"RAG_BM25_ENABLED": True, "BM25_K1": 2.0, "BM25_B": 0.5,
                        "RRF_K": 30, "TOKENIZER_VERSION": "another tokenizer",
                        "DB_DIR": db / "another_database"}
            for name, value in variants.items():
                with self.subTest(variable=name):
                    previous = scope[name]
                    scope[name] = value
                    self.assertNotEqual(scope["_cache_key"]("Query", 5, 8), original)
                    scope[name] = previous
            marker.write_bytes(b"index version two")
            self.assertNotEqual(scope["_cache_key"]("Query", 5, 8), original)

    def test_hybrid_cache_keeps_lexically_different_model_names_separate(self):
        scope = load_functions(["_normalize_query", "_cache_key"], {"RAG_BM25_ENABLED": True})
        self.assertEqual(scope["_normalize_query"]("SK-II"), scope["_normalize_query"]("SK II"))
        self.assertNotEqual(scope["_cache_key"]("SK-II", 5, 8),
                            scope["_cache_key"]("SK II", 5, 8))


class LexicalMetadataTests(unittest.TestCase):
    def test_filtered_metadata_return_order_is_mapped_by_id_not_position(self):
        where = {"$and": [{"category": {"$in": ["A", "B"]}},
                           {"price_min": {"$lte": 100}}]}
        hits = [{"id": "p2", "bm25_score": 5.0}, {"id": "p1", "bm25_score": 3.0}]
        index = Mock()
        index.search.return_value = hits
        collection = Mock()
        collection.get.return_value = {"ids": ["p1", "p2"]}
        client = Mock()
        client.get_collection.return_value = collection
        metadata = [product("p1", 0), product("p2", 0)]
        scope = load_functions(["search_products_bm25"], {
            "_get_bm25_index": Mock(return_value=(index, "corpus signature")),
            "_get_client": Mock(return_value=(client, "fake embedding function")),
            "get_products_by_ids": Mock(return_value=metadata),
        })
        result = scope["search_products_bm25"]("query", n_results=2, where=where)
        collection.get.assert_called_once_with(where=where, include=[])
        index.search.assert_called_once_with("query", n_results=2, allowed_ids={"p1", "p2"})
        scope["get_products_by_ids"].assert_called_once_with(["p2", "p1"])
        self.assertEqual([item["id"] for item in result], ["p2", "p1"])
        self.assertEqual([item["bm25_score"] for item in result], [5.0, 3.0])
        self.assertTrue(all(item["distance"] is None for item in result))
        self.assertEqual([item["distance"] for item in metadata], [0, 0])

    def test_unknown_filter_is_passed_to_chroma_and_never_silently_ignored(self):
        where = {"unrecognized": {"$not_supported": "value"}}
        collection = Mock()
        collection.get.side_effect = ValueError("unsupported filter")
        client = Mock()
        client.get_collection.return_value = collection
        index = Mock()
        scope = load_functions(["search_products_bm25"], {
            "_get_bm25_index": Mock(return_value=(index, "signature")),
            "_get_client": Mock(return_value=(client, None)),
        })
        with self.assertRaisesRegex(ValueError, "unsupported filter"):
            scope["search_products_bm25"]("query", where=where)
        collection.get.assert_called_once_with(where=where, include=[])
        index.search.assert_not_called()
        scope["get_products_by_ids"].assert_not_called()

    def test_no_lexical_hits_do_not_fetch_or_invent_product_candidates(self):
        index = Mock()
        index.search.return_value = []
        scope = load_functions(["search_products_bm25"], {
            "_get_bm25_index": Mock(return_value=(index, "signature")),
        })
        self.assertEqual(scope["search_products_bm25"]("not in catalog"), [])
        scope["get_products_by_ids"].assert_not_called()

    def test_missing_lexical_product_metadata_is_rejected_instead_of_changing_rank(self):
        index = Mock()
        index.search.return_value = [{"id": "p1", "bm25_score": 3.0},
                                     {"id": "p2", "bm25_score": 2.0}]
        scope = load_functions(["search_products_bm25"], {
            "_get_bm25_index": Mock(return_value=(index, "signature")),
            "get_products_by_ids": Mock(return_value=[product("p1")]),
        })
        with self.assertRaises(ValueError):
            scope["search_products_bm25"]("query")

    def test_memory_index_uses_active_collection_and_rebuilds_after_ready_changes(self):
        with TemporaryDirectory() as directory:
            marker = Path(directory) / "sku_index_ready.json"
            marker.write_bytes(b"ready version one")
            collection = Mock()
            collection.id = "active_collection"
            collection.count.return_value = 2
            collection.get.return_value = {"ids": ["p2", "p1"],
                                           "documents": ["Second document", "First document"]}
            client = Mock()
            client.get_collection.return_value = collection
            factory = Mock(wraps=LEXICAL.BM25Index)
            scope = load_functions(["_get_bm25_index"], {
                "DB_DIR": Path(directory), "BM25Index": factory,
                "_get_client": Mock(return_value=(client, "fake embedding function")),
            })
            first, signature = scope["_get_bm25_index"]()
            again, again_signature = scope["_get_bm25_index"]()
            self.assertIs(first, again)
            self.assertEqual(signature, again_signature)
            self.assertEqual(first.documents, ("First document", "Second document"))
            collection.get.assert_called_once_with(include=["documents"])
            factory.assert_called_once()
            marker.write_bytes(b"ready version two")
            collection.get.return_value["documents"][1] = "Updated first document"
            rebuilt, updated_signature = scope["_get_bm25_index"]()
            self.assertIsNot(first, rebuilt)
            self.assertNotEqual(signature, updated_signature)
            self.assertEqual(factory.call_count, 2)
            self.assertEqual(rebuilt.documents, ("Updated first document", "Second document"))


if __name__ == "__main__":
    unittest.main()
