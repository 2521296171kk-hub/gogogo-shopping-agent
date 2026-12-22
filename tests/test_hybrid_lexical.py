"""Formula and eligibility tests for lexical retrieval and product-level RRF."""

from copy import deepcopy
import math
import unittest

from server.rag.lexical import BM25Index, TOKENIZER_VERSION, rrf_fuse, tokenize


class TokenizerTests(unittest.TestCase):
    def test_chinese_contiguous_runs_use_two_and_three_character_grams(self):
        self.assertEqual(tokenize("保湿精华"), ["保湿", "湿精", "精华", "保湿精", "湿精华"])
        self.assertEqual(tokenize("保湿，精华！霜"), ["保湿", "精华", "霜"])
        self.assertEqual(TOKENIZER_VERSION, "cjk_2_3gram_ascii_v1")

    def test_nfkc_casefold_preserves_ascii_models_units_and_compound_specs(self):
        self.assertEqual(
            tokenize("１６ＧＢ １ＴＢ ＳＰＦ５０ ＳＫ－ＩＩ ＧＯＲＥ－ＴＥＸ １６ＧＢ＋１ＴＢ"),
            ["16gb", "1tb", "spf50", "sk-ii", "gore-tex", "16gb+1tb", "16gb", "1tb"],
        )

    def test_empty_or_punctuation_query_has_no_tokens(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize(" \t，！？+--"), [])
        with self.assertRaises(TypeError):
            tokenize(None)


class BM25Tests(unittest.TestCase):
    def test_idf_and_length_normalization_match_known_formula(self):
        index = BM25Index(["a", "b", "c"], ["rare common", "common common", "unrelated"])
        actual = index.search("rare")
        self.assertEqual([row["id"] for row in actual], ["a"])
        # N=3, df=1, avgdl=5/3, dl=2, tf=1, k1=1.5, b=.75.
        self.assertAlmostEqual(actual[0]["bm25_score"], math.log(8 / 3) * 2.5 / 2.725)

    def test_repeated_document_term_saturates_and_b_zero_disables_length_penalty(self):
        index = BM25Index(["a", "b"], ["rare rare", "other"], b=0)
        # N=2, df=1, tf=2: idf=log(2), tf factor=2*2.5/(2+1.5).
        self.assertAlmostEqual(index.search("rare")[0]["bm25_score"], math.log(2) * 10 / 7)

    def test_rare_term_helps_distinguish_otherwise_common_documents(self):
        index = BM25Index(
            ["rare_doc", "common_doc", "other_doc"],
            ["rare common", "common common", "common extra"],
        )
        result = index.search("rare common")
        self.assertEqual(result[0]["id"], "rare_doc")
        self.assertGreater(result[0]["bm25_score"], result[1]["bm25_score"])

    def test_query_term_repetition_is_not_counted_twice(self):
        index = BM25Index(["a", "b"], ["rare common", "common"])
        self.assertEqual(index.search("rare common"), index.search("rare rare common common"))

    def test_empty_corpus_empty_documents_and_absent_terms_return_no_hits(self):
        self.assertEqual(BM25Index([], []).search("anything"), [])
        index = BM25Index(["a", "b"], ["", "，！？"])
        self.assertEqual(index.search("anything"), [])
        index = BM25Index(["a"], ["known"])
        self.assertEqual(index.search("unknown"), [])
        self.assertEqual(index.search("？！"), [])

    def test_allowed_ids_only_filters_eligibility_not_global_df_or_avgdl(self):
        index = BM25Index(["a", "b", "c"], ["rare common", "common common", "unrelated"])
        full = {row["id"]: row["bm25_score"] for row in index.search("common")}
        filtered = index.search("common", allowed_ids={"b"})
        self.assertEqual(filtered, [{"id": "b", "bm25_score": full["b"]}])
        self.assertEqual(index.search("common", allowed_ids=set()), [])
        self.assertEqual(index.search("common", allowed_ids={"unknown"}), [])

    def test_chinese_queries_and_ascii_spec_components_find_catalog_text(self):
        index = BM25Index(
            ["serum", "cream", "laptop", "jacket"],
            ["保湿精华", "保湿面霜", "轻薄笔记本 16GB+1TB", "户外 GORE-TEX 外套"],
        )
        self.assertEqual([row["id"] for row in index.search("精华")], ["serum"])
        self.assertEqual([row["id"] for row in index.search("１６ＧＢ")], ["laptop"])
        self.assertEqual([row["id"] for row in index.search("gore-tex")], ["jacket"])

    def test_ties_sort_by_id_and_candidate_budget_is_respected(self):
        index = BM25Index(["z", "a", "m"], ["same", "same", "same"])
        self.assertEqual([row["id"] for row in index.search("same", 2)], ["a", "m"])
        self.assertEqual(len(index.search("same", 20)), 3)

    def test_build_and_search_do_not_mutate_corpus_or_allowed_ids(self):
        ids, documents, allowed = ["b", "a"], ["known", "known extra"], {"a"}
        original = deepcopy((ids, documents, allowed))
        index = BM25Index(ids, documents)
        index.search("known", allowed_ids=allowed)
        self.assertEqual((ids, documents, allowed), original)

    def test_invalid_index_parameters_and_records_are_rejected(self):
        for parameters in (
            {"k1": 0}, {"k1": -1}, {"k1": float("inf")}, {"k1": True},
            {"b": -0.1}, {"b": 1.1}, {"b": float("nan")},
        ):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                BM25Index(["a"], ["text"], **parameters)
        for ids, documents in ((["a"], []), (["a", "a"], ["x", "y"]),
                               ([""], ["x"]), ([None], ["x"]), (["a"], [None])):
            with self.subTest(ids=ids, documents=documents), self.assertRaises(ValueError):
                BM25Index(ids, documents)

    def test_invalid_search_budgets_and_eligibility_are_rejected(self):
        index = BM25Index(["a"], ["text"])
        for budget in (0, -1, 1.5, True):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                index.search("text", n_results=budget)
        for allowed in (["a"], {None}, {""}):
            with self.subTest(allowed=allowed), self.assertRaises(ValueError):
                index.search("text", allowed_ids=allowed)


class RRFTests(unittest.TestCase):
    def test_two_route_rank_contributions_are_added_without_raw_score_mixing(self):
        result = rrf_fuse([
            [{"id": "a", "distance": 1e9}, {"id": "b", "name": "first b"}],
            [{"id": "b", "name": "second b", "bm25_score": 0.01},
             {"id": "c", "bm25_score": 1e9}],
        ])
        self.assertEqual([row["id"] for row in result], ["b", "a", "c"])
        self.assertAlmostEqual(result[0]["rrf_score"], 1 / 62 + 1 / 61)
        self.assertEqual(result[0]["name"], "first b")
        self.assertEqual(result[0]["rrf_ranks"], {"route_0": 2, "route_1": 1})
        self.assertEqual(result[0]["retrieval_sources"], ["route_0", "route_1"])
        self.assertEqual(result[2]["bm25_score"], 1e9)
        self.assertAlmostEqual(result[2]["rrf_score"], 1 / 62)

    def test_same_route_duplicates_count_once_and_ranks_are_compressed(self):
        result = rrf_fuse([
            [{"id": "a"}, {"id": "a"}, {"id": "b"}],
            [{"id": "b"}, {"id": "b"}, {"id": "a"}],
        ])
        self.assertEqual([row["id"] for row in result], ["a", "b"])
        self.assertEqual(result[0]["rrf_ranks"], {"route_0": 1, "route_1": 2})
        self.assertEqual(result[1]["rrf_ranks"], {"route_0": 2, "route_1": 1})
        self.assertEqual(result[0]["rrf_score"], result[1]["rrf_score"])

    def test_equal_scores_sort_by_best_rank_before_id(self):
        # k=0: two rank-2 contributions equal one rank-1 contribution (score=1).
        result = rrf_fuse([
            [{"id": "z"}, {"id": "a"}],
            [{"id": "x"}, {"id": "a"}],
        ], k=0)
        self.assertEqual([row["id"] for row in result], ["x", "z", "a"])
        self.assertTrue(all(row["rrf_score"] == 1 for row in result))

    def test_candidate_budget_and_empty_routes(self):
        routes = [[{"id": "a"}, {"id": "b"}], [{"id": "b"}]]
        self.assertEqual([row["id"] for row in rrf_fuse(routes, 1)], ["b"])
        self.assertEqual(rrf_fuse([]), [])
        self.assertEqual(rrf_fuse([[], []]), [])

    def test_original_rankings_and_nested_product_fields_are_not_mutated(self):
        routes = [[{"id": "a", "skus": [{"price": 99}], "rrf_score": -1}], [{"id": "a"}]]
        original = deepcopy(routes)
        result = rrf_fuse(routes)
        self.assertEqual(routes, original)
        self.assertEqual(result[0]["skus"], [{"price": 99}])
        self.assertAlmostEqual(result[0]["rrf_score"], 2 / 61)

    def test_invalid_budgets_k_routes_and_product_ids_are_rejected(self):
        for budget in (0, -1, 1.5, True):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                rrf_fuse([], n_results=budget)
        for k in (-1, float("inf"), float("nan"), True, "60"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                rrf_fuse([], k=k)
        for routes in (None, [None], [[{}]], [[{"id": ""}]], [[{"id": None}]], [["a"]]):
            with self.subTest(routes=routes), self.assertRaises(ValueError):
                rrf_fuse(routes)


if __name__ == "__main__":
    unittest.main()
