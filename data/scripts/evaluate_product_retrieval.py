"""评测Dense基线或Dense＋BM25＋RRF商品召回，不修改索引或已有结果。

python -m data.scripts.evaluate_product_retrieval
python -m data.scripts.evaluate_product_retrieval --variant hybrid
固定普通商品路径：别名扩展、品类规则、Dense Top10、商品精排Top5。
原30题派生商品身份定位标注；不调用LLM改写或检索FAQ/评价。
"""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
from datetime import datetime, timezone
from fractions import Fraction
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
from statistics import fmean
import time

from data.scripts.evaluate_retrieval import (
    ROOT, directory_hashes, read_json, read_jsonl, score_at_k,
    sha256, validate_dataset, write_json,
)


DATASET_VERSION = "product_retrieval30_v1"
EXPERIMENT = "product_dense_baseline_v1"
# 原Dense阶段保留；新增两路追踪，以便分别评价BM25与融合候选。
# STAGE_KS = {"dense": (10,), "after_category_filter": (10,), "reranked": (3, 5)}
STAGE_KS = {"dense": (10,), "bm25": (10,), "rrf": (10,),
            "after_category_filter": (10,), "reranked": (3, 5)}


def derive_questions(questions: list[dict], products: list[dict], chunks: list[dict]) -> list[dict]:
    product_ids = {p["product_id"] for p in products}
    chunk_by_id = {c["chunk_id"]: c for c in chunks}
    seen, derived = set(), []
    for question in questions:
        qid, targets = question["query_id"], question["target_product_ids"]
        if qid in seen or not targets or len(set(targets)) != len(targets) or not set(targets) <= product_ids:
            raise ValueError("商品标注ID缺失、重复或不存在。")
        evidence_products = {chunk_by_id[cid]["product_id"] for cid in question["relevant_chunk_ids"]}
        if evidence_products != set(targets):
            raise ValueError(f"目标商品与原证据归属不一致：{qid}。")
        seen.add(qid)
        derived.append({key: question[key] for key in (
            "query_id", "query", "category", "query_style", "question_type")} | {
            "relevant_product_ids": targets,
            "label_definition": "identify the intended catalog products, not exhaustive open-ended recommendations",
        })
    if not derived:
        raise ValueError("问题集不能为空。")
    return derived


def validate_products(stored: dict, products: list[dict]):
    expected = {p["product_id"]: p for p in products}
    if (len(stored["ids"]) != len(expected) or set(stored["ids"]) != set(expected)
            or len(stored["documents"]) != len(expected) or len(stored["metadatas"]) != len(expected)):
        raise ValueError("商品索引ID、数量或并行数组与语料不一致。")
    for pid, text, metadata in zip(stored["ids"], stored["documents"], stored["metadatas"]):
        product = expected[pid]
        if text != product["search_text"]:
            raise ValueError(f"索引商品文本不同：{pid}。")
        for field in ("name", "brand", "category", "sub_category", "price_min", "price_max"):
            if (metadata or {}).get(field) != product[field]:
                raise ValueError(f"索引商品metadata不同：{pid}/{field}。")


def stage_scores(ids: list[str], gold: list[str], stage: str) -> dict:
    return {metric: value for k in STAGE_KS[stage]
            for metric, value in score_at_k(ids, gold, k).items()}


def aggregate(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("结果为空。")
    return {stage: {metric: fmean(row["metrics"][stage][metric] for row in rows)
                    for metric in rows[0]["metrics"][stage]}
            # 原循环：for stage in STAGE_KS；不同模式只汇总实际执行阶段。
            for stage in rows[0]["metrics"]}


def verify_scores(rows: list[dict], qrels: dict, metrics: dict) -> dict:
    """按实际返回ID和独立qrels，用Fraction复算，不调用浮点评分函数。"""
    by_id = {row["query_id"]: row for row in rows}
    if len(rows) != len(by_id) or set(by_id) != set(qrels):
        raise ValueError("实际运行的题目ID与qrels不同。")
    verified = {}
    # 原循环：for stage, ks in STAGE_KS.items()
    for stage in rows[0]["stages"]:
        ks = STAGE_KS[stage]
        totals = {f"{name}@{k}": Fraction(0) for k in ks for name in ("recall", "precision")}
        for qid, labels in qrels.items():
            gold = {pid for pid, grade in labels.items() if grade == 1}
            ids = [p["id"] for p in by_id[qid]["stages"][stage]]
            if not gold or len(ids) != len(set(ids)):
                raise ValueError("gold为空或商品候选重复。")
            for k in ks:
                hits = len(set(ids[:k]) & gold)
                for name, denominator in (("recall", len(gold)), ("precision", k)):
                    metric = f"{name}@{k}"
                    value = Fraction(hits, denominator)
                    if abs(float(value) - by_id[qid]["metrics"][stage][metric]) > 1e-12:
                        raise ValueError("逐题评分与独立复算不同。")
                    totals[metric] += value
        verified[stage] = {metric: float(total / len(qrels)) for metric, total in totals.items()}
        if any(abs(value - metrics[stage][metric]) > 1e-12 for metric, value in verified[stage].items()):
            raise ValueError("汇总评分与独立复算不同。")
    return {"scorer": "python_stdlib_Fraction", "matches_independent_calculation": True,
            "question_count": len(rows), "metrics": verified}


def diagnose_stages(rows: list[dict]) -> list[dict]:
    diagnostics = []
    for row in rows:
        gold = set(row["relevant_product_ids"])
        ids = {stage: {p["id"] for p in values} for stage, values in row["stages"].items()}
        coarse_stage = "rrf" if "rrf" in ids else "dense"
        losses = {"missing_at_dense": sorted(gold - ids["dense"]),
            # 原规则用Dense候选；Hybrid须从真正进入后置品类规则的RRF候选计算损失。
            "removed_by_category_rule": sorted((gold & ids[coarse_stage]) - ids["after_category_filter"]),
            "lost_after_rerank": sorted((gold & ids["after_category_filter"]) - ids["reranked"])}
        if "rrf" in ids:
            losses.update({"missing_at_bm25": sorted(gold - ids["bm25"]),
                "missing_at_rrf": sorted(gold - ids["rrf"]),
                "removed_by_fusion_budget": sorted((gold & (ids["dense"] | ids["bm25"])) - ids["rrf"])})
        if any(losses.values()):
            diagnostics.append({"query_id": row["query_id"], "query": row["query"],
                "trace": row["trace"], **losses,
                "retained_subcategories": sorted({p["sub_category"] for p in row["stages"]["after_category_filter"]})})
    return diagnostics


def render_diagnostics(diagnostics: list[dict]) -> str:
    filtered = [d for d in diagnostics if d["removed_by_category_rule"]]
    lines = ["", "## 按阶段定位损失", "",
        f"{len(filtered)}题已有目标商品进入粗召回候选，随后被多数投票品类规则移除，共{sum(len(d['removed_by_category_rule']) for d in filtered)}条目标商品标注。",
        "候选中缺失还可能受到query推断的前置品类过滤影响，不能全部归因于Embedding；例如q007的trace将候选限定为精华。",
        f"最终Top5精排阶段丢失过滤后目标商品的题数为{sum(bool(d['lost_after_rerank']) for d in diagnostics)}。具体证据和query过滤条件见diagnostics.json。", "",
        "| 问题 | Dense候选缺失 | 后置品类规则移除 | 精排后丢失 | 保留品类 |",
        "|---|---|---|---|---|"]
    for d in diagnostics:
        lines.append("| " + " | ".join([d["query_id"],
            *("、".join(d[k]) or "无" for k in ("missing_at_dense", "removed_by_category_rule", "lost_after_rerank")),
            "、".join(d["retained_subcategories"]) or "无"]) + " |")
    lines += ["", "后续BM25对比仍保持这些规则不变；若单独修正品类规则，应作为另一项实验，不同时把收益归因于BM25。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["dense", "hybrid"], default="dense")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "data/eval" / DATASET_VERSION)
    # 原默认结果路径：ROOT / "data/eval/runs" / EXPERIMENT
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--snapshot-dir", type=Path)
    args = parser.parse_args()
    is_hybrid = args.variant == "hybrid"
    experiment = "product_hybrid_bm25_rrf_v1" if is_hybrid else EXPERIMENT
    args.output_dir = args.output_dir or ROOT / "data/eval/runs" / experiment
    stage_names = ("dense", "bm25", "rrf", "after_category_filter", "reranked") if is_hybrid else ("dense", "after_category_filter", "reranked")
    dataset_dir, output_dir = args.dataset_dir.resolve(), args.output_dir.resolve()
    for path in (dataset_dir, output_dir):
        if not path.is_relative_to(ROOT) or path == ROOT:
            raise ValueError("新输出必须位于项目工作区。")
    if output_dir.exists() or output_dir in dataset_dir.parents or dataset_dir in output_dir.parents or output_dir == dataset_dir:
        raise FileExistsError("结果目录已存在或与题集路径重叠，禁止覆盖。")
    eval_dir = ROOT / "data/eval"
    protected_directories = [ROOT / path for path in (
        "data/processed", "data/vector_db", "data/chroma_db", "server")]
    protected_directories += [p for p in (eval_dir / "runs").iterdir() if p.is_dir()]
    for output in (dataset_dir, output_dir):
        if any(output == p or output in p.parents or p in output.parents for p in protected_directories):
            raise ValueError("新输出不能与原数据、索引、业务代码或已有实验目录重叠。")
    parent_manifest, source_questions, _ = validate_dataset(eval_dir)
    products = read_jsonl(ROOT / "data/processed/products.jsonl")
    chunks = read_jsonl(ROOT / "data/processed/chunks.jsonl")
    questions = derive_questions(source_questions, products, chunks)
    qrels = {q["query_id"]: {pid: 1 for pid in q["relevant_product_ids"]} for q in questions}
    dataset_manifest = {
        "dataset_version": DATASET_VERSION, "created_date": "2026-10-13",
        "task": "product_identity_retrieval", "ground_truth_level": "product_id",
        "question_count": len(questions), "source_products": len(products),
        "total_product_labels": sum(len(q["relevant_product_ids"]) for q in questions),
        "products_per_query": {str(k): v for k, v in Counter(len(q["relevant_product_ids"]) for q in questions).items()},
        "parent_dataset_version": parent_manifest["dataset_version"],
        "parent_dataset_sha256": parent_manifest["evaluation_sha256"],
        "source_sha256": parent_manifest["source_sha256"],
        "annotation_status": "derived_from_source_checked_target_product_ids",
        "scope_note": "30 product identity questions derived from FAQ/review queries; not user logs or exhaustive recommendation judgments",
    }
    if dataset_dir.exists():
        existing = read_json(dataset_dir / "manifest.json")
        if any(existing.get(k) != v for k, v in dataset_manifest.items()):
            raise ValueError("商品题集清单已变化。")
        if read_jsonl(dataset_dir / "questions.jsonl") != questions or read_json(dataset_dir / "qrels.json") != qrels:
            raise ValueError("商品题集或qrels已变化，禁止改写。")
        if any(sha256(dataset_dir / f) != h for f, h in existing["evaluation_sha256"].items()):
            raise ValueError("商品题集hash已变化。")
        dataset_manifest = existing
    else:
        dataset_dir.mkdir(parents=True, exist_ok=False)
        (dataset_dir / "questions.jsonl").write_bytes(
            "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions).encode("utf-8"))
        write_json(dataset_dir / "qrels.json", qrels)
        dataset_manifest["evaluation_sha256"] = {f: sha256(dataset_dir / f) for f in ("questions.jsonl", "qrels.json")}
        write_json(dataset_dir / "manifest.json", dataset_manifest)

    # 离线模型已有本机缓存；本步骤不下载模型、不调用远程LLM、不启用BM25。
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    from server.rag import retriever
    retriever.RAG_BM25_ENABLED = is_hybrid  # 仅控制评测进程，Dense复验不受线上默认开关影响。
    if not retriever.RAG_SKU_ACTIVE:
        raise ValueError("基线要求已验证的SKU增强商品文本和512 token配置。")
    source_db_path = retriever.DB_DIR.resolve()
    index_manifest = read_json(source_db_path / "sku_index_ready.json")
    if (index_manifest["source_sha256"] != parent_manifest["source_sha256"]
            or index_manifest["embedding_model"] != retriever.EMBEDDING_MODEL
            or index_manifest["embedding_max_tokens"] != 512):
        raise ValueError("商品索引和冻结语料/模型不一致。")
    if output_dir == source_db_path or source_db_path in output_dir.parents or output_dir in source_db_path.parents:
        raise ValueError("输出不能与数据库重叠。")
    # Chroma加载HNSW时可能重写length.bin；所有模型查询仅在新副本上执行。
    db_path = (args.snapshot_dir or eval_dir / "index_snapshots" / output_dir.name).resolve()
    if (not db_path.is_relative_to(ROOT) or db_path.exists()
            or any(db_path == p or db_path in p.parents or p in db_path.parents
                   for p in (source_db_path, output_dir, dataset_dir))):
        raise ValueError("索引快照必须使用独立且尚不存在的工作区路径。")
    source_index_before = directory_hashes(source_db_path)
    shutil.copytree(source_db_path, db_path)
    if directory_hashes(db_path) != source_index_before or directory_hashes(source_db_path) != source_index_before:
        raise ValueError("复制期间原库变化，索引快照不一致。")
    retriever.DB_DIR = db_path  # 只改变本次评测进程的单例路径，不写配置/业务源码。
    protected_files = [ROOT / "data/processed" / f for f in ("products.jsonl", "chunks.jsonl")]
    protected_files += [eval_dir / f for f in ("questions.jsonl", "qrels.json", "manifest.json")]
    protected_files += [dataset_dir / f for f in ("questions.jsonl", "qrels.json", "manifest.json")]
    protected_files += [ROOT / f for f in ("server/rag/retriever.py", "server/agent/orchestrator.py",
                                          "server/config/settings.py", "server/rag/embedding.py", "server/rag/lexical.py")]
    protected_before = {str(p.relative_to(ROOT)): sha256(p) for p in protected_files}
    previous_runs_before = directory_hashes(eval_dir / "runs")
    snapshot_at_copy = directory_hashes(db_path)
    client, ef = retriever._get_client()
    collection = client.get_collection("products", embedding_function=ef)
    validate_products(collection.get(include=["documents", "metadatas"]), products)
    if ef._model.max_seq_length != 512:
        raise ValueError("实际embedding长度不是512。")
    ef(["商品检索评测模型预热"])
    ranker = retriever._get_reranker()
    if ranker.max_length != 512:
        raise ValueError("实际精排长度不是512。")
    ranker.predict([("商品检索评测模型预热", "商品介绍评测预热")])
    # 通用非测试query初始化副本的检索结构，排除在正式30题评分和计时之外。
    # 原预热：retriever.search_products("商品检索评测模型预热", n_results=10)
    warmup_search = retriever.search_products_hybrid if is_hybrid else retriever.search_products
    warmup_search("商品检索评测模型预热", n_results=10)
    index_before = directory_hashes(db_path)
    print(f"商品索引核验通过：{collection.count()}个商品；{args.variant}粗召回Top10，精排Top5；开始{len(questions)}题。", flush=True)
    rows = []
    for i, question in enumerate(questions, 1):
        query = question["query"]
        start = time.perf_counter()
        stages = {name: [] for name in stage_names}
        trace, elapsed, error = {}, {}, None
        try:
            # 忠实复用普通retrieve的商品半段，禁止用gold product_id构造过滤条件。
            expanded_query, alias_hit = retriever._expand_aliases(query)
            detected_subcategory = None if alias_hit else retriever._detect_subcategory(query)
            where = {"sub_category": detected_subcategory} if detected_subcategory else None
            trace = {"expanded_query": expanded_query, "alias_hit": alias_hit, "where": where,
                     "dominant_category_filter_applied": not alias_hit and not where}
            retriever._embedding_cache.clear()
            dense_start = time.perf_counter()
            if is_hybrid:
                recalled = retriever.search_products_hybrid(expanded_query, n_results=10, where=where, return_trace=True)
                dense = recalled["dense"]
                coarse = recalled["products"]
                stages["bm25"] = deepcopy(recalled["bm25"])
                stages["rrf"] = deepcopy(coarse)
                trace["hybrid_fallback_error"] = recalled["fallback_error"]
            else:
                # 原Dense查询保留，关闭开关时完全复用。
                dense = retriever.search_products(expanded_query, n_results=10, where=where)
                coarse = dense
            elapsed["hybrid_recall_ms" if is_hybrid else "dense_ms"] = (time.perf_counter() - dense_start) * 1000
            stages["dense"] = deepcopy(dense)
            # 原后置规则：输入dense；Hybrid只替换候选，品类规则本身不变。
            filtered = retriever._filter_by_dominant_subcategory(coarse) if not alias_hit and not where else coarse
            stages["after_category_filter"] = deepcopy(filtered)
            rerank_start = time.perf_counter()
            final = retriever.rerank(query, filtered, text_key="search_text", top_k=5) if len(filtered) > 1 else filtered[:5]
            elapsed["rerank_ms"] = (time.perf_counter() - rerank_start) * 1000
            stages["reranked"] = final
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            stages = {name: [] for name in stage_names}
        elapsed["product_pipeline_ms"] = (time.perf_counter() - start) * 1000
        metrics = {stage: stage_scores([p["id"] for p in values], question["relevant_product_ids"], stage)
                   for stage, values in stages.items()}
        row = {**question, "trace": trace, "stages": stages, "metrics": metrics, "timing": elapsed, "error": error}
        rows.append(row)
        print(f"[{i:02d}/{len(questions)}] {question['query_id']} Dense R@10={metrics['dense']['recall@10']:.3f} "
              f"Final R@5={metrics['reranked']['recall@5']:.3f} P@5={metrics['reranked']['precision@5']:.3f}"
              + (f" ERROR {error}" if error else ""), flush=True)
    metrics = aggregate(rows)
    verification = verify_scores(rows, qrels, metrics)
    index_after = directory_hashes(db_path)
    protected_after = {str(p.relative_to(ROOT)): sha256(p) for p in protected_files}
    if (index_before != index_after or source_index_before != directory_hashes(source_db_path)
            or protected_before != protected_after
            or previous_runs_before != directory_hashes(eval_dir / "runs")):
        raise ValueError("源文件、原实验结果或索引变化，不发布本次基线。")
    grouped = {}
    for field in ("category", "query_style", "question_type"):
        groups = defaultdict(list)
        for row in rows:
            groups[row[field]].append(row)
        grouped[field] = {key: {"questions": len(values), "metrics": aggregate(values)} for key, values in groups.items()}
    summary = {
        # 原固定实验名："experiment": EXPERIMENT
        "experiment": experiment, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": DATASET_VERSION, "question_count": len(rows),
        "successful_queries": sum(row["error"] is None for row in rows),
        "failed_queries": sum(row["error"] is not None for row in rows),
        "metrics": metrics, "aggregation": "macro_mean_over_all_queries", "by_group": grouped,
        "precision_gold_ceiling": {f"precision@{k}": fmean(min(k, len(q["relevant_product_ids"])) / k for q in questions) for k in (3, 5, 10)},
        "conditions": {"collection": "products", "collection_count": collection.count(), "db_path": str(db_path),
            "source_db_path": str(source_db_path), "isolated_index_snapshot": True,
            "embedding_model": retriever.EMBEDDING_MODEL, "embedding_max_tokens": 512,
            "reranker_model": retriever.RERANKER_MODEL, "reranker_max_tokens": ranker.max_length,
            "alias_expansion": True, "query_derived_subcategory_filter": True, "dominant_category_filter": True,
            "coarse_candidate_budget": 10, "rerank_candidate_budget": 10, "final_product_limit": 5,
            # 原BM25/RRF固定False，现由显式variant控制；其余协议固定。
            "bm25": is_hybrid, "rrf": is_hybrid, "llm_query_rewrite": False, "remote_llm_calls": 0,
            "chunk_retrieval": False, "query_embedding_cache": False, "retrieval_result_cache": False},
        "dataset_sha256": dataset_manifest["evaluation_sha256"], "source_sha256": parent_manifest["source_sha256"],
        "versions": {name: version(name) for name in ("chromadb", "sentence-transformers", "transformers", "torch", "numpy")},
        "collection_configuration": collection.configuration_json, "index_files_unchanged": True,
        "index_sha256_before": index_before, "index_sha256_after": index_after,
        "protected_files_unchanged": True, "protected_file_sha256_before": protected_before,
        "protected_file_sha256_after": protected_after, "previous_runs_unchanged": True,
        "previous_runs_sha256": previous_runs_before,
        "source_index_sha256_before": source_index_before,
        "source_index_sha256_after": directory_hashes(source_db_path),
        "source_index_unchanged_during_official_run": True,
        "index_warmup": {"query": "商品检索评测模型预热", "excluded_from_metrics": True,
                         "snapshot_at_copy": snapshot_at_copy, "snapshot_after_warmup": index_before},
    }
    if is_hybrid:
        summary["lexical"] = {"tokenizer": retriever.TOKENIZER_VERSION,
            "bm25_k1": retriever.BM25_K1, "bm25_b": retriever.BM25_B, "rrf_k": retriever.RRF_K,
            "route_weights": [1, 1], "corpus_sha256": retriever._get_bm25_index()[1],
            "route_candidate_budget": 10, "fusion_candidate_budget": 10,
            "fallback_queries": [r["query_id"] for r in rows if r["trace"].get("hybrid_fallback_error")]}
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "summary.json", summary)
    write_json(output_dir / "metrics_validation.json", verification)
    diagnostics = diagnose_stages(rows)
    write_json(output_dir / "diagnostics.json", diagnostics)
    (output_dir / "retrieval_results.jsonl").write_bytes(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8"))
    with (output_dir / "per_query.csv").open("x", encoding="utf-8-sig", newline="") as file:
        fields = ["query_id", "category", "query_style", "gold_count", "dense_recall@10", "dense_precision@10",
                  "final_recall@3", "final_precision@3", "final_recall@5", "final_precision@5",
                  "dense_ids", "filtered_ids", "final_ids", "expanded_query", "where", "elapsed_ms", "error", "query"]
        writer = csv.writer(file)
        writer.writerow(fields)
        for row in rows:
            writer.writerow([row["query_id"], row["category"], row["query_style"], len(row["relevant_product_ids"]),
                *row["metrics"]["dense"].values(), *row["metrics"]["reranked"].values(),
                *("|".join(p["id"] for p in row["stages"][stage]) for stage in ("dense", "after_category_filter", "reranked")),
                row["trace"].get("expanded_query", ""), json.dumps(row["trace"].get("where"), ensure_ascii=False),
                row["timing"]["product_pipeline_ms"], row["error"] or "", row["query"]])
    lines = ["# Dense＋BM25＋RRF商品召回实测" if is_hybrid else "# 未加入BM25的商品检索基线", "",
        f"固定{len(rows)}题，商品身份定位任务；成功{summary['successful_queries']}题、失败{summary['failed_queries']}题。", "",
        "| 阶段 | Recall | Precision |", "|---|---:|---:|"]
    displayed = [("dense", 10, "Dense支路Top10")]
    if is_hybrid:
        displayed += [("bm25", 10, "BM25支路Top10"), ("rrf", 10, "RRF融合Top10")]
    displayed += [("after_category_filter", 10, "品类规则后候选（最多10）"),
                  ("reranked", 3, "精排后Top3"), ("reranked", 5, "精排后Top5")]
    for stage, k, label in displayed:
        lines.append(f"| {label} | {metrics[stage][f'recall@{k}']:.2%} | {metrics[stage][f'precision@{k}']:.2%} |")
    lines += ["", "指标按题取平均；Precision分母固定为K，实际候选不足K也不缩小分母。失败题记0。",
        "20题有1个目标商品，10题有2个，合计40条商品相关标注、27个不同目标商品。",
        "所以平均Precision@3/@5/@10的标注上限分别是44.44%/26.67%/13.33%。", "",
        "## 任务边界", "",
        "原30题用于FAQ/评价取证。本实验保持问题原文，使用已有target_product_ids派生独立product_id qrels，评价能否定位问题所指的商品。",
        "这套标注不是所有满足预算/规格/偏好的商品推荐集合，也不是专门覆盖精确型号与SKU的BM25测试集；后续新增题应另建数据集并同时重测两组。",
        "原chunk题集和qrels未改。商品级分数不能与之前chunk级分数直接对比。", "",
        "## 固定条件", "",
        f"- 评测副本：`{db_path}`，products集合，100条商品；search_text含当前SKU摘要。",
        f"- 来源库：`{source_db_path}`；完整复制后只在副本上查询。",
        f"- Embedding：`{retriever.EMBEDDING_MODEL}`，512 token。",
        f"- 精排：`{retriever.RERANKER_MODEL}`，512 token，问题使用原query，文档使用完整search_text。",
        "- 复用在线普通商品路径的别名扩展、query检测品类过滤、多数投票品类规则；gold商品ID仅评分，不参与过滤。",
        "- 粗召回最多10个商品，精排输入最多10个，最终最多5个；同时计算Top3。",
        (f"- 两路各取10，按商品ID去重，RRF k={retriever.RRF_K}等权融合后截10；k1={retriever.BM25_K1}、b={retriever.BM25_B}，tokenizer={retriever.TOKENIZER_VERSION}。" if is_hybrid else "- BM25/RRF未启用。"),
        "- 不调用LLM改写、场景分支、排除过滤、chunk召回或答案生成。",
        "- 模型预热后测量，每题清空query embedding缓存；时间仅作本机观察，不属于完整接口响应时间。",
        "- 正式副本评测期间，来源库、在线代码、原数据/题集和之前实验文件SHA256保持一致。",
        "- Fraction独立复算全部阶段与逐题指标一致。", "", "## 分组结果", "",
        "| 查询形式 | 题数 | Dense Recall@10 | 精排Recall@5 | 精排Precision@5 |", "|---|---:|---:|---:|---:|"]
    for group, values in grouped["query_style"].items():
        scores = values["metrics"]
        lines.append(f"| {group} | {values['questions']} | {scores['dense']['recall@10']:.2%} | {scores['reranked']['recall@5']:.2%} | {scores['reranked']['precision@5']:.2%} |")
    lines += ["", "## 待检查案例", ""]
    missing = [row for row in rows if row["metrics"]["reranked"]["recall@5"] < 1]
    for row in missing:
        lines.append(f"- {row['query_id']}：{row['query']}；gold={','.join(row['relevant_product_ids'])}；最终={','.join(p['id'] for p in row['stages']['reranked'])}。")
    if not missing:
        lines.append("本题集最终Top5均找全目标商品，后续应关注排名与更丰富的独立测试题，不能以此断言所有商品请求都表现良好。")
    lines += ["", "## 后续BM25对比", "",
        "保持同一题集、商品文本、模型、别名/品类规则与精排候选预算；在商品粗召回层加入BM25和RRF，再对比候选覆盖与精排结果。",
        "若提高了精排输入数量，应另报候选预算变化，避免把更多候选带来的收益归因于BM25。", "",
        "复现使用新结果目录：", "", "```powershell",
        f".venv\\Scripts\\python.exe -m data.scripts.evaluate_product_retrieval --variant {args.variant} --output-dir data/eval/runs/{experiment}_repeat",
        "```", "", "## 准备阶段记录", "",
        "首次准备直接查询来源库时，Chroma改写了一份HNSW length.bin，哈希保护触发，未发布该次结果。",
        "SQLite、ready标记、商品/片段文本和之前实验结果未改变。随后改用独立副本；正式结果仅来自副本评测。",
        "变化记录见 data/eval/builds/product_baseline_preflight_20261013/incident.json。", ""]
    (output_dir / "report.md").write_bytes(("\n".join(lines) + render_diagnostics(diagnostics)).encode("utf-8"))
    print(json.dumps({"metrics": metrics, "successful_queries": summary["successful_queries"],
        "failed_queries": summary["failed_queries"], "output_dir": str(output_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
