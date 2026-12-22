"""导出真实 Chroma 片段召回并计算 Recall/Precision，不修改索引。

用法：python -m data.scripts.evaluate_retrieval
结果默认保存到 data/eval/runs/baseline_no_product_name。
商品名前缀B：python -m data.scripts.evaluate_retrieval --variant product_name
"""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import fmean
import time


ROOT = Path(__file__).resolve().parents[2]
METRICS = ("recall@5", "precision@5", "recall@8", "precision@8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value):
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def score_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> dict:
    """按固定K计算精确率；失败/空返回也记0，不丢掉题目。"""
    if k <= 0 or not relevant_ids:
        raise ValueError("K必须为正，且每题至少有一个相关片段。")
    if len(set(retrieved_ids)) != len(retrieved_ids):
        raise ValueError("召回结果包含重复ID，不能重复计分。")
    gold = set(relevant_ids)
    hits = len(set(retrieved_ids[:k]) & gold)
    return {f"recall@{k}": hits / len(gold), f"precision@{k}": hits / k}


def macro_scores(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("评测结果为空。")
    return {metric: fmean(row["metrics"][metric] for row in rows) for metric in METRICS}


def validate_dataset(eval_dir: Path):
    manifest = read_json(eval_dir / "manifest.json")
    questions = read_jsonl(eval_dir / "questions.jsonl")
    qrels = read_json(eval_dir / "qrels.json")
    for filename, expected in manifest["evaluation_sha256"].items():
        if sha256(eval_dir / filename) != expected:
            raise ValueError(f"固定评测集已变化：{filename}，请建立新数据集版本。")
    for filename, expected in manifest["source_sha256"].items():
        if sha256(ROOT / "data" / "processed" / filename) != expected:
            raise ValueError(f"基线处理数据已变化：{filename}。")
    ids = [q["query_id"] for q in questions]
    if not ids or len(ids) != len(set(ids)) or len(ids) != manifest["question_count"]:
        raise ValueError("问题数量或ID不符合清单。")
    if set(qrels) != set(ids):
        raise ValueError("问题与qrels的ID不一致。")
    for q in questions:
        expected = {cid: 1 for cid in q["relevant_chunk_ids"]}
        if not expected or qrels[q["query_id"]] != expected:
            raise ValueError(f"相关标注不一致：{q['query_id']}。")
    return manifest, questions, qrels


def validate_index_documents(stored: dict, source_chunks: list[dict]):
    """证明A库编码文本就是当前原始content，防止误测已增强或不完整的库。"""
    source = {c["chunk_id"]: c for c in source_chunks}
    if len(stored["documents"]) != len(stored["ids"]) or len(stored["metadatas"]) != len(stored["ids"]):
        raise ValueError("索引ID、文本和metadata数组长度不一致，不能逐项核验。")
    if len(stored["ids"]) != len(source) or set(stored["ids"]) != set(source):
        raise ValueError("索引片段集合与基线语料不一致。")
    for cid, document, metadata in zip(stored["ids"], stored["documents"], stored["metadatas"]):
        expected = source[cid]
        if document != expected["content"]:
            raise ValueError(f"索引文本与原content不同：{cid}，不能作为无前缀基线。")
        if (metadata or {}).get("product_id") != expected["product_id"] or (metadata or {}).get("type") != expected["type"]:
            raise ValueError(f"索引商品归属或类型不一致：{cid}。")


def validate_comparison_conditions(a: dict, b: dict):
    """只允许库路径及商品名前缀标志不同，禁止同时改变检索条件。"""
    for field in ("collection", "collection_count", "collection_metadata", "embedding_model",
                  "embedding_max_tokens", "query_preprocessing", "where", "n_results",
                  "rerank", "retrieval_result_cache", "query_embedding_cache", "remote_llm_calls"):
        if field not in a or field not in b or a[field] != b[field]:
            raise ValueError(f"A/B检索条件不同或缺失：{field}。")


def validate_variant_manifest(index_manifest: dict, baseline_summary: dict, dataset_manifest: dict):
    if (index_manifest.get("schema_version") != "chunk_product_name_v1"
            or index_manifest.get("collection") != "chunks"
            or index_manifest.get("chunks") != baseline_summary["conditions"]["collection_count"]):
        raise ValueError("B不是完整的商品名前缀chunks索引。")
    for field in ("dataset_version", "source_sha256"):
        if index_manifest.get(field) != baseline_summary[field] or index_manifest.get(field) != dataset_manifest[field]:
            raise ValueError(f"B/A/题集清单不一致：{field}。")
    if (index_manifest.get("dataset_sha256") != baseline_summary["dataset_sha256"]
            or index_manifest.get("dataset_sha256") != dataset_manifest["evaluation_sha256"]):
        raise ValueError("B的题集或qrels与基线不一致。")
    for field in ("embedding_model", "embedding_max_tokens"):
        if index_manifest.get(field) != baseline_summary["conditions"][field]:
            raise ValueError(f"B/A模型配置不一致：{field}。")
    if index_manifest.get("embedding_max_tokens") != 512 or index_manifest.get("versions") != baseline_summary["versions"]:
        raise ValueError("B输入长度或依赖版本与基线不同。")


def directory_hashes(path: Path) -> dict:
    return {str(p.relative_to(path)): sha256(p) for p in sorted(path.rglob("*")) if p.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["baseline", "product_name"], default="baseline")
    # 原默认路径（保留用于回退）：
    # parser.add_argument("--db-path", type=Path, default=ROOT / "data/vector_db/chroma_db_sku_v1")
    parser.add_argument("--db-path", type=Path)
    parser.add_argument("--eval-dir", type=Path, default=ROOT / "data/eval")
    # parser.add_argument("--output-dir", type=Path, default=ROOT / "data/eval/runs/baseline_no_product_name")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    is_b = args.variant == "product_name"
    experiment = "with_product_name" if is_b else "baseline_no_product_name"
    args.db_path = args.db_path or ROOT / ("data/vector_db/chroma_db_chunk_product_name_v1" if is_b else "data/vector_db/chroma_db_sku_v1")
    args.output_dir = args.output_dir or ROOT / "data/eval/runs" / experiment
    db_path, eval_dir, output_dir = args.db_path.resolve(), args.eval_dir.resolve(), args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError("结果目录已存在；使用新的 --output-dir 保留之前实验结果。")
    if not (db_path / "chroma.sqlite3").is_file():
        raise FileNotFoundError("基线数据库不存在，评测不会创建空数据库。")
    manifest, questions, qrels = validate_dataset(eval_dir)
    # 原A清单检查（现在仍由baseline分支执行）：
    # index_manifest = read_json(db_path / "sku_index_ready.json")
    # if (index_manifest.get("schema_version") != "sku_v1"
    #         or index_manifest.get("embedding_max_tokens") != 512
    #         or index_manifest.get("source_sha256") != manifest["source_sha256"]):
    #     raise ValueError("索引模型配置或构建数据与评测基线不一致。")
    source_chunks = read_jsonl(ROOT / "data/processed/chunks.jsonl")
    baseline_run = eval_dir / "runs/baseline_no_product_name"
    protected_paths = [ROOT / "data/processed" / f for f in ("products.jsonl", "chunks.jsonl")]
    protected_paths += [eval_dir / f for f in ("questions.jsonl", "qrels.json", "manifest.json")]
    if is_b:
        from data.scripts.build_chunk_product_name_index import READY_FILENAME, validate_prefixed_chunks
        index_manifest = read_json(db_path / READY_FILENAME)
        baseline_summary = read_json(baseline_run / "summary.json")
        validate_variant_manifest(index_manifest, baseline_summary, manifest)
        if {name: version(name) for name in baseline_summary["versions"]} != baseline_summary["versions"]:
            raise ValueError("实际依赖版本与A基线不同。")
        corpus_path = Path(index_manifest["corpus_path"])
        if sha256(corpus_path) != index_manifest["corpus_sha256"]:
            raise ValueError("B语料已不同于构建时。")
        variant_chunks = read_jsonl(corpus_path)
        validate_prefixed_chunks(source_chunks, variant_chunks, read_jsonl(ROOT / "data/processed/products.jsonl"))
        source_chunks = variant_chunks
        protected_paths.append(corpus_path)
        a_db_path = Path(index_manifest["baseline_db_path"]).resolve()
        index_a_before = directory_hashes(a_db_path)
        if index_a_before != baseline_summary["index_sha256_after"]:
            raise ValueError("A索引已不同于基线测量版本。")
        baseline_results_before = directory_hashes(baseline_run)
    else:
        index_manifest = read_json(db_path / "sku_index_ready.json")
        if (index_manifest.get("schema_version") != "sku_v1"
                or index_manifest.get("embedding_max_tokens") != 512
                or index_manifest.get("source_sha256") != manifest["source_sha256"]):
            raise ValueError("索引模型配置或构建数据与评测基线不一致。")
    protected_before = {str(p): sha256(p) for p in protected_paths}
    for protected in [db_path, *protected_paths, *([a_db_path, baseline_run] if is_b else [])]:
        if (output_dir == protected or output_dir in protected.parents or protected in output_dir.parents):
            raise ValueError("输出目录不能覆盖或嵌入语料、索引、基线结果。")
    if not output_dir.is_relative_to(ROOT):
        raise ValueError("评测输出目录必须在项目工作区。")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
    import chromadb
    from server.rag.embedding import create_embedding_function

    # index_before = {str(path.relative_to(db_path)): sha256(path) for path in db_path.rglob("*") if path.is_file()}
    index_before = directory_hashes(db_path)
    embedding_model = index_manifest["embedding_model"]
    ef = create_embedding_function(embedding_model, sku_enhanced=True)
    if ef._model.max_seq_length != 512:
        raise ValueError("实际Embedding输入长度不是基线的512 token。")
    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_collection("chunks", embedding_function=ef)
    # 原A文档检查（source_chunks默认仍为原语料）：
    # validate_index_documents(collection.get(include=["documents", "metadatas"]),
    #     read_jsonl(ROOT / "data/processed/chunks.jsonl"))
    stored = collection.get(include=["documents", "metadatas"])
    validate_index_documents(stored, source_chunks)
    conditions = {"db_path": str(db_path), "collection": "chunks", "collection_count": collection.count(),
        "collection_metadata": collection.metadata, "embedding_model": embedding_model,
        "embedding_max_tokens": ef._model.max_seq_length, "query_preprocessing": "none",
        "where": None, "n_results": 8, "rerank": False, "retrieval_result_cache": False,
        "query_embedding_cache": False, "remote_llm_calls": 0, "chunk_product_name_prefix": is_b}
    if is_b:
        validate_comparison_conditions(baseline_summary["conditions"], conditions)
        a_collection = chromadb.PersistentClient(path=str(a_db_path)).get_collection("chunks", embedding_function=None)
        if (collection.configuration_json != index_manifest["collection_configuration"]
                or collection.configuration_json != a_collection.configuration_json):
            raise ValueError("B集合配置与构建记录或A不一致。")
        a_stored = a_collection.get(include=["metadatas"])
        if dict(zip(stored["ids"], stored["metadatas"])) != dict(zip(a_stored["ids"], a_stored["metadatas"])):
            raise ValueError("B的metadata与A不一致。")
    # print(f"索引核验完成：{collection.count()}条原content，模型{embedding_model}，512 token。", flush=True)
    print(f"索引{args.variant}核验完成：{collection.count()}条，模型{embedding_model}，512 token。", flush=True)

    # 模型预热单独执行；不改变测试query，也不预填召回缓存。
    # 原Embedding预热：ef(["检索评测模型预热"])
    warmup_embedding = ef(["检索评测模型预热"])[0]
    index_initialization = None
    if is_b:
        # B首次query可能初始化HNSW；先检索预热，再对正式30题做文件哈希保护。
        # 丢弃预热结果，不使用测试query/gold，不把这次调用纳入评分或计时。
        initialization_before = index_before
        collection.query(query_embeddings=[warmup_embedding], n_results=8,
            include=["documents", "metadatas", "distances"])
        index_before = directory_hashes(db_path)
        validate_index_documents(collection.get(include=["documents", "metadatas"]), source_chunks)
        index_initialization = {"retrieval_warmup_calls": 1, "query": "检索评测模型预热",
            "excluded_from_metrics": True, "index_sha256_before": initialization_before,
            "index_sha256_after": index_before,
            "new_files": sorted(set(index_before) - set(initialization_before)),
            "existing_files_unchanged": all(index_before.get(f) == h for f, h in initialization_before.items())}
        if not index_initialization["existing_files_unchanged"]:
            raise ValueError("初始化索引改变了已有数据文件，请核查后再评测。")
        print(f"B检索预热完成，新增{len(index_initialization['new_files'])}个索引文件；开始正式30题。", flush=True)
    results, run = [], {}
    for i, q in enumerate(questions, 1):
        start = time.perf_counter()
        retrieved, error = [], None
        try:
            embedding = ef([q["query"]])[0]
            # 不使用商品ID、类别、FAQ/review标签作过滤；与search_chunks相同的Chroma API。
            response = collection.query(
                query_embeddings=[embedding], n_results=8,
                include=["documents", "metadatas", "distances"],
            )
            ids = response["ids"][0]
            if len(ids) != 8 or len(set(ids)) != 8:
                raise ValueError("当前892条语料应返回8条不同片段。")
            for rank, cid in enumerate(ids, 1):
                metadata = response["metadatas"][0][rank - 1] or {}
                retrieved.append({
                    "rank": rank, "chunk_id": cid,
                    "product_id": metadata.get("product_id"), "type": metadata.get("type"),
                    "distance": float(response["distances"][0][rank - 1]),
                    "content": response["documents"][0][rank - 1],
                    "is_relevant": cid in qrels[q["query_id"]],
                })
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            retrieved = []
        elapsed_ms = (time.perf_counter() - start) * 1000
        retrieved_ids = [c["chunk_id"] for c in retrieved]
        metrics = {**score_at_k(retrieved_ids, q["relevant_chunk_ids"], 5),
                   **score_at_k(retrieved_ids, q["relevant_chunk_ids"], 8)}
        results.append({
            "query_id": q["query_id"], "query": q["query"], "category": q["category"],
            "question_type": q["question_type"], "query_style": q["query_style"],
            "relevant_chunk_ids": q["relevant_chunk_ids"], "retrieved": retrieved,
            "metrics": metrics, "elapsed_ms": elapsed_ms, "error": error,
        })
        if retrieved:
            # rank分数保留Chroma实际顺序，包括距离相同的情况；原distance另存。
            run[q["query_id"]] = {c["chunk_id"]: float(9 - c["rank"]) for c in retrieved}
        print(f"[{i:02d}/{len(questions)}] {q['query_id']} R@5={metrics['recall@5']:.3f} P@5={metrics['precision@5']:.3f}" + (f" ERROR {error}" if error else ""), flush=True)

    # index_after = {str(path.relative_to(db_path)): sha256(path) for path in db_path.rglob("*") if path.is_file()}
    index_after = directory_hashes(db_path)
    protected_after = {str(p): sha256(p) for p in protected_paths}
    if protected_before != protected_after or index_before != index_after:
        raise ValueError("评测期间原文件或索引变化，不发布本次结果。")
    if is_b and (directory_hashes(a_db_path) != index_a_before
                 or directory_hashes(baseline_run) != baseline_results_before):
        raise ValueError("评测期间A索引或基线结果变化，不发布本次结果。")
    scores = macro_scores(results)
    groups = {}
    for field in ("question_type", "category", "query_style"):
        grouped = defaultdict(list)
        for row in results:
            grouped[row[field]].append(row)
        groups[field] = {key: {"questions": len(rows), **macro_scores(rows)} for key, rows in grouped.items()}
    summary = {
        # 原固定实验名："experiment": "baseline_no_product_name",
        "experiment": experiment, "dataset_version": manifest["dataset_version"],
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "question_count": len(results), "successful_queries": sum(r["error"] is None for r in results),
        "failed_queries": sum(r["error"] is not None for r in results),
        "metrics": scores, "aggregation": "macro_mean_over_all_queries", "by_group": groups,
        "precision_gold_ceiling": {f"precision@{k}": fmean(min(k, len(q["relevant_chunk_ids"])) / k for q in questions) for k in (5, 8)},
        # 原conditions字段与默认值保持；新增显式B标志，统一在查询前核验。
        # "conditions": {"db_path": str(db_path), "collection": "chunks", "collection_count": collection.count(),
        #     "collection_metadata": collection.metadata, "embedding_model": embedding_model,
        #     "embedding_max_tokens": ef._model.max_seq_length, "query_preprocessing": "none",
        #     "where": None, "n_results": 8, "rerank": False, "retrieval_result_cache": False,
        #     "query_embedding_cache": False, "remote_llm_calls": 0, "chunk_product_name_prefix": False},
        "conditions": conditions,
        "dataset_sha256": manifest["evaluation_sha256"], "source_sha256": manifest["source_sha256"],
        "versions": {name: version(name) for name in ("chromadb", "sentence-transformers", "transformers", "torch", "numpy")},
        "index_files_unchanged": index_before == index_after,
        "index_sha256_before": index_before, "index_sha256_after": index_after,
        "queries_with_no_relevant_top5": [r["query_id"] for r in results if r["metrics"]["recall@5"] == 0],
        "queries_with_full_recall_top5": [r["query_id"] for r in results if r["metrics"]["recall@5"] == 1],
        "queries_with_no_relevant_top8": [r["query_id"] for r in results if r["metrics"]["recall@8"] == 0],
    }
    summary["protected_files_unchanged"] = protected_before == protected_after
    summary["protected_file_sha256_before"] = protected_before
    summary["protected_file_sha256_after"] = protected_after
    if is_b:
        summary.update({"variant_corpus_sha256": index_manifest["corpus_sha256"],
            "variant_corpus_path": str(corpus_path), "collection_configuration": collection.configuration_json,
            "baseline_results_unchanged": True, "index_a_unchanged": True,
            "baseline_results_sha256": baseline_results_before, "index_a_sha256": index_a_before,
            "index_initialization": index_initialization})
    # output_dir.mkdir(parents=True)
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "summary.json", summary)
    write_json(output_dir / "run.json", run)
    (output_dir / "retrieval_results.jsonl").write_bytes(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results).encode("utf-8"))
    with (output_dir / "per_query.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["query_id", "category", "question_type", "query_style", "gold_count", *METRICS, "elapsed_ms", "error", "query", "retrieved_ids"])
        for row in results:
            writer.writerow([row["query_id"], row["category"], row["question_type"], row["query_style"],
                len(row["relevant_chunk_ids"]), *(row["metrics"][m] for m in METRICS), row["elapsed_ms"],
                row["error"] or "", row["query"], "|".join(c["chunk_id"] for c in row["retrieved"])])
    print(json.dumps({"metrics": scores, "failed_queries": summary["failed_queries"],
        "index_files_unchanged": summary["index_files_unchanged"], "output_dir": str(output_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
