"""为商品名前缀实验构建独立语料和chunks索引B，禁止覆盖已有输出。

用法：python -m data.scripts.build_chunk_product_name_index
本脚本不修改clean/ingest、在线配置或索引A，也不执行查询评测。
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path

from data.scripts.evaluate_retrieval import (
    ROOT, read_json, read_jsonl, sha256, validate_dataset,
    validate_index_documents, write_json,
)


SCHEMA_VERSION = "chunk_product_name_v1"
READY_FILENAME = "chunk_product_name_index_ready.json"


def build_prefixed_chunks(chunks: list[dict], products: list[dict]) -> list[dict]:
    """唯一实验变量是content前缀；其余字段和原记录顺序完整保留。"""
    if not chunks or not products:
        raise ValueError("商品和片段不能为空。")
    names = {}
    for product in products:
        pid, name = product["product_id"], product.get("name")
        if pid in names or not isinstance(name, str) or not name.strip():
            raise ValueError(f"商品ID重复或名称为空：{pid}。")
        if "\n" in name or "\r" in name:
            raise ValueError(f"商品名称含换行：{pid}。")
        names[pid] = name
    result, seen = [], set()
    for chunk in chunks:
        cid, pid, content = chunk["chunk_id"], chunk["product_id"], chunk.get("content")
        if cid in seen or pid not in names or not isinstance(content, str) or not content.strip():
            raise ValueError(f"片段ID重复、商品缺失或正文无效：{cid}。")
        seen.add(cid)
        result.append({**chunk, "content": f"商品：{names[pid]}\n{content}"})
    return result


def validate_prefixed_chunks(source: list[dict], variant: list[dict], products: list[dict]):
    expected = build_prefixed_chunks(source, products)
    if variant != expected:
        raise ValueError("B语料必须仅增加商品名前缀，保持全部其他字段和顺序。")


def validate_output_paths(source_path: Path, baseline_db: Path, corpus_path: Path,
                          db_path: Path, report_dir: Path):
    protected = [source_path.resolve(), baseline_db.resolve()]
    outputs = [corpus_path.resolve(), db_path.resolve(), report_dir.resolve()]
    for path in outputs:
        if not path.is_relative_to(ROOT.resolve()):
            raise ValueError("输出路径必须位于项目工作区。")
        if any(path == p or path in p.parents or p in path.parents for p in protected):
            raise ValueError("输出路径不能与原语料或索引A重叠。")
        if path.exists():
            raise FileExistsError(f"输出已存在，禁止覆盖，请使用新路径：{path}。")
    for i, path in enumerate(outputs):
        for other in outputs[i + 1:]:
            if path == other or path in other.parents or other in path.parents:
                raise ValueError("新语料、索引和报告路径不能互相重叠。")


def directory_hashes(path: Path) -> dict:
    return {str(p.relative_to(path)): sha256(p)
            for p in sorted(path.rglob("*")) if p.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-db", type=Path, default=ROOT / "data/vector_db/chroma_db_sku_v1")
    parser.add_argument("--corpus-path", type=Path, default=ROOT / "data/processed/chunks_with_product_name.jsonl")
    parser.add_argument("--db-path", type=Path, default=ROOT / "data/vector_db/chroma_db_chunk_product_name_v1")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "data/eval/builds/chunk_product_name_v1")
    args = parser.parse_args()
    baseline_db, corpus_path, db_path, report_dir = (
        p.resolve() for p in (args.baseline_db, args.corpus_path, args.db_path, args.report_dir))
    source_path = ROOT / "data/processed/chunks.jsonl"
    products_path = ROOT / "data/processed/products.jsonl"
    eval_dir = ROOT / "data/eval"
    baseline_run = eval_dir / "runs/baseline_no_product_name"
    validate_output_paths(source_path, baseline_db, corpus_path, db_path, report_dir)
    dataset_manifest, _, _ = validate_dataset(eval_dir)
    baseline_summary = read_json(baseline_run / "summary.json")
    baseline_ready = read_json(baseline_db / "sku_index_ready.json")
    if not (baseline_db / "chroma.sqlite3").is_file():
        raise FileNotFoundError("索引A不存在，不创建空基线库。")
    if (baseline_ready.get("schema_version") != "sku_v1"
            or baseline_ready.get("source_sha256") != dataset_manifest["source_sha256"]
            or baseline_summary["source_sha256"] != dataset_manifest["source_sha256"]
            or baseline_summary["dataset_sha256"] != dataset_manifest["evaluation_sha256"]):
        raise ValueError("A索引、基线结果和固定评测集不一致。")
    model_name = baseline_ready["embedding_model"]
    max_tokens = baseline_ready["embedding_max_tokens"]
    if (model_name != baseline_summary["conditions"]["embedding_model"]
            or max_tokens != 512 or max_tokens != baseline_summary["conditions"]["embedding_max_tokens"]):
        raise ValueError("Embedding模型或输入长度与基线不一致。")
    versions = {name: version(name) for name in baseline_summary["versions"]}
    if versions != baseline_summary["versions"]:
        raise ValueError("核心依赖版本与基线不同，请先恢复相同环境。")
    index_before = directory_hashes(baseline_db)
    if index_before != baseline_summary["index_sha256_after"]:
        raise ValueError("索引A已不同于基线测量时的版本。")
    protected_paths = [products_path, source_path, *(eval_dir / f for f in (
        "questions.jsonl", "qrels.json", "manifest.json"))]
    protected_before = {str(p.relative_to(ROOT)): sha256(p) for p in protected_paths}
    baseline_results_before = directory_hashes(baseline_run)
    products, source = read_jsonl(products_path), read_jsonl(source_path)
    variant = build_prefixed_chunks(source, products)

    # 本机已有模型缓存；只离线编码，不请求LLM或下载模型。
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    import chromadb
    # Chroma 0.6.3的Interface序列化会保留错误_type；直接恢复A已保存的配置类型。
    # from chromadb.api.configuration import CollectionConfiguration, HNSWConfiguration
    from chromadb.api.configuration import CollectionConfigurationInternal
    import numpy as np
    from server.rag.embedding import create_embedding_function

    ef = create_embedding_function(model_name, sku_enhanced=True)
    if ef._model.max_seq_length != max_tokens:
        raise ValueError("实际Embedding输入长度与A不一致。")
    a_client = chromadb.PersistentClient(path=str(baseline_db))
    a_collection = a_client.get_collection("chunks", embedding_function=ef)
    stored_a = a_collection.get(include=["documents", "metadatas"])
    validate_index_documents(stored_a, source)
    if (a_collection.count() != baseline_summary["conditions"]["collection_count"]
            or a_collection.metadata != baseline_summary["conditions"]["collection_metadata"]):
        raise ValueError("A集合的数量或metadata与基线不同。")
    metadata_by_id = dict(zip(stored_a["ids"], stored_a["metadatas"]))
    config_a = a_collection.configuration_json
    # hnsw_parameters = {k: v for k, v in config_a["hnsw_configuration"].items() if k != "_type"}
    # configuration = CollectionConfiguration(HNSWConfiguration(**hnsw_parameters))
    configuration = CollectionConfigurationInternal.from_json(config_a)
    tokenizer = ef._model.tokenizer
    def lengths(records):
        return [len(tokens) for tokens in tokenizer(
            [c["content"] for c in records], truncation=False, add_special_tokens=True)["input_ids"]]
    lengths_a, lengths_b = lengths(source), lengths(variant)
    token_stats = {
        "includes_special_tokens": True, "embedding_max_tokens": max_tokens,
        "a_max_tokens": max(lengths_a), "b_max_tokens": max(lengths_b),
        "a_over_limit": sum(n > max_tokens for n in lengths_a),
        "b_over_limit": sum(n > max_tokens for n in lengths_b),
        "b_over_limit_chunk_ids": [c["chunk_id"] for c, n in zip(variant, lengths_b) if n > max_tokens],
    }
    print(f"A和题集核验通过；将构建{len(variant)}条片段，仅增加商品名前缀。", flush=True)
    print(f"长度检查：A最大{max(lengths_a)}，B最大{max(lengths_b)}；B超512 token {token_stats['b_over_limit']}条。", flush=True)
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    # exclusive创建，即使文件在检查后出现，也不会覆盖。
    with corpus_path.open("x", encoding="utf-8", newline="\n") as file:
        for chunk in variant:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    validate_prefixed_chunks(source, read_jsonl(corpus_path), products)
    db_path.mkdir(parents=True, exist_ok=False)
    b_client = chromadb.PersistentClient(path=str(db_path))
    b_collection = b_client.create_collection("chunks", configuration=configuration,
        metadata=a_collection.metadata, embedding_function=ef)
    if b_collection.configuration_json != config_a:
        raise ValueError("B集合配置与A不一致，不发布ready标记。")
    # 与A原入库一样，一次按源JSONL顺序提交；只编码新的content。
    b_collection.upsert(ids=[c["chunk_id"] for c in variant],
        documents=[c["content"] for c in variant],
        metadatas=[metadata_by_id[c["chunk_id"]] for c in variant])
    stored_b = b_collection.get(include=["documents", "metadatas", "embeddings"])
    validate_index_documents(stored_b, variant)
    if b_collection.count() != len(variant):
        raise ValueError("B数量与语料不一致。")
    if dict(zip(stored_b["ids"], stored_b["metadatas"])) != metadata_by_id:
        raise ValueError("B的metadata与A不一致。")
    embeddings = np.asarray(stored_b["embeddings"])
    dimension = ef._model.get_sentence_embedding_dimension()
    if embeddings.shape != (len(variant), dimension) or not np.isfinite(embeddings).all():
        raise ValueError("向量数量、维度或数值异常。")
    index_after = directory_hashes(baseline_db)
    protected_after = {str(p.relative_to(ROOT)): sha256(p) for p in protected_paths}
    results_after = directory_hashes(baseline_run)
    if (index_before != index_after or protected_before != protected_after
            or baseline_results_before != results_after):
        raise ValueError("受保护的原数据、评测集、基线结果或A库已变化，不发布ready标记。")
    manifest = {
        "schema_version": SCHEMA_VERSION, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "chunk_product_name_prefix_only", "retrieval_run": False,
        "corpus_path": str(corpus_path), "corpus_sha256": sha256(corpus_path),
        "db_path": str(db_path), "baseline_db_path": str(baseline_db),
        "collection": "chunks", "chunks": len(variant), "chunk_type_counts": dict(Counter(c["type"] for c in variant)),
        "prefix_template": "商品：{products.name}\\n{original.content}",
        "name_source": "products.jsonl.name (unchanged full catalog name)",
        "embedding_model": model_name, "embedding_max_tokens": max_tokens, "embedding_dimension": dimension,
        "collection_metadata": b_collection.metadata, "collection_configuration": config_a,
        "insertion_order": "original chunks.jsonl order", "versions": versions,
        "dataset_version": dataset_manifest["dataset_version"],
        "dataset_sha256": dataset_manifest["evaluation_sha256"], "source_sha256": dataset_manifest["source_sha256"],
        "token_lengths": token_stats,
        "verification": {"only_content_prefix_changed": True, "chunk_ids_and_order_unchanged": True,
            "all_metadata_equal_to_a": True, "all_vectors_finite": True,
            "original_files_unchanged": True, "baseline_results_unchanged": True, "index_a_unchanged": True},
        "protected_file_sha256_before": protected_before, "protected_file_sha256_after": protected_after,
        "baseline_results_sha256_before": baseline_results_before, "baseline_results_sha256_after": results_after,
        "index_a_sha256_before": index_before, "index_a_sha256_after": index_after,
    }
    report_dir.mkdir(parents=True, exist_ok=False)
    write_json(report_dir / "manifest.json", manifest)
    report = (
        "# 商品名前缀实验：索引B构建报告\n\n"
        f"已构建{len(variant)}条独立片段（FAQ {manifest['chunk_type_counts']['faq']}条、评价{manifest['chunk_type_counts']['review']}条）。\n\n"
        "仅修改content为 `商品：{商品目录原始名称}\\n{原正文}`，未新增embedding_text或其他字段。\n"
        "chunk ID、记录顺序、question、answer、rating等字段保留；库内metadata逐ID与A完全相同。\n\n"
        f"- 新语料：`{corpus_path.relative_to(ROOT).as_posix()}`\n"
        f"- 独立B库：`{db_path.relative_to(ROOT).as_posix()}`，仅含chunks集合。\n"
        f"- 模型：`{model_name}`，{max_tokens} token，{dimension}维；依赖版本与集合配置与A一致。\n"
        f"- 长度（含特殊token）：A最大{max(lengths_a)}，B最大{max(lengths_b)}；B超上限{token_stats['b_over_limit']}条。\n\n"
        "原products.jsonl、chunks.jsonl、题集、qrels、基线结果和索引A的SHA256前后相同；完整哈希见manifest.json。\n\n"
        f"ready标记使用 `{READY_FILENAME}`，不会触发现有SKU索引激活逻辑；在线服务仍使用A。\n"
        "本次完成第三步构建与校验，尚未运行B的30题Recall/Precision；下一步使用固定题集和相同检索条件评测B。\n\n"
        "复现命令：`.venv\\Scripts\\python.exe -m data.scripts.build_chunk_product_name_index`。"
        "输出已存在时脚本会拒绝覆盖，复现实验应通过命令参数指定三个新的输出路径。\n"
    )
    (report_dir / "report.md").write_bytes(report.encode("utf-8"))
    pending = db_path / (READY_FILENAME + ".tmp")
    write_json(pending, manifest)
    pending.replace(db_path / READY_FILENAME)
    print(json.dumps({"corpus_path": str(corpus_path), "db_path": str(db_path),
        "chunks": len(variant), "verification": manifest["verification"], "report_dir": str(report_dir)},
        ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
