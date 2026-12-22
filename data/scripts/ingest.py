"""
数据入库脚本 — 把 products.jsonl 和 chunks.jsonl 灌进 Chroma 向量数据库

双 collection 设计：
- products collection：document 为 search_text（商品核心字段拼接），metadata 存商品属性
- chunks collection：FAQ/Review 独立存储，通过 product_id 关联商品
这样做是为了让商品向量聚焦核心语义，FAQ/评价作为补充信息按需拉取，避免噪声稀释检索精度。

用法：
    export DYLD_LIBRARY_PATH="/opt/homebrew/opt/expat/lib"
    cd rag-shopping-agent
    python -m data.scripts.ingest
"""

import json
import hashlib
import pathlib
import chromadb
# 原 Embedding 导入（实际构造统一到 server.rag.embedding）：
# from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from server.config.settings import EMBEDDING_MODEL as CONFIG_EMBEDDING_MODEL
# 原路径配置导入（保留用于回退）：
# from server.config.settings import VECTOR_DB_PATH
from server.config.settings import (
    LEGACY_VECTOR_DB_PATH, RAG_SKU_ENABLED, SKU_VECTOR_DB_PATH, SKU_EMBEDDING_MAX_TOKENS,
)
from server.rag.embedding import create_embedding_function

DATA_DIR = pathlib.Path(__file__).parent.parent / "processed"
# 原实现（保留用于回退）：
# DB_DIR = pathlib.Path(VECTOR_DB_PATH)
# 新版独立建库，不能因为尚无 ready 标记而写回旧库。
DB_DIR = pathlib.Path(SKU_VECTOR_DB_PATH if RAG_SKU_ENABLED else LEGACY_VECTOR_DB_PATH)

# 中文 embedding 模型，语义检索精度远好于英文模型
EMBEDDING_MODEL = CONFIG_EMBEDDING_MODEL or "shibing624/text2vec-base-chinese"


def load_jsonl(path: pathlib.Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def ingest_products(client, ef):
    """入库商品。metadata 中预计算 avg_rating，避免每次请求都要关联查询 chunks 算平均分。"""
    products = load_jsonl(DATA_DIR / "products.jsonl")
    if RAG_SKU_ENABLED and any("spec_summary" not in p or "description" not in p for p in products):
        raise ValueError("请先运行 python -m data.scripts.clean，生成带规格摘要的商品数据。")
    if not RAG_SKU_ENABLED and any("spec_summary" in p or "description" in p for p in products):
        raise ValueError("当前数据是增强版；请先在 RAG_SKU_ENABLED=false 下运行 clean，禁止将增强文本写入旧库。")
    print(f"Products: {len(products)} 条商品")

    # 预计算每个商品的全量平均评分
    chunks = load_jsonl(DATA_DIR / "chunks.jsonl")
    from collections import defaultdict
    product_ratings = defaultdict(list)
    for c in chunks:
        if c["type"] == "review" and c.get("rating") is not None:
            product_ratings[c["product_id"]].append(c["rating"])

    col = client.get_or_create_collection("products", embedding_function=ef)

    ids = []
    documents = []
    metadatas = []
    for p in products:
        pid = p["product_id"]
        ids.append(pid)
        documents.append(p["search_text"])
        meta = {
            "name": p["name"],
            "brand": p["brand"],
            "category": p["category"],
            "sub_category": p["sub_category"],
            "price_min": p["price_min"],
            "price_max": p["price_max"],
            "image_path": p["image_path"],
            "skus": json.dumps(p.get("skus", []), ensure_ascii=False),
        }
        if RAG_SKU_ENABLED:
            # 正文用于生成，规格摘要用于检索；完整 SKU 仍保存为 JSON。
            meta["description"] = p["description"]
            meta["spec_summary"] = p["spec_summary"]
        if product_ratings[pid]:
            rs = product_ratings[pid]
            meta["avg_rating"] = round(sum(rs) / len(rs), 1)
            meta["review_count"] = len(rs)
        metadatas.append(meta)

    col.upsert(ids=ids, documents=documents, metadatas=metadatas)
    print(f"  → products collection: {col.count()} 条")


def ingest_chunks(client, ef):
    """入库 FAQ/Review 片段，通过 product_id 关联商品。"""
    chunks = load_jsonl(DATA_DIR / "chunks.jsonl")
    print(f"Chunks: {len(chunks)} 条")

    col = client.get_or_create_collection("chunks", embedding_function=ef)

    ids = []
    documents = []
    metadatas = []
    for c in chunks:
        ids.append(c["chunk_id"])
        documents.append(c["content"])
        meta = {
            "product_id": c["product_id"],
            "type": c["type"],
        }
        if c.get("rating") is not None:
            meta["rating"] = c["rating"]
        if c.get("question"):
            meta["question"] = c["question"]
        if c.get("answer"):
            meta["answer"] = c["answer"]
        metadatas.append(meta)

    col.upsert(ids=ids, documents=documents, metadatas=metadatas)
    print(f"  → chunks collection: {col.count()} 条")


def main():
    manifest = DB_DIR / "sku_index_ready.json"
    if RAG_SKU_ENABLED:
        if DB_DIR.resolve() == pathlib.Path(LEGACY_VECTOR_DB_PATH).resolve():
            raise ValueError("SKU_VECTOR_DB_PATH 必须与原索引路径不同，以保留回退能力。")
        # 入库过程中不让新进程使用半成品索引。
        manifest.unlink(missing_ok=True)
    print(f"Embedding 模型: {EMBEDDING_MODEL}")
    print(f"数据库路径: {DB_DIR}")
    print()

    # 原实现（关闭增强时仍使用原模型默认长度）：
    # ef = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
    ef = create_embedding_function(EMBEDDING_MODEL, sku_enhanced=RAG_SKU_ENABLED)
    client = chromadb.PersistentClient(path=str(DB_DIR))

    ingest_products(client, ef)
    ingest_chunks(client, ef)

    if RAG_SKU_ENABLED:
        products = load_jsonl(DATA_DIR / "products.jsonl")
        chunks = load_jsonl(DATA_DIR / "chunks.jsonl")
        expected_products = len({p["product_id"] for p in products})
        expected_chunks = len({c["chunk_id"] for c in chunks})
        if not expected_products or not expected_chunks:
            raise ValueError("商品或片段为空，不激活新索引。")
        if (client.get_collection("products").count() != expected_products
                or client.get_collection("chunks").count() != expected_chunks):
            raise ValueError("索引数量与输入数据不一致，不激活新索引。")
        # 完整写入之后原子发布标记；失败时旧库仍可用。
        ready = {
            "schema_version": "sku_v1", "embedding_model": EMBEDDING_MODEL,
            "embedding_max_tokens": SKU_EMBEDDING_MAX_TOKENS,
            "products": expected_products, "chunks": expected_chunks,
            "source_sha256": {
                filename: hashlib.sha256((DATA_DIR / filename).read_bytes()).hexdigest()
                for filename in ("products.jsonl", "chunks.jsonl")
            },
        }
        pending_manifest = manifest.with_suffix(".tmp")
        pending_manifest.write_text(json.dumps(ready, ensure_ascii=False, indent=2), encoding="utf-8")
        pending_manifest.replace(manifest)
        print("SKU 索引已就绪，重启服务后启用；RAG_SKU_ENABLED=false 可回退。")

    print("\n入库完成！")


if __name__ == "__main__":
    main()
