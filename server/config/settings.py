"""项目配置 — API Key 等敏感信息从 .env 读取"""

import json
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# OpenAI-compatible 大模型（当前默认使用智谱 GLM）
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/")
LLM_MODEL = os.getenv("LLM_MODEL", "glm-4.7-flash")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")

# Embedding（本地模型，与远程 LLM API 独立）
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "")
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")

# 向量数据库
# 原实现（保留用于回退）：
# VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", "./data/chroma_db")
LEGACY_VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", "./data/chroma_db")

# False 时完整回到旧索引、旧文本和旧上下文；重新启动后生效。
RAG_SKU_ENABLED = os.getenv("RAG_SKU_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
SKU_VECTOR_DB_PATH = os.getenv(
    "SKU_VECTOR_DB_PATH",
    str(Path(LEGACY_VECTOR_DB_PATH).parent / "vector_db" / (Path(LEGACY_VECTOR_DB_PATH).name + "_sku_v1")),
)
SKU_INDEX_MANIFEST = Path(SKU_VECTOR_DB_PATH) / "sku_index_ready.json"
SKU_EMBEDDING_MAX_TOKENS = 512

# 只有新索引完整入库且模型一致时才切换，构建失败仍使用原索引。
RAG_SKU_ACTIVE = False
if RAG_SKU_ENABLED and SKU_INDEX_MANIFEST.is_file():
    try:
        _sku_manifest = json.loads(SKU_INDEX_MANIFEST.read_text(encoding="utf-8"))
        RAG_SKU_ACTIVE = (
            _sku_manifest.get("schema_version") == "sku_v1"
            and _sku_manifest.get("embedding_model") == (EMBEDDING_MODEL or "shibing624/text2vec-base-chinese")
            and _sku_manifest.get("embedding_max_tokens") == SKU_EMBEDDING_MAX_TOKENS
            and (Path(SKU_VECTOR_DB_PATH) / "chroma.sqlite3").is_file()
        )
    except (OSError, ValueError, AttributeError):
        pass
VECTOR_DB_PATH = SKU_VECTOR_DB_PATH if RAG_SKU_ACTIVE else LEGACY_VECTOR_DB_PATH

# 商品多路召回：关闭后恢复原Dense路径，重启服务生效；不改变chunk索引。
RAG_BM25_ENABLED = os.getenv("RAG_BM25_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60

# 本地 ASR 模型目录（Windows 可配置为纯 ASCII 路径，避免原生库路径兼容问题）
ASR_MODEL_ROOT = os.getenv("ASR_MODEL_ROOT", "")
