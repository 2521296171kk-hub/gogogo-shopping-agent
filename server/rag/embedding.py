"""离线入库和在线查询使用同一套 Embedding 长度配置。"""

from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from server.config.settings import SKU_EMBEDDING_MAX_TOKENS


def create_embedding_function(model_name: str, sku_enhanced: bool = False):
    ef = SentenceTransformerEmbeddingFunction(model_name=model_name)
    if sku_enhanced:
        # Chroma 0.6.3 的包装器没有公开的 max_seq_length 参数。
        # 使用底层 SentenceTransformer 的长度设置，同时遵守模型位置编码上限。
        model = ef._model
        transformer = model._first_module()
        config = getattr(getattr(transformer, "auto_model", None), "config", None)
        supported = getattr(config, "max_position_embeddings", SKU_EMBEDDING_MAX_TOKENS)
        model.max_seq_length = min(SKU_EMBEDDING_MAX_TOKENS, supported)
    return ef
