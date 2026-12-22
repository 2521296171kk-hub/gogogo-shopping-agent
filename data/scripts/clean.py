"""
数据清洗脚本
将 data/raw/ 下的原始商品数据清洗为 products.jsonl 和 chunks.jsonl

用法：
    python -m data.scripts.clean
"""

import json
import pathlib

from server.config.settings import RAG_SKU_ENABLED

RAW_DIR = pathlib.Path(__file__).parent.parent / "raw"
OUT_PRODUCTS = pathlib.Path(__file__).parent.parent / "processed" / "products.jsonl"
OUT_CHUNKS = pathlib.Path(__file__).parent.parent / "processed" / "chunks.jsonl"


def truncate(text: str, length: int = 500) -> str:
    """截断文本至指定长度，避免 Embedding 模型 token 上限溢出"""
    if len(text) <= length:
        return text
    return text[:length]


def build_spec_summary(skus: list[dict]) -> str:
    """从原始 SKU 属性生成规格摘要，保留真实组合并去重。

    不统一跨品类字段，不加入价格或 SKU ID，也不修改原始 SKU。
    同一组合只保留一次；不按属性分别合并，避免暗示不存在的组合。
    """
    variants = []
    combinations = []
    seen = set()
    for sku in skus:
        properties = sku.get("properties") or {}
        if not isinstance(properties, dict):
            continue
        pairs = [
            (str(key).strip(), str(value).strip())
            for key, value in properties.items()
            if str(key).strip() and value is not None and str(value).strip()
        ]
        combination = tuple(sorted(pairs))
        if not pairs or combination in seen:
            continue
        seen.add(combination)
        combinations.append(dict(pairs))
        variants.append("、".join(f"{key}：{value}" for key, value in pairs))
    full_summary = "；".join(variants)
    # 按其他属性完全相同的 SKU 分组，只压缩一个变化属性。
    # 例如“颜色：黑、尺码：39/40；颜色：白、尺码：42”，不会创造白色39码。
    candidates = [full_summary]
    keys = dict.fromkeys(key for props in combinations for key in props)
    for grouped_key in keys:
        groups = {}
        for props in combinations:
            fixed = tuple(sorted((key, value) for key, value in props.items() if key != grouped_key))
            group_id = (fixed, grouped_key in props)
            if group_id not in groups:
                groups[group_id] = []
            if grouped_key in props and props[grouped_key] not in groups[group_id]:
                groups[group_id].append(props[grouped_key])
        parts = []
        for (fixed, has_grouped_key), values in groups.items():
            fields = [f"{key}：{value}" for key, value in fixed]
            if has_grouped_key:
                fields.append(f"{grouped_key}：{'/'.join(values)}")
            parts.append("、".join(fields))
        candidates.append("；".join(parts))
    return min(candidates, key=len)


def clean_product(raw: dict) -> tuple[list[dict], list[dict]]:
    """清洗单条原始商品数据，返回 (商品列表, chunk列表)。

    核心产出：
    - search_text：拼接商品身份、可选规格和商品介绍，作为向量检索的文档文本
    - spec_summary：原始 SKU 属性的真实组合摘要，不做跨品类规范化
    - description：保留商品介绍，供 LLM 与 metadata 中的 SKU 明细分别使用
      设置 RAG_SKU_ENABLED=False 时不输出这两个新字段，并恢复原 search_text
    - FAQ chunks：官方问答拆分为独立片段，通过 product_id 关联商品
    - Review chunks：用户评价拆分为独立片段，保留评分信息
    """
    product_id = raw["product_id"]
    name = raw["title"]
    brand = raw.get("brand", "")
    category = raw["category"]
    sub_category = raw.get("sub_category", "")
    marketing_desc = raw.get("rag_knowledge", {}).get("marketing_description", "")

    skus = raw.get("skus", [])
    chunks = []

    prices = [sku.get("price", 0.0) for sku in skus]
    # 原版 search_text 拼接 5 个字段；新版在商品介绍前追加紧凑规格摘要。
    # 不包含 FAQ 和评价——它们作为独立 chunks 存储，避免噪声稀释商品语义向量
    # 原实现保留，回退时使用 RAG_SKU_ENABLED=False：
    # search_text = " ".join([name, brand, category, sub_category, marketing_desc])
    spec_summary = build_spec_summary(skus) if RAG_SKU_ENABLED else ""
    search_parts = [name, brand, category, sub_category]
    if RAG_SKU_ENABLED and spec_summary:
        # 规格放在商品介绍前，避免长介绍让规格落在模型截断位置之后。
        search_parts.append(f"可选规格：{spec_summary}")
    search_parts.append(marketing_desc)
    search_text = " ".join(search_parts)

    product = {
        "id": product_id,
        "product_id": product_id,
        "name": name,
        "brand": brand,
        "category": category,
        "sub_category": sub_category,
        "price_min": min(prices) if prices else 0.0,
        "price_max": max(prices) if prices else 0.0,
        "skus": skus,
        "image_path": raw.get("image_path", ""),
        "search_text": search_text,
    }
    if RAG_SKU_ENABLED:
        product["spec_summary"] = spec_summary
        product["description"] = marketing_desc

    # 拆分 FAQ chunks —— 每条问答独立存储，检索到商品后按 product_id 关联拉取
    faq_list = raw.get("rag_knowledge", {}).get("official_faq", [])
    for idx, faq in enumerate(faq_list):
        question = faq.get("question", "")
        answer = faq.get("answer", "")
        content = truncate(f"{question} {answer}")
        chunks.append({
            "chunk_id": f"{product_id}_faq_{idx}",
            "product_id": product_id,
            "type": "faq",
            "content": content,
            "question": question,
            "answer": truncate(answer),
            "rating": None,
        })

    # 拆分 Review chunks —— 每条评价独立存储，保留原始评分用于引用展示
    review_list = raw.get("rag_knowledge", {}).get("user_reviews", [])
    for idx, review in enumerate(review_list):
        content_text = review.get("content", "")
        rating = review.get("rating", None)
        content = truncate(content_text)
        chunks.append({
            "chunk_id": f"{product_id}_review_{idx}",
            "product_id": product_id,
            "type": "review",
            "content": content,
            "rating": rating,
        })

    return [product], chunks


def main():
    """遍历 4 大品类目录，清洗所有商品并输出 products.jsonl + chunks.jsonl"""
    OUT_PRODUCTS.parent.mkdir(parents=True, exist_ok=True)

    # 4 大品类目录，编号前缀用于排序
    categories = ["1_美妆护肤", "2_数码电子", "3_服饰运动", "4_食品生活"]
    total_products = 0
    total_chunks = 0

    with open(OUT_PRODUCTS, "w", encoding="utf-8") as pf, \
         open(OUT_CHUNKS, "w", encoding="utf-8") as cf:

        for cat in categories:
            cat_dir = RAW_DIR / cat / "data"
            if not cat_dir.exists():
                print(f"[跳过] {cat} data 目录不存在")
                continue

            json_files = sorted(cat_dir.glob("*.json"))
            print(f"[{cat}] 找到 {len(json_files)} 个商品")

            for json_file in json_files:
                with open(json_file, encoding="utf-8") as f:
                    raw = json.load(f)

                products, chunks = clean_product(raw)

                for p in products:
                    pf.write(json.dumps(p, ensure_ascii=False) + "\n")
                    total_products += 1

                for c in chunks:
                    cf.write(json.dumps(c, ensure_ascii=False) + "\n")
                    total_chunks += 1

    print(f"\n完成")
    print(f"  products: {total_products} 行 -> {OUT_PRODUCTS}")
    print(f"  chunks:   {total_chunks} 行 -> {OUT_CHUNKS}")


if __name__ == "__main__":
    main()
