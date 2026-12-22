"""SKU 上下文格式化：保留原始属性组合，不猜测规格或价格。"""

from decimal import Decimal, InvalidOperation


def format_sku_details(skus: list[dict]) -> str:
    """从 metadata 还原的 SKU 生成逐条属性和价格，避免价格区间丢失对应关系。"""
    if not skus:
        return "  可选SKU：未提供"

    lines = ["  可选SKU（每行属性与价格对应同一个SKU）："]
    for sku in skus:
        properties = sku.get("properties") or {}
        if not isinstance(properties, dict):
            properties = {}
        specs = "；".join(
            f"{key}：{value}" for key, value in properties.items()
            if value is not None and str(value).strip()
        ) or "规格未提供"
        try:
            raw_price = sku.get("price")
            if isinstance(raw_price, bool):
                raise InvalidOperation
            price = Decimal(str(raw_price))
            if not price.is_finite() or price < 0:
                raise InvalidOperation
            amount = format(price, "f")
            price_text = "¥" + (amount.rstrip("0").rstrip(".") if "." in amount else amount)
        except (InvalidOperation, ValueError):
            price_text = "价格未提供"
        sku_id = f"（SKU ID: {sku['sku_id']}）" if sku.get("sku_id") else ""
        lines.append(f"    - {specs}；价格：{price_text}{sku_id}")
    return "\n".join(lines)
