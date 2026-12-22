# 商品检索评测：product_retrieval30_v1

用于比较商品Dense召回与之后的Dense＋BM25＋RRF召回。30题的原文保持不变，标签由原recall30_v1的target_product_ids派生：20题有1个目标商品，10题有2个，覆盖27个不同商品，共40条商品相关标注。

- `questions.jsonl`：查询与relevant_product_ids，后者仅用于评分。
- `qrels.json`：query_id → product_id → 1，区别于原目录的chunk_id标注。
- `manifest.json`：来源、数量、题集与商品文本哈希。

本题集测量问题所指商品的身份定位，题目源自FAQ/评价咨询；不是开放商品推荐的完整相关集合，不专门覆盖全部型号/规格查询，也不来自真实用户日志。Precision@3/@5/@10的平均标注上限分别为44.44%/26.67%/13.33%。

固定普通商品检索路径：原query → 现有别名扩展/品类预过滤 → 粗召回最多10个商品 → 现有多数投票品类规则 → Cross-Encoder精排最多5个。Embedding与精排都采用512 token。商品ID/品类标签不能用于构造查询过滤条件；品类过滤只能由query按现有规则推断。

不调用LLM查询改写、场景分支、排除条件推断、chunk召回或回答生成。原chunk题集与之前实验不修改；商品级和chunk级分数不能直接比较。

未加入BM25的基线见 `../runs/product_dense_baseline_v1/report.md`。后续两组使用同一套题目、标注、商品文本、预处理、模型和精排候选预算；新增题须另建版本并重新测量两组。
