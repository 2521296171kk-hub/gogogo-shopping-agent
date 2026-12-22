# SKU 检索与上下文改造

这次采用两种表示：检索用“商品身份＋规格摘要＋商品介绍”；生成用“商品介绍＋从 metadata 还原的完整 SKU 属性和价格”。

## 修改位置

| 文件 | 改动 |
| --- | --- |
| `data/scripts/clean.py` | 生成 `spec_summary`，前置到 `search_text`；新增独立正文 `description`。只从原属性取值，不统一不同品类的字段。 |
| `data/scripts/ingest.py` | `search_text` 仍作为 document；正文、摘要和原始 SKU 存 metadata。新版写入独立索引，验证后发布 ready 标记。 |
| `server/rag/embedding.py` | 统一入库与查询的长度设置。新版最多 512 token，且不超过模型位置编码上限；旧版保持模型默认值。 |
| `server/rag/retriever.py` | 新版返回完整检索文本供精排，精排长度由 256 改为 512；旧版保留 200 字截断和原精排长度。 |
| `server/rag/sku.py` | 把每个实际 SKU 的属性与价格写在同一行；没有价格时明确标注未知。 |
| `server/agent/orchestrator.py` | 普通推荐、场景搭配、后续追问都补充 SKU；LLM 的正文来自 `description`，不重复使用检索摘要。 |
| `server/config/settings.py` | 新索引完整入库、模型和版本一致后启用；关闭开关后恢复原索引与原在线行为。 |

例如，小棕瓶的检索摘要包含 30ml、50ml、75ml，不包含 SKU 价格。LLM 上下文则逐条列出 30ml 对应 ¥720、50ml 对应 ¥980、75ml 对应 ¥1260。

摘要会按其他属性完全相同的 SKU 分组，压缩某个属性的重复值。例如“颜色：黑、尺码：39/40；颜色：白、尺码：42”仍表达实际组合。不会据此生成白色 39 码。完整 SKU 在 metadata 中原样保留。

默认 Embedding 模型原先只接收 128 token。规格前置、分组压缩和新版长度设置共同减少规格被截断的问题。模型长度、入库文本变了，因此需要重新生成向量。是否提高召回指标，需要额外构建评测集验证；这次没有加入程序层面的 SKU 硬条件过滤。

## 启用与重建

项目根目录中执行：

```powershell
$env:RAG_SKU_ENABLED = 'true'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
.\.venv\Scripts\python.exe -m data.scripts.clean
.\.venv\Scripts\python.exe -m data.scripts.ingest
```

默认新索引为 `data/vector_db/chroma_db_sku_v1`，原索引为 `data/chroma_db`。配置过 `VECTOR_DB_PATH` 时，它继续指向原索引；新路径也可以通过 `SKU_VECTOR_DB_PATH` 独立指定，不能与原路径相同。

两个 collection 入库并核验数量后，才写入 `sku_index_ready.json`。没有有效标记时，服务继续使用原索引及原在线行为。标记记录模型、长度配置、数量和输入文件摘要。

入库成功后重启后端。客户端与缓存属于进程，已启动的后端不会自动切换。更新已经启用的新索引时，应先停止后端，构建完成后再启动，避免旧进程在重建中读取数据。

## 快速回退

在启动后端的同一个 PowerShell 窗口设置：

```powershell
$env:RAG_SKU_ENABLED = 'false'
.\start-backend.ps1
```

如果服务已运行，先停止该后端再执行。此开关恢复原向量库、200 字截断、模型默认 Embedding 长度、256 token 精排长度以及原上下文组织，不需要重新入库。也可以在 `.env` 中设置 `RAG_SKU_ENABLED=false`，并确保当前终端的同名环境变量没有覆盖它。

如果关闭开关后还要重新运行旧版入库，应先在关闭状态运行 `clean`。脚本会拒绝把带增强字段的处理数据写入旧库，避免污染回退索引。

## 完整文件恢复

改动前的五个代码文件和两份处理数据已保存到 `tmp/sku_rag_backup_20261010`，该目录包含文件 SHA256 和旧索引文件校验值。被替换的原语句也保留在代码注释中。

需要完整恢复代码与处理数据时，在项目根目录执行：

```powershell
$skuBackup = '.\tmp\sku_rag_backup_20261010'
$skuFiles = @(
    'data/scripts/clean.py',
    'data/scripts/ingest.py',
    'server/config/settings.py',
    'server/rag/retriever.py',
    'server/agent/orchestrator.py',
    'data/processed/products.jsonl',
    'data/processed/chunks.jsonl'
)
foreach ($skuFile in $skuFiles) {
    Copy-Item -LiteralPath (Join-Path $skuBackup $skuFile) -Destination $skuFile -Force
}
```

重启后端即可使用原代码。新增的辅助文件与独立索引可以留在原处，恢复后的代码不会引用它们。`tmp` 被 Git 忽略，如需长期保存这份原始备份，请另行保留。

## 验证

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_sku_rag.py -v
```

测试覆盖旧行为一致性、SKU 属性与价格对应、摘要组合、缺失价格、普通/场景/追问上下文、两条检索返回路径及入库模式错配。LLM 消息使用 mock 检查，不会调用远程 API。

26 项回归测试通过，包括缺失/损坏/不匹配的 ready 标记、关闭增强模式，以及模拟构建失败后不激活新索引的保护。

本次实际重建并核验了 100 个商品、585 个 SKU、892 个片段，商品向量维度为 768。旧索引 9 个文件的 SHA256 均保持不变。本地真实召回与精排将小棕瓶返回到第一位，生成上下文包含 30ml/¥720、50ml/¥980、75ml/¥1260 的完整对应关系；没有调用远程 LLM。

压缩后，本批数据“商品身份＋规格摘要”最长为 428 token，100 个商品的规格都能进入新版 512 token Embedding 输入。仍有 4 个商品的完整检索文本超过 512 token，它们的后部营销描述会被模型截断；提供给 LLM 的 metadata 正文与 SKU 明细不受这个 Embedding 截断影响。这里的样例检查不代表已经测得整体召回率提升。
