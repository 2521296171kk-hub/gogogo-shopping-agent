# 狗购go · RAG 智能导购助手

Kotlin 原生 Android 客户端与 FastAPI 后端，通过 SSE 展示流式对话，支持商品推荐、对比、追问、收藏、购物车和语音输入。


## 主要功能

- RAG 商品检索：中文向量召回、SKU 规格摘要与 Reranker 精排；
- 对话交互：流式回复、商品卡片、交互式追问、多轮上下文。
- Android 购物流程：商品详情、规格选择、收藏、购物车和模拟下单。
- 语音识别：sherpa-onnx / SenseVoice 离线模型在服务端识别录音。
- 品牌界面：狗购go名称、像素小狗图标和统一欢迎语。

## 目录

```text
client/android/     Android 源码与 Gradle Wrapper
server/             FastAPI、Agent、RAG 与 ASR
data/scripts/       数据清洗、入库与评测程序
data/eval/          固定评测问题和评分标注
tests/              自动化测试
docs/               技术说明
.env.example        后端配置示例
```

## 本地运行后端

需要 Python 3.10+。在项目根目录执行：

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r server/requirements.txt
cp .env.example .env
```

Windows PowerShell 使用 `Copy-Item .env.example .env` 复制配置文件。在 `.env` 中填写自己的 `LLM_API_KEY`；密钥只用于后端。

本发布副本未附带主办方原始商品数据、商品图片、处理后语料、向量库或模型权重。请先取得数据使用与分发授权，再将符合 [data/README.md](data/README.md) 格式的数据放入 `data/raw/`。原数据关联的评测集需要匹配的数据版本才能复现结果。

```bash
python -m data.scripts.clean
python -m data.scripts.ingest
uvicorn server.api.main:app --host 127.0.0.1 --port 8000
```

健康检查：`http://127.0.0.1:8000/hello`；接口文档：`http://127.0.0.1:8000/docs`。
首次运行会下载 Embedding / Reranker 模型，需要网络。语音模型的下载说明见 [server/asr/README.md](server/asr/README.md)。

## 构建 Android 客户端

需要 JDK 17、Android SDK 35。用 Android Studio 打开 `client/android/`，由 IDE 生成本机的 `local.properties`，该文件不提交。

服务地址从 Gradle 属性 `serverBaseUrl` 或环境变量 `SHOPPING_SERVER_BASE_URL` 读取；默认地址 `https://api.example.com` 是示例，不提供实际服务。

Windows PowerShell：

```powershell
$env:SHOPPING_SERVER_BASE_URL="https://api.example.com"
Set-Location client/android
.\gradlew.bat :app:assembleDebug
```

Linux/macOS：

```bash
cd client/android
SHOPPING_SERVER_BASE_URL=https://api.example.com ./gradlew :app:assembleDebug
```

请把示例地址替换为自己部署并配置有效 HTTPS 证书的后端地址。也可以传入 `-PserverBaseUrl=https://api.example.com`。
APK 产物位于 `client/android/app/build/outputs/apk/debug/app-debug.apk`。

实际服务地址会编译进 APK；移出公开源码不能隐藏已分发 APK 中的地址。本仓库不附带现有 APK、生产地址或签名密钥。



