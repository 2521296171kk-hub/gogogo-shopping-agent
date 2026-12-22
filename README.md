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
docs/               技术说明
.env.example        后端配置示例
```

## 从零本地部署

### 环境要求

| 环境 | 要求 |
| --- | --- |
| Python | 3.10+，用于运行 FastAPI 后端和数据处理脚本 |
| Git | 用于克隆仓库 |
| JDK | 17，用于编译 Android 客户端 |
| Android Studio / SDK | 安装 Android SDK 35；工程使用 Gradle Wrapper 8.9、Android Gradle Plugin 8.7.3、Kotlin 2.0.21 |
| Android 设备 | Android 8.0+（minSdk 26），或 Android 模拟器 |
| 网络与模型 | 首次入库和启动时需要下载 Embedding / Reranker 模型；语音识别还需要单独准备 ASR 模型 |

> 公开仓库不附带原始商品数据、商品图片、处理后语料、向量数据库、模型权重和真实 API Key。请先准备有使用授权的数据及自己的模型 API Key，再执行后续步骤。

### 1. 克隆仓库

```bash
git clone https://github.com/2521296171kk-hub/gogogo-shopping-agent.git
cd gogogo-shopping-agent
```

后续后端命令均在项目根目录执行。

### 2. 安装后端依赖

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r server/requirements.txt
```

Linux / macOS：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r server/requirements.txt
```

如果 PowerShell 无法激活虚拟环境，可以直接使用 `.\.venv\Scripts\python.exe` 替代后续命令中的 `python`，例如 `.\.venv\Scripts\python.exe -m pip install -r server/requirements.txt`。

### 3. 配置环境变量

复制配置示例，在项目根目录生成 `.env`。

Windows PowerShell：

```powershell
Copy-Item .env.example .env
```

Linux / macOS：

```bash
cp .env.example .env
```

打开 `.env`，填写自己的模型配置。基础配置示例：

```dotenv
LLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4/
LLM_MODEL=glm-4.7-flash
LLM_API_KEY=your_llm_api_key_here
EMBEDDING_MODEL=shibing624/text2vec-base-chinese
VECTOR_DB_PATH=./data/chroma_db
```

`your_llm_api_key_here` 是占位符，需要替换为自己的 API Key。其余开关可以先保留 `.env.example` 的默认设置；`.env` 已被 Git 忽略，真实密钥只保存在后端配置中。

### 4. 准备商品数据并入库

将有使用授权的商品 JSON 和对应图片放到 `data/raw/`。清洗脚本按以下四个目录查找 `data/*.json`：

```text
data/raw/
├── 1_美妆护肤/
│   ├── data/       # 商品 JSON
│   └── images/     # 商品图片
├── 2_数码电子/
│   ├── data/
│   └── images/
├── 3_服饰运动/
│   ├── data/
│   └── images/
└── 4_食品生活/
    ├── data/
    └── images/
```

商品字段格式见 [data/README.md](data/README.md)，图片相对路径应与 JSON 的 `image_path` 一致。

先清洗数据，再写入 ChromaDB：

```bash
python -m data.scripts.clean
python -m data.scripts.ingest
```

清洗后会生成 `data/processed/products.jsonl` 和 `chunks.jsonl`。确认清洗结果包含商品和检索片段后再入库；仅克隆仓库、未放入原始数据时，不能完成商品检索体验。

首次入库会加载 Embedding 模型，需要联网。默认启用 SKU 增强时，入库程序会使用独立的 SKU 向量库；实际路径以 `.env` 配置和运行日志为准。原数据对应的评测结果需要匹配的数据版本才能复现。

### 5. 启动后端

在已激活虚拟环境的项目根目录执行：

```bash
python -m uvicorn server.api.main:app --host 127.0.0.1 --port 8000
```

启动时会预热 RAG 与 ASR 模型。首次下载和加载模型需要时间，等待日志出现 `Application startup complete` 后再测试。

- 健康检查：打开 `http://127.0.0.1:8000/hello`，应返回 `{"message":"hello world"}`。
- API 文档：打开 `http://127.0.0.1:8000/docs`。
- 语音输入：按 [server/asr/README.md](server/asr/README.md) 准备 SenseVoice 模型并解压到项目的 `models/`；也可以通过 `.env` 中的 `ASR_MODEL_ROOT` 指定模型目录。未准备 ASR 模型时，文字对话仍可使用，语音接口暂不可用。

如果需要让同一局域网内的真机连接，将启动命令中的 `--host 127.0.0.1` 改为 `--host 0.0.0.0`，并确认电脑防火墙允许该局域网访问 8000 端口。

### 6. 编译运行 Android 客户端

用 Android Studio 打开 `client/android/` 目录，安装 SDK 35，选择 JDK 17，等待 Gradle 同步完成。IDE 会生成本机的 `local.properties`，该文件不提交到仓库。

发布版通过 Gradle 属性 `serverBaseUrl` 或环境变量 `SHOPPING_SERVER_BASE_URL` 读取后端地址，不需要修改 `MainActivity.kt`。Gradle 属性优先于环境变量；默认的 `https://api.example.com` 仅是占位地址。

根据运行方式选择地址：

| 运行方式 | 后端地址 |
| --- | --- |
| Android 模拟器访问本机后端 | `http://10.0.2.2:8000` |
| USB 真机，先执行 `adb reverse tcp:8000 tcp:8000` | `http://127.0.0.1:8000` |
| 真机与电脑在同一局域网 | `http://<电脑局域网IP>:8000`，后端需监听 `0.0.0.0` |
| 自己部署的云端服务 | 自己配置了有效 HTTPS 证书的地址，例如 `https://api.example.com` |

命令行编译示例使用 Android 模拟器访问本机后端。

Windows PowerShell：

```powershell
$env:SHOPPING_SERVER_BASE_URL="http://10.0.2.2:8000"
Set-Location client/android
.\gradlew.bat :app:assembleDebug
```

Linux / macOS：

```bash
cd client/android
SHOPPING_SERVER_BASE_URL=http://10.0.2.2:8000 ./gradlew :app:assembleDebug
```

也可以在构建命令末尾传入 `-PserverBaseUrl=https://api.example.com`，把示例地址替换为自己的后端地址。

如果直接使用 Android Studio 的 Run，可在本机用户级 Gradle 配置 `~/.gradle/gradle.properties` 中设置 `serverBaseUrl=你的后端地址`，同步工程后运行。该配置保留在本机，不要提交到仓库。

APK 输出位置（相对于项目根目录）：

```text
client/android/app/build/outputs/apk/debug/app-debug.apk
```

将 APK 安装到设备，或在 Android Studio 中选择设备后点击 Run。打开 App，发送“你好”测试对话，再输入购物需求测试推荐；语音输入需要先准备 ASR 模型并授予麦克风权限。

后端地址在构建时写入 APK，修改配置后需要重新构建安装。本地 HTTP 地址用于开发调试，云端服务使用有效 HTTPS 证书；真实 API Key、生产地址、签名文件和 APK 继续按 `.gitignore` 保留在本地。
