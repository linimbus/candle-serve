# candle-serve

基于 **Rust + Candle** 的本地小模型推理服务。一个二进制同时提供 **文本嵌入（Embedding）** 和 **对话生成（Chat / Completion）**，接口兼容 OpenAI SDK 的常用格式，可在 **Windows / Linux / macOS / Docker** 上部署。

支持模型：

| 模型 | 类型 | 权重体积 | 配置中的 id |
|---|---|---:|---|
| [BGE-M3](https://huggingface.co/BAAI/bge-m3) | Embedding | ~2.3 GB | `bge-m3` |
| [XLM-R base](https://huggingface.co/FacebookAI/xlm-roberta-base) | Embedding | ~1.1 GB | `xlm-roberta-base` |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Chat | ~1.0 GB | `qwen2.5-0.5b-instruct` |
| [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) | Chat | ~0.7 GB | `smollm2-360m-instruct` |

> **关于 Qwen2.5 0.3B**：Qwen 官方并未发布 `Qwen2.5-0.3B`（官方最小版本是 0.5B）。本项目把 `qwen2.5-0.3b` / `qwen2.5-0.3b-instruct` 作为 `qwen2.5-0.5b-instruct` 的别名，实际加载 0.5B 权重。若你有社区版 0.3B 的 Hugging Face 格式权重（safetensors），可直接新增一个 `[[models]]` 条目加载。
>
> **XLM-R** 默认使用 `xlm-roberta-base`；需要 large 时下载 `FacebookAI/xlm-roberta-large` 并新增配置即可（需约 2.2 GB 内存）。
>
> **BGE-M3** 当前实现 dense 向量（归一化 CLS pooling），未实现 sparse / ColBERT 多头输出。

---

## 1. 功能

- **OpenAI 兼容接口**
  - `POST /v1/embeddings`
  - `POST /v1/chat/completions`（支持 SSE 流式输出）
  - `POST /v1/completions`
  - `GET /v1/models`
  - `GET /health`
  - `POST /v1/tokenize`
- **Candle 原生推理**：CPU 开箱即用，可选 Apple Metal、NVIDIA CUDA。
- **懒加载 + LRU 淘汰**：首次请求才加载权重，`max_loaded_models` 控制常驻内存。
- **多模型路由**：通过请求里的 `model` 字段选择模型，支持别名。
- **完整对话模板**：读取 `tokenizer_config.json` 中的 Jinja `chat_template`，Qwen / SmolLM2 多轮对话可直接使用。
- **纯 Rust 下载器**：自动断点续传、代理、镜像；无需 Python 或 `huggingface-cli`。
- **跨平台**：同一套 Rust 源码，提供 Windows PowerShell、Linux/macOS Shell、Docker Compose 脚本。
- **可选的 Bearer Token 鉴权**、CORS、请求体大小限制、健康检查。

## 2. 环境要求

| 项目 | 要求 |
|---|---|
| 内存 | 建议 8 GB+；只跑一个 0.5B 模型时 4 GB 可运行 |
| 磁盘 | 模型约 5.2 GB + 编译产物约 2 GB |
| Rust | 1.82+（仅源码构建需要，脚本会自动安装 stable；使用 release 二进制包不需要） |
| macOS | Xcode Command Line Tools |
| Linux | `gcc`/`g++`、`make`（`build-essential`） |
| Windows | Visual Studio 2022 Build Tools（勾选“使用 C++ 的桌面开发”） |
| Docker | Docker Engine / Docker Desktop（可选） |

---

## 3. 快速开始（macOS / Linux）

```bash
cd candle-serve

# 1) 安装 Rust（已有可跳过）
./scripts/install_rust.sh

# 2) 下载模型（默认下载全部 4 个，约 5.2 GB）
./scripts/download.sh

# 3) 编译
./scripts/build.sh

# 4) 启动服务
./scripts/run.sh
```

服务默认监听 `http://0.0.0.0:8080`。

一键完成（下载 + 编译 + 启动）：

```bash
./scripts/quickstart.sh
# 已有模型，只编译并启动：
./scripts/quickstart.sh --skip-download
```

### 网络代理与镜像

仓库内的 `scripts/proxy.env` 已预置：

```bash
export HTTP_PROXY=http://192.168.3.3:8090
export HTTPS_PROXY=http://192.168.3.3:8090
```

`build.sh` / `download.sh` / `run.sh` 会自动 source 该文件；Rust、Cargo、模型下载都会走代理。换环境时修改或删除这个文件即可。

也可以显式指定：

```bash
./scripts/download.sh --proxy http://192.168.3.3:8090
./scripts/download.sh --endpoint https://hf-mirror.com
HF_TOKEN=hf_xxx ./scripts/download.sh        # 需要登录的仓库

# 某些网络下 hf-mirror 直连明显更快（不经过代理）：
CANDLE_NO_PROXY=1 ./scripts/download.sh --endpoint https://hf-mirror.com
```

### 只下载部分模型

```bash
./scripts/download.sh --models bge-m3
./scripts/download.sh --models qwen2.5-0.5b-instruct,smollm2-360m-instruct
```

### 下载任意 Hugging Face 仓库

```bash
./target/release/candle-serve download \
  --repo Qwen/Qwen2.5-1.5B-Instruct \
  --dir qwen2.5-1.5b-instruct \
  --output models
```

然后在 `config/config.toml` 增加对应的 `[[models]]` 条目即可。

---

## 4. 快速开始（Windows PowerShell）

在“x64 Native Tools Command Prompt for VS 2022”或普通 PowerShell 中：

```powershell
cd candle-serve

# 安装 Rust（装完后建议新开一个终端）
powershell -ExecutionPolicy Bypass -File .\scripts\install_rust.ps1

# 下载模型（scripts\proxy.ps1 自动启用代理）
.\scripts\download.ps1

# 编译
.\scripts\build.ps1

# 启动
.\scripts\run.ps1
```

一键完成：

```powershell
.\scripts\quickstart.ps1
.\scripts\quickstart.ps1 --skip-download
```

如果 PowerShell 阻止脚本执行：

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Windows 防火墙首次启动时请允许 `candle-serve.exe` 监听端口。

---

## 5. Docker 部署

```bash
cp .env.example .env          # 已包含 HTTP_PROXY / HTTPS_PROXY
# 按需修改 .env 中的 CANDLE_SERVE_PORT、CANDLE_SERVE_API_KEY

# 1) 下载模型到宿主机的 ./models（一次性任务）
docker compose --profile download run --rm downloader

# 2) 构建并启动服务
docker compose up -d --build

# 3) 检查
curl http://127.0.0.1:8080/health
```

常用命令：

```bash
docker compose logs -f candle-serve
docker compose down
docker compose --profile download run --rm downloader   # 补充下载
```

说明：

- `docker-compose.yml` 将宿主机 `./models` 挂载到容器的 `/models`，模型不会打进镜像。
- Dockerfile 为多阶段构建，运行时镜像只包含二进制和 CA 证书，CPU 推理。
- 构建参数会读取 `.env` 中的 `HTTP_PROXY` / `HTTPS_PROXY`；下载容器也会使用同样的代理。
- 如需只下载部分模型：`CANDLE_MODELS=bge-m3 docker compose --profile download run --rm downloader`。
- 如果宿主机代理在 `127.0.0.1`，容器内无法直接访问，请改成局域网地址（本项目默认 `192.168.3.3:8090` 可直接使用）。

---

## 6. 调用示例

### 6.1 健康检查

```bash
curl -s http://127.0.0.1:8080/health | python3 -m json.tool
```

```json
{
  "status": "ok",
  "version": "0.1.0",
  "device": "Cpu",
  "uptime_seconds": 12,
  "models_configured": 4,
  "models_loaded": []
}
```

### 6.2 文本嵌入（BGE-M3）

```bash
curl -s http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "bge-m3",
    "input": ["你好，世界", "Hello world"]
  }'
```

返回 OpenAI 格式：

```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.0123, "..."]},
    {"object": "embedding", "index": 1, "embedding": [0.0456, "..."]}
  ],
  "model": "bge-m3",
  "usage": {"prompt_tokens": 12, "total_tokens": 12}
}
```

可选参数：

| 参数 | 说明 |
|---|---|
| `dimensions` | 截断向量维度（截断后仍会做 L2 归一化） |
| `normalize` | 是否 L2 归一化，默认取配置 |
| `encoding_format` | `float`（默认）或 `base64`（小端 f32） |

### 6.3 对话（Qwen2.5-0.5B）

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen2.5-0.5b-instruct",
    "messages": [
      {"role": "system", "content": "你是一个简洁的中文助手。"},
      {"role": "user", "content": "用一句话介绍你自己。"}
    ],
    "max_tokens": 128,
    "temperature": 0.7
  }'
```

默认采样参数为 `temperature=0.7`、`top_p=0.9`、`top_k=20`、`repetition_penalty=1.1`，适合 0.3B~0.5B 小模型；请求中可覆盖。需要确定性输出时传 `temperature: 0`。

流式输出：

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "smollm2-360m-instruct",
    "messages": [{"role": "user", "content": "Write a haiku about Rust."}],
    "stream": true
  }'
```

### 6.4 OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="not-needed",          # 未配置 api_key 时任意值均可
)

vec = client.embeddings.create(
    model="bge-m3",
    input=["第一条文本", "第二条文本"],
).data[0].embedding

resp = client.chat.completions.create(
    model="qwen2.5-0.5b-instruct",
    messages=[{"role": "user", "content": "你好"}],
    max_tokens=128,
)
print(resp.choices[0].message.content)
```

### 6.5 原生 Completion

```bash
curl -s http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5-0.5b-instruct","prompt":"Rust 是一门","max_tokens":64}'
```

### 6.6 查看模型

```bash
curl -s http://127.0.0.1:8080/v1/models | python3 -m json.tool
```

---

## 7. 配置说明

默认配置：`config/config.toml`（Docker 使用 `config/config.docker.toml`）。也可以用 `--config` 或环境变量 `CANDLE_SERVE_CONFIG` 指定。

```toml
models_dir = "../models"        # 相对当前配置文件目录

[server]
host = "0.0.0.0"
port = 8080
# api_key = "sk-local-change-me"
cors = true
max_loaded_models = 2           # 0 = 不限制，全部常驻
body_limit_mb = 16
device = "auto"                 # auto | cpu | metal | cuda | cuda:N
dtype = "auto"                  # auto | f32 | f16 | bf16

[defaults]
embedding = "bge-m3"
chat = "qwen2.5-0.5b-instruct"
```

`[[models]]` 字段：

| 字段 | 必填 | 说明 |
|---|---|---|
| `id` | 是 | 请求中的模型名 |
| `type` | 是 | `embedding` 或 `chat` |
| `path` | 是 | 相对 `models_dir` 或绝对路径 |
| `family` | 否 | `xlm-roberta` / `bert` / `qwen2` / `llama`，默认从 `config.json` 自动识别 |
| `dtype` | 否 | 覆盖全局 dtype；Embedding 建议 `f32` |
| `max_seq_len` | 否 | 最大上下文，默认取模型配置 |
| `pooling` | 否 | Embedding 池化：`cls` / `mean` / `last` |
| `normalize` | 否 | 是否 L2 归一化，默认 `true` |
| `aliases` | 否 | 模型别名列表 |
| `default_max_tokens` | 否 | Chat 未传 `max_tokens` 时的默认值 |

### 环境变量

| 变量 | 作用 |
|---|---|
| `CANDLE_SERVE_CONFIG` | 配置文件路径 |
| `CANDLE_SERVE_HOST` / `CANDLE_SERVE_PORT` | 监听地址 / 端口 |
| `CANDLE_SERVE_API_KEY` | 覆盖 API Key；设置后请求需带 `Authorization: Bearer <key>` |
| `CANDLE_SERVE_DEVICE` | `cpu` / `metal` / `cuda` / `auto` |
| `CANDLE_SERVE_MODELS_DIR` | 覆盖模型根目录 |
| `RUST_LOG` | 日志级别，如 `candle_serve=debug` |
| `HF_TOKEN` | 下载私有/受限模型时使用 |

### 设备与精度

| 场景 | 编译 | 配置 |
|---|---|---|
| 通用 CPU | `./scripts/build.sh` | `device = "auto"` 或 `"cpu"` |
| macOS Metal | `CANDLE_METAL=1 ./scripts/build.sh` | `device = "metal"` |
| Linux NVIDIA CUDA | `CANDLE_CUDA=1 ./scripts/build.sh` | `device = "cuda"` |
| 低内存 | 任意 | `dtype = "f16"`、`max_loaded_models = 1` |

> Metal / CUDA 需要对应驱动与工具链；macOS Metal 需要完整 Xcode（含 Metal 工具链），只有 Command Line Tools 时请使用 CPU。Docker 镜像默认只编译 CPU。

---

## 8. 发布独立二进制（Release）

发布物是「单文件二进制 + 配置 + 运行脚本 + 服务文件」的压缩包，目标机器**不需要安装 Rust、Python 或保留源码目录**。模型不打包进二进制，首次部署时用包内脚本下载模型，或把已有 `models/` 目录拷过去。

### 8.1 发布产物

| 平台 | Rust target | 压缩包 | 运行要求 |
|---|---|---|---|
| Linux x86_64 | `x86_64-unknown-linux-gnu` | `.tar.gz` | glibc 2.35+（Ubuntu 22.04+、Debian 12+、RHEL 10+），x86_64 CPU |
| Windows x64 | `x86_64-pc-windows-msvc` | `.zip` | Windows 10/11 x64；默认静态链接 MSVC 运行库 |
| macOS Apple Silicon | `aarch64-apple-darwin` | `.tar.gz` | macOS 13+，M1/M2/M3/M4 |
| macOS Intel | `x86_64-apple-darwin` | `.tar.gz` | macOS 13+，x86_64 |
| Docker（可选） | 多阶段 CPU 镜像 | `docker compose up -d --build` | Docker Engine / Desktop |

默认 release 二进制是 **CPU 版本**，开箱即用。需要 Metal / CUDA 时按「设备与精度」自行编译，或执行 `FEATURES="metal" ./scripts/package.sh` 打包 macOS 版本。GitHub Release 包内不包含模型权重（4 个模型约 4.8 GB，超过 GitHub Release 单文件 2 GB 限制），模型由下载器在目标机获取或单独拷贝 `models/`。

### 8.2 压缩包结构

```text
candle-serve-<version>-<target>/
├── bin/
│   └── candle-serve            # Windows 为 candle-serve.exe
├── config/
│   └── config.toml             # models_dir = "../models"
├── models/                     # 空目录，下载或拷贝模型到这里
├── scripts/
│   ├── run.sh / run.ps1        # 启动服务
│   ├── download.sh / download.ps1
│   └── proxy.env / proxy.ps1   # 下载代理
├── deploy/
│   ├── candle-serve.service    # Linux systemd
│   └── com.candle-serve.plist  # macOS launchd
├── README.md
├── LICENSE
└── VERSION
```

### 8.3 目标机使用

Linux / macOS：

```bash
tar -xzf candle-serve-0.1.0-x86_64-unknown-linux-gnu.tar.gz
cd candle-serve-0.1.0-x86_64-unknown-linux-gnu
./bin/candle-serve --version

# 下载模型到 ./models（也可以直接把已有 models/ 目录拷进来）
./scripts/download.sh

# 启动服务，默认 0.0.0.0:8080
./scripts/run.sh
```

Windows PowerShell：

```powershell
Expand-Archive .\candle-serve-0.1.0-x86_64-pc-windows-msvc.zip -DestinationPath C:\
cd C:\candle-serve-0.1.0-x86_64-pc-windows-msvc
.\bin\candle-serve.exe --version
.\scripts\download.ps1
.\scripts\run.ps1
```

运行脚本会自动优先使用 `bin/candle-serve(.exe)`，找不到时才回退到源码目录的 `target/release`，因此同一套脚本在源码仓库和 release 包中都能用。`--config`、`--port`、`--device`、`--api-key` 等参数仍然可以透传，例如 `./scripts/run.sh --port 9000`。

### 8.4 本地打包

Linux / macOS：

```bash
# 打当前主机的包，产物在 dist/
./scripts/package.sh

# 指定 target、版本、输出目录或额外 Cargo features
./scripts/package.sh --target aarch64-apple-darwin --version 0.1.0 --output dist
FEATURES="metal" ./scripts/package.sh

# 跳过重新编译，只打包已经存在的 target/release/candle-serve
./scripts/package.sh --skip-build
```

Windows：

```powershell
.\scripts\package.ps1
.\scripts\package.ps1 -Target x86_64-pc-windows-msvc -Version 0.1.0 -Output dist
.\scripts\package.ps1 -SkipBuild
```

每个平台生成：

```text
dist/
├── candle-serve-<version>-<target>.tar.gz   # Linux / macOS
├── candle-serve-<version>-<target>.zip      # Windows
└── candle-serve-<version>-<target>.*.sha256
```

交叉编译提示：

- **macOS**：在 Apple Silicon 上可以同时打 `aarch64-apple-darwin` 与 `x86_64-apple-darwin`，需要先 `rustup target add x86_64-apple-darwin`；也可以分别在 Intel / Apple Silicon 机器上打原生包。
- **Linux**：建议在目标发行版支持的最老 glibc 环境（如 `ubuntu-22.04`）构建；在 Ubuntu 24.04 上构建的二进制可能无法在 Debian 12 上运行。
- **Windows**：`package.ps1` 默认设置 `RUSTFLAGS="-C target-feature=+crt-static"`，生成不依赖 VC++ Redistributable 的单个 `.exe`；如已有自定义 `RUSTFLAGS` 会尊重原值。
- **CUDA**：release 流程不构建 CUDA 版本；需要时在带 CUDA 工具链的机器上执行 `CANDLE_CUDA=1 ./scripts/build.sh`，然后按相同目录结构手工打包或修改 `.github/workflows/release.yml` 的矩阵。

### 8.5 使用 GitHub Actions 自动发布

仓库已包含两个 workflow：

- `.github/workflows/ci.yml`：在 Ubuntu、Windows、macOS 上运行测试，并在 Ubuntu 上运行 `cargo fmt --check` / `clippy -D warnings`。
- `.github/workflows/release.yml`：推送 `v*` tag 时并行构建 4 个平台的独立包，生成 `.sha256`，并自动创建 GitHub Release；也可以手动 `workflow_dispatch` 只构建 artifact 不发布。

发布步骤：

```bash
# 1) 版本号必须与 tag 一致；当前 Cargo.toml 为 0.1.0，发布 1.0.0 前先修改：
#    Cargo.toml: version = "1.0.0"
#    然后在本地 cargo check 一次，让 Cargo.lock 同步版本号
git add Cargo.toml Cargo.lock
git commit -m "release v1.0.0"
git push origin main

# 2) 打 tag 并推送，触发 Release workflow
git tag v1.0.0
git push origin v1.0.0
```

注意：

- workflow 会校验 **tag 去掉 `v` 后必须等于 `Cargo.toml` 的 `version`**，不一致会直接失败，避免包名和二进制 `--version` 不一致。
- 只推分支不会发布 Release；推 `v*` tag 才会创建 GitHub Release。也可以在 Actions 页面手动触发 `Release`，下载 workflow artifact 自行分发。
- Release assets 包含 4 个平台压缩包及各自的 `.sha256`，不包含模型和 `models.zip`。
- 不要把 `models/` 或 `models.zip` 提交到 Git；模型请通过下载器、内网文件服务器或对象存储分发。

### 8.6 签名与运行库说明

- **macOS**：打包脚本会做 ad-hoc 签名（`codesign --force --sign -`），便于 Apple Silicon 启动。公开分发建议使用 Developer ID 签名并 notarize；未签名/未公证的包首次运行可能被 Gatekeeper 拦截，可执行 `xattr -dr com.apple.quarantine candle-serve-*.tar.gz` 或在「系统设置 → 隐私与安全性」中允许。
- **Windows**：静态 CRT 版本不依赖 VC++ 运行库；未做代码签名时 SmartScreen 可能提示“未知发布者”，正式分发建议用 `signtool` 签名。
- **Linux**：release 包依赖 glibc（≥2.35）和系统基础库，不依赖 Rust、OpenSSL 或 Python；需要更老的发行版时，可在对应系统上构建或改用 Docker。
- **模型**：BGE-M3 的 `pytorch_model.bin` 通过 Candle 的 pickle 读取器加载，请只分发可信来源的模型文件。

---

## 9. 部署方式

### 9.1 手动部署与启动（Linux / macOS / Windows）

不依赖任何脚本，三步即可跑起来：解压 → 下载模型 → 启动。下面的命令假设已经拿到 release 包（见第 8 节），或者已在本机执行过 `cargo build --release`。

通用说明：

- `config/config.toml` 中 `models_dir = "../models"` 是相对于配置文件所在目录解析的，所以启动时务必带 `--config`。
- 模型约 4.8 GB。下载慢或直连失败时加 `--endpoint https://hf-mirror.com` 和 `--proxy http://192.168.3.3:8090`；已有 `models/` 目录时直接跳过下载。
- 服务默认监听 `0.0.0.0:8080`，本机验证用 `http://127.0.0.1:8080`。
- `--config` 是全局参数，放在子命令前后都可以；`--host`、`--port`、`--api-key`、`--device` 只属于 `serve`。

#### Linux（x86_64）

```bash
# 1) 解压
tar -xzf candle-serve-0.1.0-x86_64-unknown-linux-gnu.tar.gz
cd candle-serve-0.1.0-x86_64-unknown-linux-gnu

# 2) 下载模型（已有 models/ 时跳过）
./bin/candle-serve download --output ./models \
  --endpoint https://hf-mirror.com \
  --proxy http://192.168.3.3:8090

# 3) 前台启动（Ctrl+C 退出）
./bin/candle-serve serve --config config/config.toml

# 常用覆盖项：监听地址 / 端口 / 设备 / API Key
./bin/candle-serve serve --config config/config.toml \
  --host 0.0.0.0 --port 8080 --device cpu

# 4) 后台启动
nohup ./bin/candle-serve serve --config config/config.toml \
  > candle-serve.log 2>&1 &
echo $! > candle-serve.pid

# 5) 验证
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/models

# 6) 停止
kill "$(cat candle-serve.pid)"
```

源码目录部署时把 `./bin/candle-serve` 换成 `./target/release/candle-serve` 即可，其余命令不变。

#### macOS（Apple Silicon / Intel）

```bash
# 1) 解压（Intel 机器换成 x86_64-apple-darwin 包）
tar -xzf candle-serve-0.1.0-aarch64-apple-darwin.tar.gz
cd candle-serve-0.1.0-aarch64-apple-darwin

# 2) 解除 Gatekeeper 隔离标记（未公证的包首次运行会被拦截）
xattr -dr com.apple.quarantine .
# 或在「系统设置 → 隐私与安全性」中点击“仍要打开”

# 3) 下载模型（已有 models/ 时跳过）
./bin/candle-serve download --output ./models \
  --endpoint https://hf-mirror.com \
  --proxy http://192.168.3.3:8090

# 4) 前台启动
./bin/candle-serve serve --config config/config.toml

# 5) 后台启动
nohup ./bin/candle-serve serve --config config/config.toml \
  > candle-serve.log 2>&1 &
echo $! > candle-serve.pid

# 6) 验证与停止
curl -s http://127.0.0.1:8080/health
kill "$(cat candle-serve.pid)"
```

需要 Metal 加速时，用 `FEATURES="metal" ./scripts/package.sh` 重新打包，或源码执行 `CANDLE_METAL=1 ./scripts/build.sh`，然后在 `config.toml` 里设 `device = "metal"`（需要完整 Xcode）。

#### Windows（PowerShell）

```powershell
# 1) 解压
Expand-Archive .\candle-serve-0.1.0-x86_64-pc-windows-msvc.zip -DestinationPath C:\
cd C:\candle-serve-0.1.0-x86_64-pc-windows-msvc

# 2) 下载模型（已有 models\ 时跳过）
.\bin\candle-serve.exe download --output .\models `
  --endpoint https://hf-mirror.com `
  --proxy http://192.168.3.3:8090

# 3) 前台启动（Ctrl+C 退出）
.\bin\candle-serve.exe serve --config config\config.toml

# 覆盖监听端口 / 设备
.\bin\candle-serve.exe serve --config config\config.toml --port 8080 --device cpu

# 4) 后台启动（隐藏窗口，日志写入文件）
Start-Process -FilePath "$PWD\bin\candle-serve.exe" `
  -ArgumentList "serve","--config","$PWD\config\config.toml" `
  -RedirectStandardOutput "$PWD\candle-serve.log" `
  -RedirectStandardError  "$PWD\candle-serve.err.log" `
  -WindowStyle Hidden

# 5) 验证
Invoke-RestMethod http://127.0.0.1:8080/health
Invoke-RestMethod http://127.0.0.1:8080/v1/models

# 6) 停止
Get-Process candle-serve -ErrorAction SilentlyContinue | Stop-Process
```

如果 PowerShell 执行策略阻止脚本，可先执行 `Set-ExecutionPolicy -Scope Process Bypass`；这不影响直接运行 `candle-serve.exe`。

#### 常用操作对照

| 操作 | Linux / macOS | Windows |
|---|---|---|
| 前台启动 | `./bin/candle-serve serve --config config/config.toml` | `.\bin\candle-serve.exe serve --config config\config.toml` |
| 指定端口 | `--port 9000` | `--port 9000` |
| 指定设备 | `--device cpu` / `metal` / `cuda` | `--device cpu` / `cuda` |
| 设置 API Key | `--api-key sk-local` | `--api-key sk-local` |
| 查看模型状态 | `./bin/candle-serve models --config config/config.toml` | `.\bin\candle-serve.exe models --config config\config.toml` |
| 校验配置 | `./bin/candle-serve check --config config/config.toml` | `.\bin\candle-serve.exe check --config config\config.toml` |
| 停止后台进程 | `kill "$(cat candle-serve.pid)"` | `Get-Process candle-serve \| Stop-Process` |

也可以用环境变量代替命令行参数：`CANDLE_SERVE_CONFIG`、`CANDLE_SERVE_HOST`、`CANDLE_SERVE_PORT`、`CANDLE_SERVE_API_KEY`、`CANDLE_SERVE_DEVICE`、`CANDLE_SERVE_MODELS_DIR`，详见第 7 节。

### 9.2 脚本部署

- `scripts/build.sh`：编译 release，可在 macOS/Linux 使用；`CANDLE_NATIVE=0` 可关闭 `target-cpu=native`。
- `scripts/run.sh`：启动服务，透传 `--port`、`--device` 等参数。
- `scripts/download.sh`：下载模型并自动续传。
- `scripts/quickstart.sh`：安装 Rust、下载、编译、启动。
- `scripts/install_rust.sh`：安装 Rust。
- `scripts/package.sh` / `scripts/package.ps1`：构建并打包独立 release 压缩包。

Windows 对应文件：`install_rust.ps1`、`build.ps1`、`download.ps1`、`run.ps1`、`quickstart.ps1`。

### 9.3 systemd（Linux）

把 release 包解压/移动到 `/opt/candle-serve`（包内已经是 `bin/`、`config/`、`models/`、`scripts/` 布局）：

```bash
sudo useradd -r -s /usr/sbin/nologin candle
sudo mv candle-serve-<version>-x86_64-unknown-linux-gnu /opt/candle-serve
sudo chown -R candle:candle /opt/candle-serve

# 以服务用户下载模型（也可以直接把已有 models/ 拷进来）
cd /opt/candle-serve
sudo -u candle ./scripts/download.sh

sudo cp deploy/candle-serve.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now candle-serve
sudo journalctl -u candle-serve -f
```

### 9.4 macOS launchd（可选）

```bash
sudo mv candle-serve-<version>-aarch64-apple-darwin /opt/candle-serve
sudo chown -R "$USER":$(id -gn) /opt/candle-serve
cd /opt/candle-serve
./scripts/download.sh

cp deploy/com.candle-serve.plist ~/Library/LaunchAgents/
launchctl unload ~/Library/LaunchAgents/com.candle-serve.plist 2>/dev/null || true
launchctl load -w ~/Library/LaunchAgents/com.candle-serve.plist
launchctl list | grep candle-serve
```

日志位于 `/opt/candle-serve/candle-serve.log`。Apple Silicon 用 `aarch64-apple-darwin` 包，Intel 用 `x86_64-apple-darwin` 包。

### 9.5 Windows 服务（NSSM / 任务计划程序）

把 release 包解压到 `C:\candle-serve`，用 NSSM 注册为 Windows 服务（可选）：

```powershell
nssm install candle-serve "C:\candle-serve\bin\candle-serve.exe" `
  "serve --config C:\candle-serve\config\config.toml"
nssm set candle-serve AppDirectory "C:\candle-serve"
nssm set candle-serve AppStdout "C:\candle-serve\candle-serve.log"
nssm set candle-serve AppStderr "C:\candle-serve\candle-serve.err.log"
nssm start candle-serve
```

没有 NSSM 时，也可以用“任务计划程序”创建开机任务：

```powershell
schtasks /Create /TN candle-serve /SC ONSTART /RU SYSTEM /RL HIGHEST /F `
  /TR "\"C:\candle-serve\bin\candle-serve.exe\" serve --config \"C:\candle-serve\config\config.toml\""
schtasks /Run /TN candle-serve
```

源码仓库中也可以把路径换成 `C:\candle-serve\target\release\candle-serve.exe`。

### 9.6 Docker

见第 5 节。`models` 目录以 volume 方式挂载，升级镜像不会重复下载模型。

---

## 10. 性能与内存建议

- 首次请求会加载权重，耗时通常几秒到几十秒；之后请求直接复用。
- `max_loaded_models = 2` 时，最多常驻两个模型；切换模型会触发 LRU 淘汰，下一次请求重新加载。
- 只做 Embedding：可把 `max_loaded_models` 设为 `0` 或 `1`，并只保留 `bge-m3`。
- BGE-M3 支持 8192 token，但长文本的注意力开销是平方级；默认限制为 2048，可按需调大。
- Chat 默认最大上下文 4096，`max_tokens` 会被自动裁剪到上下文剩余空间。
- `dtype = "f16"` 可以降低内存占用，但 CPU 上可能更慢；Embedding 建议保持 `f32`。在 Apple Silicon 上启用 Metal 后使用 f16 通常最快。
- 同一模型的请求会串行执行（每个模型一把推理锁），不同模型可并发的程度取决于内存和 CPU。

### 10.1 实测参考（Apple M4 / 16 GB / macOS / CPU f32）

测试脚本：`python3 scripts/benchmark.py`，服务为 release 构建，短文本为中文，温度 0。数值为预热后多次请求平均值，仅用于横向比较。

Embedding：

| 模型 | 场景 | 延迟 | 吞吐 |
|---|---|---:|---:|
| BGE-M3 | 单条短文本 | 57.0 ms | 17.5 req/s |
| BGE-M3 | 批量 9 条 | 174.3 ms | 51.6 texts/s |
| BGE-M3 | 批量 32 条 | 498.8 ms | 64.2 texts/s |
| BGE-M3 | 单条 771 token | 2072 ms | 372 token/s |
| XLM-R base | 单条短文本 | 20.6 ms | 48.5 req/s |
| XLM-R base | 批量 9 条 | 57.7 ms | 155.8 texts/s |
| XLM-R base | 批量 32 条 | 159.3 ms | 200.9 texts/s |
| XLM-R base | 单条 512 token | 418.6 ms | 1223 token/s |

Chat（非流式，包含 prompt prefill）：

| 模型 | 场景 | 延迟 | 解码速度 |
|---|---|---:|---:|
| Qwen2.5-0.5B | prompt 36 + 输出 64 | 2.63 s | 24.3 token/s |
| Qwen2.5-0.5B | prompt 44 + 输出 128 | 5.41 s | 23.7 token/s |
| Qwen2.5-0.5B | prompt 780 + 输出 32 | 4.37 s | prefill ≈360 token/s |
| SmolLM2-360M | prompt 37 + 输出 26（EOS 提前结束） | 0.90 s | 28.8 token/s |
| SmolLM2-360M | prompt 40 + 输出 128 | 4.41 s | 29.0 token/s |
| SmolLM2-360M | prompt 617 + 输出 30 | 3.78 s | prefill ≈376 token/s |

流式（短 prompt）：Qwen2.5-0.5B TTFT 约 146 ms、稳定输出约 25 token/s；SmolLM2-360M TTFT 约 138 ms、稳定输出约 34 token/s（Smol 输出较短，样本波动较大）。

冷启动加载与常驻内存（单模型进程、f32）：

| 模型 | 加载耗时 | RSS |
|---|---:|---:|
| BGE-M3 | 1.26 s | ≈1.7 GB |
| XLM-R base | 2.13 s | ≈1.5 GB |
| Qwen2.5-0.5B | 2.74 s | ≈2.0 GB |
| SmolLM2-360M | 1.28 s | ≈1.6 GB |

Qwen2.5-0.5B + SmolLM2-360M 同时常驻时，服务进程 RSS 约 4.4 GB。macOS 会压缩部分内存，RSS 只作参考；文件缓存命中时模型加载可降到 0.3~1.8 s。

质量观察：BGE-M3 的相关/无关句余弦相似度约 `0.872 / 0.434`，区分度良好；XLM-R base 未针对句向量训练，相关/无关句约 `0.997 / 0.995`，不适合直接做语义检索，建议用于编码器特征或微调后使用。Qwen2.5-0.5B 中文表达更自然，但小模型仍可能出现事实错误；SmolLM2-360M 英文更流畅，中文能力较弱。

---

## 11. 常见问题

**Q：为什么没有 `Qwen2.5-0.3B`？**
A：官方没有该尺寸。请求 `qwen2.5-0.3b` 会路由到 0.5B。若要使用社区 0.3B，请确认其提供 `*.safetensors`、`config.json`、`tokenizer.json`，然后新增配置：

```toml
[[models]]
id = "qwen2.5-0.3b-custom"
type = "chat"
path = "qwen2.5-0.3b-custom"
family = "qwen2"
```

**Q：下载超时 / 连接 huggingface.co 失败？**
A：确认 `scripts/proxy.env` 中的代理可访问；或使用镜像：

```bash
./scripts/download.sh --endpoint https://hf-mirror.com
```

**Q：BGE-M3 只有 `pytorch_model.bin`，能加载吗？**
A：可以，Candle 支持读取 PyTorch pth。若遇到 pickle 解析问题，可用仓库内的 `scripts/convert_to_safetensors.py` 转换后重试。

**Q：首次请求很慢 / 内存突然上涨？**
A：这是懒加载权重导致的。可在启动后先发一次请求预热，或把常用的两个模型先请求一遍。

**Q：401 Unauthorized？**
A：配置了 `api_key` 后，所有 `/v1/*` 请求都需要：

```bash
-H "Authorization: Bearer $CANDLE_SERVE_API_KEY"
```

`/health` 和 `/` 不需要鉴权。

**Q：Windows 编译报 `link.exe not found`？**
A：安装 Visual Studio 2022 Build Tools，选择“使用 C++ 的桌面开发”，然后在 “x64 Native Tools Command Prompt” 中执行编译。

**Q：端口被占用？**
A：`./scripts/run.sh --port 9000`，或修改配置文件的 `server.port`。

**Q：如何启用 macOS Metal？**

```bash
CANDLE_METAL=1 ./scripts/build.sh
# config/config.toml: device = "metal"
./scripts/run.sh
```

**Q：Docker 容器访问不到代理？**
A：容器内的 `127.0.0.1` 是容器自身。请把代理地址改成宿主机局域网 IP（默认 `192.168.3.3:8090` 就是局域网地址）。

---

## 12. 目录结构

```
candle-serve/
├── Cargo.toml
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .github/workflows/
│   ├── ci.yml                  # 三平台测试 + fmt/clippy
│   └── release.yml             # tag 触发四平台独立包 + GitHub Release
├── config/
│   ├── config.toml             # 本机配置
│   └── config.docker.toml      # 容器配置
├── src/
│   ├── main.rs                 # CLI
│   ├── server.rs               # axum 路由与启动
│   ├── api.rs                  # OpenAI 兼容接口
│   ├── manager.rs              # 懒加载 + LRU
│   ├── download.rs             # HF 下载器（续传/代理/镜像）
│   ├── config.rs
│   ├── error.rs
│   └── models/
│       ├── encoder.rs          # XLM-R / BGE-M3 encoder
│       ├── causal.rs           # Qwen2 / Llama(SmolLM2)
│       ├── sampling.rs
│       ├── template.rs         # Jinja chat_template
│       └── weights.rs
├── scripts/                    # 构建、运行、下载、打包、benchmark 脚本
├── deploy/
│   ├── candle-serve.service    # systemd
│   └── com.candle-serve.plist  # launchd
├── models/                     # 下载后生成，git 忽略
└── dist/                       # package.sh / package.ps1 产物，git 忽略
```

## 13. 开发

```bash
cargo fmt
cargo clippy --all-targets
cargo test
cargo build --release
```

接口字段与 OpenAI 保持兼容，但只实现小模型常用子集（单个 `n`、无工具调用执行、无多模态）。模型权重来自 Hugging Face，请遵守各模型许可证。

安全提示：服务默认监听 `0.0.0.0:8080` 且不做沙箱隔离。对公网开放时请设置 `api_key`、放在反向代理/内网之后，并只挂载可信的模型文件（BGE-M3 的 `pytorch_model.bin` 通过 Candle 的 pickle 读取器加载）。

## 14. License

MIT。第三方模型权重遵循其各自许可证（BGE-M3: MIT；XLM-R: MIT；Qwen2.5: Apache-2.0；SmolLM2: Apache-2.0）。
