# Sakura Translate MCP

[English](README.md) · [简体中文](README.zh-CN.md) · [Agent workflow](docs/AGENT_WORKFLOW.md)

**面向 Galgame / 视觉小说、游戏汉化与文档本地化的本地优先批量翻译 MCP，直接接入你已有的 AI Agent。**

让 Agent 负责工程，让 Sakura 负责翻译。

并不是每部视觉小说都有官方译本，也不是每段文本都需要发送到云端。懂的都懂。

SakuraLLM 擅长日译简中；其他语言组合可通过兼容模型使用通用提示词。直接翻译已提取的游戏对话、界面文本、本地化资源或字幕，具体引擎的文本提取、润色和回写仍由 Agent 或配套工具负责。

- **本地或外部推理：** 支持原生 Sakura v1/v2 提示词，按需启动和空闲关闭托管 llama.cpp；也可接入已有兼容端点。
- **保护游戏语法：** 确定性占位符校验、重试与候选译文复核。结构化文件保留未选中的字段，JSON/YAML 会重新序列化，并非逐字节保留。
- **长任务断点续译：** SQLite 缓存与分页任务报告，相同设置下重跑可减少重复翻译。
- **复用现有工作流：** 十一个 stdio MCP 工具，接入既有 Agent，不需要另开一套翻译 GUI 或 Agent。

[小型可复现示例](docs/DEMO.md)展示如何预览自制测试文件、翻译、检查标记以及校验数据结构。这里专注批量翻译，不做实时 OCR，也不承诺自动适配任意游戏引擎生成补丁。

```text
Antigravity / Claude Code / Cursor
              │ stdio · JSON-RPC
              ▼
   sakura_translate_mcp  ──────────────► glossary.json
              │                          SQLite WAL · cache + jobs
              ▼                                  ▲
   extract → match terms → prompt → validate ─────┘
                             │          │
                             ▼          └── retry → review → atomic output
                    /v1/chat/completions
                     ├─ managed  · llama-server + GGUF
                     └─ external · Ollama / LM Studio / vLLM / llama-server
```

| 工作方式 | 文本去向 | 控制符与校对 | 自动化 |
|---|---|---|---|
| Sakura Translate MCP | 默认在本机，可指定端点 | 精确校验、重试、分页任务报告 | 十一个 stdio 工具与断点缓存 |
| 云翻译 API | 服务商端点 | 取决于服务商与集成方式 | 编写 API 客户端或使用现有集成 |
| 桌面翻译软件 | 取决于所选引擎 | 通常在编辑器内校对 | 取决于导出与脚本支持 |

## 快速开始

需要 Python 3.12 及以上版本和 uv。可直接从 GitHub 安装（或在本地源码目录用 `uv tool install .`），将可执行文件加入 PATH，然后选择以下**一种**配置方式。

```sh
uv tool install git+https://github.com/BAsComahh/sakura-translate-mcp
sakura-translate-mcp --help
```

免安装临时运行可用 `uvx --from git+https://github.com/BAsComahh/sakura-translate-mcp sakura-translate-mcp doctor`。开发时用 `uv sync --extra dev` 安装依赖，命令前加 `uv run`。

### A · 外部 OpenAI 兼容服务

启动 Ollama 并准备聊天模型（例如 `ollama pull qwen3:8b`），或在 LM Studio 中加载模型并启动本地服务。首次使用时生成配置。

```sh
sakura-translate-mcp init --mode external
sakura-translate-mcp doctor --json
```

编辑 `sakura-translate-mcp.toml`，填写实际端点以及 `GET /v1/models` 返回的模型 ID。LM Studio 常用 `http://127.0.0.1:1234/v1`。vLLM 或已有的 llama-server 请填写实际端口。

```toml
[backend]
base_url = "http://127.0.0.1:11434/v1"
model_alias = "qwen3:8b"

[translation]
default_prompt_profile = "generic"
default_source_lang = "ja"
default_target_lang = "zh-CN"
```

需要 Bearer 认证时，在服务进程的环境中设置 `SAKURA_TRANSLATE_API_KEY`。外部模式不会启动或停止后端。诊断会查询模型列表，翻译则直接请求聊天接口，因此缺少模型列表接口的后端仍可能正常翻译。

### B · 托管 llama.cpp

安装适用于本机 GPU 或 CPU 的近期 llama.cpp 版本，将 `llama-server` 加入 PATH。在准备存放配置与模型的目录运行以下命令。

```sh
sakura-translate-mcp init --mode managed
sakura-translate-mcp download v2.0beta1-q6k
sakura-translate-mcp doctor
```

| 预设 | 大小（GB） | 提示词 |
|---|---:|---|
| `v2.0beta1-q6k` | 12.12 | `sakura_v2` |
| `v2.0beta1-q4km` | 9.00 | `sakura_v2` |
| `v1.0-q6k` | 12.12 | `sakura_v1` |
| `v1.0-q4km` | 8.99 | `sakura_v1` |

默认下载到 `./models`。可用 `--output-dir` 改目录，或用 `--mirror hf-mirror.com` 切换镜像。中断后重新运行同一命令即可续传 `.part` 文件。四个预设都会在文件就绪前校验大小和 SHA-256。更换预设时，请同步修改 `model_path`、`model_alias` 和提示词配置。

```toml
[backend]
llama_server_path = "llama-server"
model_path = "./models/sakura-14b-qwen3-v2.0beta1-q6k.gguf"
model_alias = "Sakura-14B-Qwen3-v2.0beta1-Q6_K"
host = "127.0.0.1"
port = 8082
device = ""
parallel_slots = 4
ctx_size = 8192
auto_start = true
idle_timeout_seconds = 600
conflict_check_ports = [8080]
disable_reasoning = true
extra_args = []

[translation]
default_prompt_profile = "sakura_v2"

[storage]
cache_dir = "./.cache"
log_dir = "./logs"
```

首次翻译前，空闲的托管端点可能显示 `unreachable`。先确认程序、模型和冲突检查结果。服务按需启动，会检查其他进程和端口占用，空闲 600 秒后只关闭自己启动的子进程（设为 0 可关闭计时）。启动端口被占用时始终拒绝启动。不支持的参数可在 `logs/llama-server.log` 中排查。`device` 为空时省略 `--device`。将 `disable_reasoning` 设为 `false` 可省略 `--reasoning off`。

## 连接 MCP 客户端

将 `init` 输出的 JSON 粘贴到 Antigravity、Claude Code 或 Cursor 的 MCP 配置中。若已有 `mcpServers`，请合并服务条目。默认子命令为 `serve`。用 uvx 直接运行本地源码时，请替换下方两个绝对路径占位符。

```json
{
  "mcpServers": {
    "sakura_translate_mcp": {
      "command": "uvx",
      "args": ["--from", "/path/to/checkout", "sakura-translate-mcp", "serve"],
      "env": {"SAKURA_TRANSLATE_CONFIG": "/path/to/sakura-translate-mcp.toml"}
    }
  }
}
```

**配置优先级**从高到低依次为 `SAKURA_TRANSLATE_*`、旧版 `TRANSLATE_MCP_*`、单个 TOML 文件、内置默认值。配置文件按下列顺序选取第一个。

1. `SAKURA_TRANSLATE_CONFIG`（显式指定的文件必须存在）
2. `./sakura-translate-mcp.toml`
3. `~/.config/sakura-translate-mcp/config.toml`

TOML 中的相对路径以配置目录为基准。环境变量和工具参数中的相对路径以进程工作目录为基准。客户端建议使用绝对路径。环境变量使用大写配置项，例如 `SAKURA_TRANSLATE_MODEL_PATH`、`SAKURA_TRANSLATE_BASE_URL`、`SAKURA_TRANSLATE_DEFAULT_PROMPT_PROFILE`。`EXTRA_ARGS` 和 `CONFLICT_CHECK_PORTS` 可用 JSON 数组。参见[完整配置示例](sakura-translate-mcp.example.toml)。`init --output custom.toml` 可指定其他文件，`--force` 会覆盖该文件。

### 可选 · 多模型配置

只用一个模型时，前面的配置即可。若希望切换多个后端，在 TOML 任意表之前添加根级默认模型选择，然后在同一个配置文件末尾追加命名配置：

```toml
# 放在文件开头，[backend] 之前
default_model = "sakura"

# 追加到文件末尾
[models.sakura]
model_path = "./models/sakura-14b-qwen3-v2.0beta1-q6k.gguf"
model_alias = "Sakura-14B-Qwen3-v2.0beta1-Q6_K"
default_prompt_profile = "sakura_v2"
default_source_lang = "ja"
default_target_lang = "zh-CN"

[models.ollama]
base_url = "http://127.0.0.1:11434/v1"
model_alias = "qwen3:8b"
default_prompt_profile = "generic"
default_source_lang = "en"
default_target_lang = "zh-CN"
```

示例假设相关模型和端点已独立准备好。调用 `translate_list_models` 查看配置（不会下载模型）。在 `translate_server_start`、`translate_text`、`translate_batch` 或 `translate_file` 的 `params` 中传入 `model: "sakura"` 或 `model: "ollama"` 即可选择配置。选中的模型会持续生效，直到下次切换；不传 `model` 时使用当前配置。文件预览不会切换或启动模型。切换托管模型时可能关闭本服务自己的子进程，不保证多个模型同时驻留显存。外部端点若需单独的 API Key，请用 `api_key_env` 指定环境变量名，不要在 TOML 中写入密钥。

## MCP 工具

参数放在 `params` 中。所有工具均支持 `response_format`，可选 `json`（默认）或 `markdown`。可用以下参数调用 `translate_text`。

```json
{"params":{"text":"\\N[1]、桜はどこ？","glossary":[{"src":"桜","dst":"小樱","info":"人名"}]}}
```

| 工具 | 用途和主要参数 |
|---|---|
| `translate_list_models` | 查看命名模型、当前选择、默认语言组合与后端模式。 |
| `translate_health` | 查询就绪状态、模型 ID、路径和潜在冲突。 |
| `translate_server_start` | 启动托管子进程或探测外部端点。 |
| `translate_server_stop` | 停止托管子进程并释放显存。 |
| `translate_text` | 翻译 `text`，可提供 `context_pairs`、`style_note` 和术语表。 |
| `translate_batch` | 翻译 1–200 条含稳定 `id` 与 `text` 的 `items`，检查 `flagged_items`。 |
| `translate_file` | 用 `dry_run` 预览 `input_path`，然后写入 `output_path`。 |
| `translate_job_status` | 列出任务，或指定 `job_id`，用 `only_flagged`、`offset`、`limit` 分页查询。 |
| `translate_glossary_get` | 按 `query` 或 `category` 检索 `glossary_path`，用 `offset` 和 `limit` 分页。 |
| `translate_glossary_upsert` | 按 `src` 将 `entries` 合并到 `glossary_path`。 |
| `translate_glossary_delete` | 从 `glossary_path` 中删除与 `sources` 完全匹配的词条。 |

### 翻译与校对

- **提示词。** [Sakura v2](https://huggingface.co/SakuraLLM/Sakura-14B-Qwen3-v2.0beta1-GGUF) 用原文与译文交替提供上下文，省略系统提示词。[Sakura v1](https://huggingface.co/SakuraLLM/Sakura-14B-Qwen2.5-v1.0-GGUF) 加入官方系统提示词。两者都将命中词条格式化为 `src->dst #info`。`generic` 用 XML 分隔输入，适用于 Qwen3、Gemma、Hunyuan-MT 等聊天模型。
- **批处理。** `parallel` 并发处理独立文本。`packed` 合并连续单行（默认 8 行），对齐或校验失败时回退到逐行翻译。`auto_context_window` 最多提供前八组原译文，有上下文依赖的任务按顺序执行。
- **保护。** 可选 `auto`、`rpgmaker`、`printf`、`braces`、`richtext`、`none`，并通过 `custom_placeholder_patterns` 添加正则表达式。控制符损坏时以 `⟦P0⟧` 等标记重试。检测内容包括控制符缺失或错序、空译文、行数、重复、残留假名和长度。请复核 `repaired` 与 `needs_review` 两类结果。
- **文件。** 使用带或不带 BOM 的 UTF-8。支持 `.json`、`.yaml`/`.yml`、`.csv`/`.tsv`、`.txt`、字幕（`.srt`、`.ass`/`.ssa`、`.vtt`）、Markdown（`.md`/`.markdown`）及本地化资源文件（`.po`、`.ini`、`.properties`、`.strings`）。可用 `json_keys` 和 `exclude_keys` 筛选键名或 INI 分节，用 `source_column` 和 `target_column` 选择 CSV/TSV 列。字幕、Markdown、`.po`、`.ini`、`.properties` 与 `.strings` 采用无损区间回写，保留原有注释、代码块、链接目标、排版与时间轴；JSON/YAML 会重新序列化，排版可能改变且 YAML 注释会丢失，请先展开 YAML 别名。
- **续译。** 中断后使用相同设置再次调用即可复用通过校验的结果。`force_retranslate` 可跳过缓存读取。覆盖已有文件需设置 `overwrite=true`。校验失败的条目在输出文件中保留原文，可通过 `translate_job_status` 查看候选译文。参见[代理操作指南](docs/AGENT_WORKFLOW.md)。

## 参考性能

在 RX 7900 XT、ROCm 和 Sakura 14B v2 Q6_K 上，参考实测约 **52–53 token/秒**，四个并行槽位 **6.83 秒翻译 40 行**（**5.85 行/秒**），该样本的**控制符保留率为 100%**。吞吐量与准确率会随输入、量化方式和硬件而变化。

## 隐私与许可

仅使用可信客户端和配置。文件工具继承运行服务的用户权限。缓存会在本地保存原文、译文和任务路径。外部端点会收到含命中术语及上下文的提示词。云端宿主 Agent 也可能根据工具使用方式看到原文或工具返回；本地推理并不意味着整个工作流都不会离开设备。请妥善保管配置、缓存、日志和游戏资源。代码使用 [MIT 许可](LICENSE)。上文链接的 Sakura 模型卡另列 CC BY-NC-SA 4.0 许可，权重需单独下载。
