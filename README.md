# Sakura Translate MCP

[English](README.md) · [简体中文](README.zh-CN.md) · [Agent workflow](docs/AGENT_WORKFLOW.md)

**Local-first batch translation for visual novels (Galgame), game localization and documents, from the AI agent you already use.**

Let the agent handle the engineering. Let Sakura handle the translation.

Because not every visual novel has an official translation, and not every text needs to be sent to the cloud. If you know, you know.

SakuraLLM specializes in Japanese to Simplified Chinese. The generic prompt supports other languages through a compatible model. Use this server to translate extracted game dialogue, UI strings, localization files or subtitles; let your agent handle engine-specific extraction, editorial review and write-back.

- **Local or external inference.** Native Sakura v1/v2 prompts and managed llama.cpp startup/idle shutdown; reuse an existing compatible endpoint if preferred.
- **Preserve game syntax.** Deterministic placeholder checks, retries and flagged candidates for review. Structured files preserve non-translated fields; JSON/YAML are reserialized rather than byte-preserved.
- **Resume long jobs.** SQLite cache and paginated job reports reduce repeated translation work when rerunning with matching settings.
- **Keep the workflow yours.** Eleven stdio MCP tools for your existing agent, without a second translation GUI or agent.

Use the [small reproducible example](docs/DEMO.md) to preview a synthetic game file, translate it, inspect flags and check its structure. This is a batch worker, not a live OCR translator or an automatic game-engine patcher.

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

| Workflow | Where text goes | Controls and review | Automation |
|---|---|---|---|
| Sakura Translate MCP | Configured endpoint, local by default | Exact checks, retries, paginated job reports | Eleven stdio tools and a resume cache |
| Cloud translation API | Provider endpoint | Depends on provider and integration | Write an API client or use an integration |
| Desktop translation GUI | Depends on selected engine | Usually reviewed in the editor | Depends on the application's export and scripting support |

## Quickstart

Use Python 3.12+ and uv. Install directly from GitHub (or from a local checkout with `uv tool install .`) and choose **one** setup below.

```sh
uv tool install git+https://github.com/BAsComahh/sakura-translate-mcp
sakura-translate-mcp --help
```

For a temporary run without installing use `uvx --from git+https://github.com/BAsComahh/sakura-translate-mcp sakura-translate-mcp doctor`. For development use `uv sync --extra dev` and prefix commands with `uv run`.

### A · External OpenAI-compatible backend

Start Ollama with a downloaded chat model (for example `ollama pull qwen3:8b`), or load a model and start the local server in LM Studio. Generate the configuration once.

```sh
sakura-translate-mcp init --mode external
sakura-translate-mcp doctor --json
```

Edit `sakura-translate-mcp.toml` to match the endpoint and model ID returned by `GET /v1/models`. For LM Studio a common URL is `http://127.0.0.1:1234/v1`. For vLLM or an existing llama-server use its actual port.

```toml
[backend]
base_url = "http://127.0.0.1:11434/v1"
model_alias = "qwen3:8b"

[translation]
default_prompt_profile = "generic"
default_source_lang = "ja"
default_target_lang = "zh-CN"
```

Set `SAKURA_TRANSLATE_API_KEY` in the server environment if Bearer authentication is required. External mode never starts or stops your backend. Diagnostics query the models route. Translation calls the chat route directly, so a backend with no models route may still translate.

### B · Managed llama.cpp

Install a recent llama.cpp build suitable for your GPU or CPU and put `llama-server` on PATH. Run these commands from the directory where you want the configuration and models.

```sh
sakura-translate-mcp init --mode managed
sakura-translate-mcp download v2.0beta1-q6k
sakura-translate-mcp doctor
```

| Preset | Size (GB) | Profile |
|---|---:|---|
| `v2.0beta1-q6k` | 12.12 | `sakura_v2` |
| `v2.0beta1-q4km` | 9.00 | `sakura_v2` |
| `v1.0-q6k` | 12.12 | `sakura_v1` |
| `v1.0-q4km` | 8.99 | `sakura_v1` |

Downloads go to `./models`. Use `--output-dir` to change the folder or `--mirror hf-mirror.com` to change the host. Repeat an interrupted command to resume its `.part` file. All four presets check size and SHA-256 before publication. For a different preset, update `model_path`, `model_alias` and the prompt profile together.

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

An idle managed endpoint may report `unreachable` before the first translation. Check the executable, model and conflicts first. The server starts on demand, checks for competing processes and busy ports, and stops its own child after 600 idle seconds (0 disables the timer). A busy launch port always blocks startup. Check `logs/llama-server.log` for unsupported flags. Empty `device` omits `--device`. Set `disable_reasoning = false` to omit `--reasoning off`.

## Connect an MCP client

Paste the JSON printed by `init` into the MCP configuration for Antigravity, Claude Code or Cursor. Merge the server entry if `mcpServers` already exists. The command defaults to `serve`. To run an unpackaged checkout via uvx, replace both absolute placeholders below.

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

**Configuration order** is `SAKURA_TRANSLATE_*`, legacy `TRANSLATE_MCP_*`, one TOML file, then built-in defaults. The first file wins in this order.

1. `SAKURA_TRANSLATE_CONFIG` (explicit paths must exist)
2. `./sakura-translate-mcp.toml`
3. `~/.config/sakura-translate-mcp/config.toml`

Relative paths in TOML resolve from its folder. Relative environment values and tool arguments use the process working directory. Use absolute file arguments in clients. Environment keys mirror uppercase settings, for example `SAKURA_TRANSLATE_MODEL_PATH`, `SAKURA_TRANSLATE_BASE_URL` and `SAKURA_TRANSLATE_DEFAULT_PROMPT_PROFILE`. Use JSON arrays for `EXTRA_ARGS` and `CONFLICT_CHECK_PORTS`. See the [complete example](sakura-translate-mcp.example.toml). `init --output custom.toml` chooses a different file. `--force` replaces it.

### Optional · Named model profiles

For a single model, the setup above is enough. For multiple backends, insert the root-level selector before any TOML table, then append named profiles to the same file:

```toml
# At the top of the file, before [backend]
default_model = "sakura"

# At the end of the file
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

The example assumes the named endpoints/models are installed separately. Run `translate_list_models` to inspect configuration, not to download models. Pass `model: "sakura"` or `model: "ollama"` inside `params` for `translate_server_start`, `translate_text`, `translate_batch` or `translate_file`. The selected profile stays active until switched again; omit `model` to use the active profile. A file dry run does not switch or start a model. In managed mode, switching can stop the server's own child; it does not promise simultaneous residency of multiple models. For a profile-specific external API key, use `api_key_env` to name the environment variable, not the secret itself.

## MCP tools

Wrap arguments in `params`. Each tool supports `response_format` set to `json` (default) or `markdown`. Try `translate_text` with the following arguments.

```json
{"params":{"text":"\\N[1]、桜はどこ？","glossary":[{"src":"桜","dst":"小樱","info":"人名"}]}}
```

| Tool | Purpose and key arguments |
|---|---|
| `translate_list_models` | List configured profiles, current selection, default languages and backend mode. |
| `translate_health` | Check readiness, model IDs, paths and potential conflicts. |
| `translate_server_start` | Start the managed child or probe the external endpoint. |
| `translate_server_stop` | Release the managed child and its GPU memory. |
| `translate_text` | Translate `text` with optional `context_pairs`, `style_note` and glossary. |
| `translate_batch` | Translate 1–200 `items` with stable `id` and `text`. Inspect `flagged_items`. |
| `translate_file` | Preview `input_path` with `dry_run`, then write `output_path`. |
| `translate_job_status` | List jobs or page through `job_id` with `only_flagged`, `offset` and `limit`. |
| `translate_glossary_get` | Search `glossary_path` by `query` or `category`, page by `offset` and `limit`. |
| `translate_glossary_upsert` | Merge `entries` keyed by `src` into `glossary_path`. |
| `translate_glossary_delete` | Remove exact `sources` from `glossary_path`. |

### Translation and review

- **Profiles.** [Sakura v2](https://huggingface.co/SakuraLLM/Sakura-14B-Qwen3-v2.0beta1-GGUF) uses paired source and target history without a system turn. [Sakura v1](https://huggingface.co/SakuraLLM/Sakura-14B-Qwen2.5-v1.0-GGUF) adds the official system prompt. Both use `src->dst #info` for matched terms. `generic` uses XML boundaries for Qwen3, Gemma, Hunyuan-MT and other chat models.
- **Batching.** `parallel` runs independent requests. `packed` groups adjacent single lines (default 8) and retries individually if alignment or validation fails. `auto_context_window` supplies up to eight previous pairs and serializes dependent work.
- **Protection.** Choose `auto`, `rpgmaker`, `printf`, `braces`, `richtext` or `none` and optionally add `custom_placeholder_patterns`. Corrupted controls trigger a retry with sentinels such as `⟦P0⟧`. Checks include missing or reordered tokens, empty output, line counts, repetition, kana and length. Review both `repaired` and `needs_review`.
- **Files.** Use UTF-8 with or without BOM. Supports `.json`, `.yaml`/`.yml`, `.csv`/`.tsv`, `.txt`, subtitles (`.srt`, `.ass`/`.ssa`, `.vtt`), Markdown (`.md`/`.markdown`), and localization catalogs (`.po`, `.ini`, `.properties`, `.strings`). Select keys/sections with `json_keys` and `exclude_keys`, or CSV/TSV columns with `source_column` and `target_column`. Subtitles, Markdown, `.po`, `.ini`, `.properties`, and `.strings` use lossless span replacement so comments, formatting, code blocks, links, headers, and timings remain intact. JSON/YAML are serialized again, so formatting and YAML comments can change; expand YAML aliases first.
- **Resume.** Repeat an interrupted call with the same settings to reuse validated results. Use `force_retranslate` to bypass lookup. Existing destinations require `overwrite=true`. Failed entries keep the source in file output. Inspect candidates via `translate_job_status`. See the [agent playbook](docs/AGENT_WORKFLOW.md).

## Reference benchmark

On an RX 7900 XT with ROCm and Sakura 14B v2 Q6_K, the reference run measured **~52–53 tokens/s**, **40 lines in 6.83 s** across four slots (**5.85 lines/s**) and **100% control-code preservation** on that sample. Throughput and accuracy depend on the input, quantization and hardware.

## Privacy and license

Use trusted clients and configuration. File tools run with the server user's permissions. The cache stores source text, translations and job paths locally. External endpoints receive prompts including matched terms and context. A cloud-based host agent may also see the source text or tool responses depending on how it uses the tools; local inference is not a guarantee that the entire workflow stays on-device. Keep the config, cache, logs and game assets private. The code is [MIT licensed](LICENSE). The linked Sakura model cards specify separate CC BY-NC-SA 4.0 terms. Weights are downloaded separately.
