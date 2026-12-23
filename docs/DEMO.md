# Small batch-translation smoke test / 小型批量翻译验收

[English README](../README.md) · [简体中文](../README.zh-CN.md) · [Agent workflow](AGENT_WORKFLOW.md)

This original synthetic Japanese game scene contains five lines, including a repeated line, RPG Maker-style escaped control codes, braces, printf, rich text and a literal `\n` escape. It contains no game assets or proprietary scripts. The optional glossary is an invented place name. This is a **procedure, not a reported GPU benchmark**.

这是一份自制日文游戏场景，包括五条对话、重复句与常见控制符。下面是供实际使用时执行的验收步骤，不是已取得的 GPU 性能实测。

## 1. Preview without inference / 无推理预览

Set up and connect an MCP client using one README quickstart. Copy [demo-ja.json](../examples/demo-ja.json) and optionally [demo-glossary.json](../examples/demo-glossary.json) into a writable demo directory; substitute its absolute path for `/path/to/demo` in every argument.

Call the MCP tool `translate_file` with this JSON:

工具参数：

```json
{"params":{
  "input_path":"/path/to/demo/demo-ja.json",
  "output_path":"/path/to/demo/demo-zh.json",
  "json_keys":["text"],
  "glossary_path":"/path/to/demo/demo-glossary.json",
  "source_lang":"ja",
  "target_lang":"zh-CN",
  "placeholder_profile":"auto",
  "mode":"parallel",
  "job_id":"demo-ja-zh",
  "dry_run":true
}}
```

If not using the glossary, omit `glossary_path`. Expected selection: `total_items=5`; inspect `sample_keys` for `dialogue.0.text` through `dialogue.4.text`. IDs, voice paths, version and scene name are not selected. No inference or translated output file is expected.

## 2. Run and review / 翻译与复核

Check the active backend and profile. If using a named profile, add its exact name as `model` in the request. For a single-model configuration omit that argument. The configured `prompt_profile` should match the model: `sakura_v2` for Sakura v2, `sakura_v1` for v1, or `generic` for a compatible general multilingual model. Use an appropriate configured Japanese→Chinese model.

For the real run, change `dry_run` to `false`, apply the chosen model and profile if necessary, and preserve the source file. Keep the input path, model/backend, prompt profile, languages, glossary, validation and batching settings fixed for the subsequent cache check.

Inspect the summary (`status`, `completed_items`, `cached_items`, `flagged_items`, `flagged_preview`). Retrieve every flag, using the same job ID:

```json
{"params":{"job_id":"demo-ja-zh","only_flagged":true,"limit":20,"offset":0}}
```

Call `translate_job_status` to get that report. Continue using `next_offset` until `has_more` is false. A `repaired` line must be checked for both meaning and control placement. For `needs_review` the file retains the source; examine the candidate and resolve it before calling the translation complete. Sample even unflagged lines for meaning and terminology.

## 3. Check the output / 重新解析并验证

After the full call, `demo-zh.json` should exist. In the demo directory, run this dependency-free Python check against both files; it rejects changed non-text fields, missing or reordered fixture controls, and empty translations. It verifies the exact expected keys and controls for **this fixture**; it is not a general-purpose validator or a translation accuracy test. A source-retained line can still pass syntax checks, so the flag review above is mandatory.

```python
import json
import re
from pathlib import Path

source = json.loads(Path("demo-ja.json").read_text(encoding="utf-8"))
target = json.loads(Path("demo-zh.json").read_text(encoding="utf-8"))

controls = re.compile(r"\\[A-Za-z]+\[[^\]]+\]|\\n|%d|\{player_name\}|</?b>")
assert source.keys() == target.keys()
assert {k:v for k,v in source.items() if k != "dialogue"} == {
    k:v for k,v in target.items() if k != "dialogue"
}
assert len(source["dialogue"]) == len(target["dialogue"]) == 5
for src, dst in zip(source["dialogue"], target["dialogue"]):
    assert src.keys() == dst.keys()
    assert {k:v for k,v in src.items() if k!="text"} == {
        k:v for k,v in dst.items() if k!="text"
    }
    assert isinstance(dst["text"], str) and dst["text"].strip()
    assert controls.findall(dst["text"]) == controls.findall(src["text"]), src["id"]
print("Five entries: structure and fixture controls preserved.")
```

## 4. Rerun or resume / 重跑与续译

Run the same translation with the same model, settings, glossary and unchanged source, with `overwrite:true` only for the disposable **output** file (never the input). Keep `force_retranslate:false`. Compare `cached_items` and review counts. A completed first run is enough to exercise cache reuse without interrupting a model. Validated entries may be reused; failed or uncompleted entries can be retried. Do not assume repeated lines automatically deduplicate within an in-progress batch.

To exercise actual interruption recovery as a separate test, use an expanded disposable fixture (for example repeat the scene with unique IDs and text), cancel one file call mid-run, and rerun with the identical source, destination, job ID, settings and cache directory. If the destination already exists, explicitly authorize overwrite of the disposable output. Observe `cached_items`; a cancellation before any cache writes may yield zero hits. Inspect every flag and rerun structural checks on the recovered output. Do not terminate unrelated backend processes.

For managed mode, call `translate_server_stop` when finished. External mode leaves your existing backend under your control. Record model/quantization, machine, prompt profile, concurrency and elapsed time if comparing throughput; this example supplies **no measured throughput or translation-quality result**.

完成后结束托管模型；外部模型由其所有者管理。缓存记录原文、译文及任务路径，请避免将实际作品或私人缓存上传。
