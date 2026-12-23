# Translation playbook for Antigravity, Claude Code and Cursor

The director agent owns extraction, project terminology, editorial review and write-back. Send the server only strings that are meant to appear to a player. Use absolute paths for the MCP process. The examples below use relative paths for readability.

## 1. Inspect and stage

Identify the engine, encoding, line endings and import format. Work on a copy. For binary archives or scripted events, use a format-aware extractor and retain an ID-to-location map. Exclude code, switches, asset names, IDs and keys. Record examples of every control code and confirm the selected backend is approved for the material.

## 2. Build a glossary

Read the existing glossary with `translate_glossary_get`. Use `translate_glossary_upsert` for confirmed names, genders, forms of address and voice notes. A repeated `src` replaces that entry, including its metadata.

```json
{"params":{"glossary_path":"work/terms.json","entries":[{"src":"桜","dst":"小樱","aliases":["さくら"],"info":"女性，语气活泼","category":"character"}]}}
```

## 3. Check the backend

Call `translate_list_models` if multiple profiles are configured. Call `translate_health` and then `translate_server_start`, each with `{"params":{}}` for the active model, or specify `{"params":{"model":"sakura"}}` for start if that named profile exists. Check model ID, destination endpoint and prompt profile. Keep the selected model and settings unchanged when resuming. For a concrete example, see [DEMO.md](DEMO.md). Review any busy ports or competing PIDs. Leave unrelated processes running. For external mode, the owner controls startup and shutdown.

## 4. Preview the selection

Call `translate_file` before any full run. It natively supports `.json`, `.yaml`/`.yml`, `.csv`/`.tsv`, `.txt`, `.srt`, `.ass`/`.ssa`, `.vtt`, `.md`/`.markdown`, `.po`, `.ini`, `.properties`, and `.strings`. Compare `total_items`, `total_characters` and `sample_keys` against the extraction map. For CSV/TSV, choose `source_column` and a separate `target_column`. For `.json`/`.yaml`/`.ini`/`.properties`/`.strings`/`.po`, use `json_keys` and `exclude_keys` to skip non-translatable keys or sections. For custom binary/proprietary formats, inspect the extracted batch locally.

```json
{"params":{"input_path":"work/dialogue.json","output_path":"work/dialogue.zh.json","json_keys":["text","speaker"],"exclude_keys":["scripts","id"],"glossary_path":"work/terms.json","dry_run":true}}
```

## 5. Translate a sample, then the project

Use `translate_batch` with stable IDs. Start with independent lines in `parallel` mode. For continuous dialogue, try `packed` and a small context window. Separate unrelated scenes. Include project-specific expressions in `custom_placeholder_patterns`.

```json
{"params":{"items":[{"id":"map7.event4.line1","text":"\\C[1]桜\\C[0]、来て！"},{"id":"map7.event4.line2","text":"はい！"}],"glossary_path":"work/terms.json","mode":"packed","pack_size":4,"auto_context_window":2,"placeholder_profile":"auto"}}
```

Once the sample is acceptable, batch up to 200 extracted records per call or repeat the preview with `dry_run=false` to write a staged file. Save the returned `job_id`. After an interruption repeat the same request to reuse validated cache entries. Give simultaneous jobs distinct IDs and output paths.

## 6. Review every flag

Read batch `flagged_items`. A file summary gives a count and limited preview. Page through `translate_job_status` using `next_offset` until `has_more` is false.

```json
{"params":{"job_id":"replace-with-returned-id","only_flagged":true,"limit":50,"offset":0}}
```

Check `repaired` entries for meaning and control placement. For `needs_review` the file retains the source. Review the candidate, correct terms and retry individual lines with `translate_text`, `context_pairs` and `force_retranslate=true`. Merge approved edits into the staged output. Sample unflagged lines for character voice, wrong speakers and line wrapping.

## 7. Validate and write back

Reparse the output, diff IDs and structure, and compare control codes, newlines, subtitle timing and scene ordering against the originals. Apply only approved strings through the original location map. Keep a backup, run the game's import or build step and inspect representative scenes. Existing destinations require explicit `overwrite=true`.

## 8. Release resources

Always call `translate_server_stop` with `{"params":{}}` when the run ends, including after errors. Report paths, job IDs, counts, unresolved entries and verification results.
