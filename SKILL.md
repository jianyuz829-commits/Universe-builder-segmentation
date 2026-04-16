---
name: universe-builder-segmentation
description: Fully automate segmentation model benchmarking across multiple repositories and local datasets. Use when the user provides multiple model source-code URLs, absolute dataset paths, and fixed hyperparameters, and needs to clone each model, generate config files, run training and evaluation for every model-dataset pair, and collect mIoU, parameter count, and FLOPs into unified result files.
---

# Universe Builder Segmentation

## Overview

Enforce a single manifest as the source of truth for cross-repository benchmarking.
Run deterministic loops over model URLs and datasets while preserving fixed hyperparameters.

## Workflow

1. Prepare one manifest file for all inputs.
2. Validate repository URLs, absolute dataset paths, and fixed hyperparameters.
3. Process models sequentially; for each model, finish all datasets before moving to the next model.
4. Clone or reuse the model repository and run `setup_cmd` once.
5. Generate per-dataset configs from model-specific templates.
6. Run train, eval, and stats commands for each model-dataset pair.
7. Parse mIoU, Params, and FLOPs using regex rules from the manifest.
8. Persist logs and aggregate results into CSV and JSON.

### LLM Debug Preference Flow

When LLM auto-debug is involved, do this before running:

1. Ask user to configure LLM debug values (enable/model/base URL/API key env/timeout/max actions).
2. Ask user whether to pin this config as fixed default.
3. If pinned, save and reuse it on future runs.
4. If not pinned, prompt again next run.

Default profile path:

- `~/.universe_builder/llm_debug_profile.json`

## Input Contract

Use `references/manifest.example.json` as the contract.

- Keep all hyperparameters in `global.hyperparams` and treat them as immutable during the full run.
- Provide each dataset with an absolute local path.
- For every model entry, provide:
  - `repo_url` and optional `repo_ref`
  - `setup_cmd` for one-time dependency installation or environment setup
  - config template path and output relative config path
  - `train`, `eval`, and `stats` command templates
  - regex extraction rules for `miou`, `params`, and `flops`

## Config Template Tokens

Use these tokens in model config templates:

- `{{DATASET_PATH}}`
- `{{DATASET_NAME}}`
- `{{MODEL_NAME}}`
- `{{HP_<UPPER_KEY>}}` for each hyperparameter key, for example `{{HP_EPOCHS}}`, `{{HP_BATCH_SIZE}}`, `{{HP_LR}}`

## Run Command

```bash
python scripts/run_universe_builder.py --manifest <ABS_MANIFEST_PATH> --work-root <WORK_ROOT> --results-dir <RESULTS_DIR>
```

Common flags:

- `--fresh-clone`: delete and reclone existing repositories under `work-root/repos`
- `--stop-on-error`: fail fast instead of continuing after a model/dataset failure
- `--timeout-sec N`: set per-command timeout in seconds
- `--clone-retries N`: retry git clone on transient network failures
- `--debug-max-attempts N`: max self-healing retries per failed command
- `--no-auto-debug`: disable built-in self-healing (enabled by default)
- `--llm-auto-debug`: enable real-time LLM reasoning when rule-based fixes cannot resolve failures
- `--no-llm-auto-debug`: disable LLM generic auto-debug for current run
- `--llm-model NAME`: model used for LLM auto-debug (default `gpt-4.1-mini`)
- `--llm-base-url URL`: API base URL (default `https://api.openai.com/v1` or `OPENAI_BASE_URL`)
- `--llm-api-key-env ENV`: API key env var name (default `OPENAI_API_KEY`)
- `--llm-timeout-sec N`: timeout for each LLM request
- `--llm-max-actions N`: max LLM-generated actions applied per failed attempt
- `--llm-config-path PATH`: persistent LLM profile JSON path
- `--llm-reconfigure`: force interactive configuration wizard
- `--llm-no-config-prompt`: disable interactive configuration prompt
- `--debug-pack-on-failure`: export debug bundle on unresolved failure (default on)
- `--no-debug-pack-on-failure`: disable debug bundle export
- `--debug-pack-dir PATH`: where debug bundles are written (default `<results-dir>/debug_packs`)
- `--debug-pack-max-output-lines N`: output-tail line cap stored in debug pack

LLM auto-debug requires an API key in environment (default `OPENAI_API_KEY`).
When running in an interactive terminal, the script asks the user to configure LLM debug first, then asks whether to pin that config as fixed default for future runs. If pinned, later calls automatically reuse it.

When no API key is available, unresolved failures still export a debug pack that can be handed to a Codex session for manual takeover debugging.
You can also run the automated takeover script directly on a debug pack:

```bash
python scripts/repair_from_debug_pack.py --debug-pack <DEBUG_PACK_DIR>
```

## Output Artifacts

- `<results-dir>/summary.csv`
- `<results-dir>/summary.json`
- `<results-dir>/logs/<model>/<dataset>/<step>.log`
- `<results-dir>/by_model/<model>/summary.csv`
- `<results-dir>/by_model/<model>/summary.json`

Each summary row includes status, error message (if any), command return codes, and parsed metrics.
When auto-debug is enabled, summary rows also include debug notes such as `setup_debug`, `train_debug`, `eval_debug`, and `stats_debug`.

## Guardrails

- Keep hyperparameters fixed for the full benchmark unless the user explicitly requests a new run.
- Avoid hidden manual edits between model runs; change only the manifest or templates and rerun.
- Continue to the next model when one run fails unless `--stop-on-error` is set.
- Do not embed credentials or secrets in manifests, templates, or command strings.
- LLM auto-debug applies only bounded safe actions (non-destructive commands and in-repo file edits).

## Resources (optional)

### scripts/
- `run_universe_builder.py`: benchmark orchestrator
- `repair_from_debug_pack.py`: automatically read a debug pack, generate/apply fix actions, and optionally retry failing command

### references/
- `manifest.example.json`: input schema example for model URLs, datasets, commands, and regex metrics
- `config-template.example.tpl`: minimal tokenized config template example
