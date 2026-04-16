# Universe Builder Segmentation

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![OS](https://img.shields.io/badge/OS-Windows%20%7C%20Linux%20%7C%20macOS-informational)](#)
[![Benchmark](https://img.shields.io/badge/Task-Segmentation%20Benchmark-blue)](#)

Automate segmentation benchmarking across multiple GitHub repositories and multiple local datasets with one fixed hyperparameter profile.

## Why This Project

If you want to compare many open-source segmentation repos under a unified setting, this toolkit helps you run:

- one manifest in
- many repos auto-cloned
- many datasets auto-looped
- one summary table out (`mIoU`, `Params`, `FLOPs`)

## Feature Highlights

| Feature | Description |
| --- | --- |
| Fixed hyperparameters | Lock a single hyperparameter set (`epoch_size`, `batch_size`, etc.) for fair comparison. |
| Multi-repo pipeline | Iterate model repositories one by one, each against all datasets. |
| Unified metrics | Parse and aggregate `mIoU`, parameter count, and FLOPs into CSV/JSON. |
| Built-in self-heal | Rule-based auto-debug with retry logic for common training failures. |
| LLM debug extension | Optional OpenAI-compatible runtime reasoning for generic repair actions. |
| Debug packs | Export failure bundles for offline/remote takeover repair. |

## End-to-End Workflow

```mermaid
flowchart LR
    A["Model URLs"] --> D["Clone / Reuse Repo"]
    B["Dataset Absolute Paths"] --> E["Render Config Template"]
    C["Fixed Hyperparameters"] --> E
    D --> F["Setup Environment"]
    E --> G["Train + Eval + Stats"]
    F --> G
    G --> H["Parse mIoU / Params / FLOPs"]
    H --> I["summary.csv + summary.json"]
    G --> J{"Failure?"}
    J -- "Yes" --> K["Auto Debug (Rule-based)"]
    K --> G
    J -- "Still failing" --> L["Export Debug Pack"]
    L --> M["repair_from_debug_pack.py (optional)"]
```

## Repository Layout

```text
.
├─ SKILL.md
├─ agents/openai.yaml
├─ scripts/
│  ├─ run_universe_builder.py
│  └─ repair_from_debug_pack.py
├─ references/
│  ├─ manifest.example.json
│  └─ config-template.example.tpl
└─ examples/
   ├─ manifest.example.json
   └─ config-template.example.tpl
```

## Quick Start

### 1) Install

```bash
pip install -r requirements.txt
```

### 2) Prepare manifest

Use `references/manifest.example.json` (or `examples/manifest.example.json`) as template and fill:

- model repository URLs
- local dataset absolute paths
- fixed hyperparameters

### 3) Run benchmark

```bash
python scripts/run_universe_builder.py \
  --manifest references/manifest.example.json \
  --work-root .universe_builder \
  --results-dir results
```

## Optional: LLM Auto-Debug

First interactive run can ask and pin settings as a fixed profile:

- default profile path: `~/.universe_builder/llm_debug_profile.json`

```bash
export OPENAI_API_KEY=YOUR_KEY
python scripts/run_universe_builder.py --manifest <MANIFEST> --llm-auto-debug
```

## No-Key Fallback and Takeover Repair

Even without API key, unresolved failures still export debug packs:

- default: `<results-dir>/debug_packs/`

Run takeover repair later:

```bash
python scripts/repair_from_debug_pack.py --debug-pack <DEBUG_PACK_DIR>
```

## Outputs

```text
<results-dir>/
├─ summary.csv
├─ summary.json
├─ logs/
├─ by_model/
└─ debug_packs/   # generated on unresolved failures
```

## Use As a Codex Skill

Put this project folder into your skills directory:

- Windows: `%USERPROFILE%\\.codex\\skills\\universe-builder-segmentation`
- Linux/macOS: `~/.codex/skills/universe-builder-segmentation`

Then reference it by skill name in your Codex workflow.

## Security

- Do not commit secrets or API keys.
- Use environment variables (for example `OPENAI_API_KEY`).
- Avoid putting private local paths into shared manifests.

## License

MIT. See [LICENSE](./LICENSE).
