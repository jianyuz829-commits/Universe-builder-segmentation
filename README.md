<div align="center">

# Universe Builder Segmentation

> *"给我模型 URL、数据集路径和固定超参数，我给你可复现的分割对比结论。"*

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Task](https://img.shields.io/badge/Task-Semantic%20Segmentation-blue)](#)
[![Mode](https://img.shields.io/badge/Mode-Batch%20Fine--tuning-informational)](#)

<br>

**面向语义分割/图像分割模型的批量自动化训练与对比实验工具。**

**固定同一套超参数，遍历多仓库 × 多数据集，统一输出 `mIoU`、`Params`、`FLOPs`。**

[快速开始](#快速开始) · [效果示例](#效果示例) · [工作流](#工作流) · [自动修复](#自动修复) · [输出结果](#输出结果)

</div>

---

## 项目定位

`universe-builder-segmentation` 用于把“手工跑多模型对比实验”的流程标准化、自动化：

- 输入：模型仓库 URL、数据集本地绝对路径、固定超参数
- 过程：自动克隆/复用仓库、渲染配置、执行训练与评估
- 输出：统一格式的对比结果表（CSV/JSON）
- 保障：内置规则化自修复 + 可选 LLM 通用推理修复 + 失败诊断包导出

适合场景：

- 论文复现中的多模型公平对比
- 组内 benchmark 基线建设
- 新数据集迁移时的候选模型筛选

---

## 效果示例

```text
[start] models=3 datasets=2 auto_debug=True
[clone] MFuser <- https://github.com/devinxzhang/MFuser.git
[setup] MFuser
[train] model=MFuser dataset=coco_a
[eval] model=MFuser dataset=coco_a
[stats] mIoU=0.812 params=47.8M flops=221.3G
...
[finish] total_runs=6 status_count={'success': 6}
```

最终会聚合成统一结果（示例字段）：

| model | dataset | mIoU | params | flops | status |
| --- | --- | --- | --- | --- | --- |
| MFuser | coco_a | 0.812 | 47.8M | 221.3G | success |
| MFuser | coco_b | 0.795 | 47.8M | 221.3G | success |

---

## 工作流

```mermaid
flowchart LR
    A["模型仓库 URLs"] --> D["Clone/Reuse Repo"]
    B["数据集绝对路径"] --> E["Render Config"]
    C["固定超参数"] --> E
    D --> F["Setup Environment"]
    E --> G["Train + Eval + Stats"]
    F --> G
    G --> H["Parse mIoU / Params / FLOPs"]
    H --> I["summary.csv + summary.json"]
    G --> J{"失败?"}
    J -- "Yes" --> K["内置 Auto-Debug 重试"]
    K --> G
    J -- "仍失败" --> L["导出 Debug Pack"]
    L --> M["repair_from_debug_pack.py"]
```

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备清单文件（manifest）

以 `references/manifest.example.json` 或 `examples/manifest.example.json` 为模板，填入：

- 模型仓库地址（GitHub URL）
- 本机数据集绝对路径
- 固定超参数（如 `epoch_size`、`batch_size`、`lr` 等）

### 3. 运行主流程

```bash
python scripts/run_universe_builder.py \
  --manifest references/manifest.example.json \
  --work-root .universe_builder \
  --results-dir results
```

---

## 自动修复

### 内置自动修复（默认）

- 对常见依赖、兼容性、训练错误进行规则化修复并重试
- 可通过参数控制最大重试次数

### LLM 通用推理修复（可选）

```bash
python scripts/run_universe_builder.py --manifest <MANIFEST> --llm-auto-debug
```

首次交互运行可写入固定配置；默认配置文件：

```text
~/.universe_builder/llm_debug_profile.json
```

若不希望启用：

```bash
python scripts/run_universe_builder.py --manifest <MANIFEST> --no-llm-auto-debug
```

### 失败诊断包接管修复

即使没有 API Key，最终失败也会导出诊断包（默认在 `debug_packs/`）。

```bash
python scripts/repair_from_debug_pack.py --debug-pack <DEBUG_PACK_DIR>
```

---

## 输出结果

```text
<results-dir>/
├─ summary.csv
├─ summary.json
├─ logs/
├─ by_model/
└─ debug_packs/    # 失败时导出
```

结果可直接用于：

- 模型横向对比
- 复现实验记录归档
- 汇报图表的上游数据源

---

## 仓库结构

```text
.
├─ SKILL.md
├─ agents/
│  └─ openai.yaml
├─ scripts/
│  ├─ run_universe_builder.py
│  └─ repair_from_debug_pack.py
├─ references/
│  ├─ manifest.example.json
│  └─ config-template.example.tpl
├─ examples/
│  ├─ manifest.example.json
│  └─ config-template.example.tpl
├─ requirements.txt
└─ README.md
```

---

## 作为 Codex Skill 使用

将仓库目录放入技能目录后即可调用：

- Windows: `%USERPROFILE%\\.codex\\skills\\universe-builder-segmentation`
- Linux/macOS: `~/.codex/skills/universe-builder-segmentation`

---

## 安全说明

- 不要在仓库中提交任何密钥或凭据。
- 使用环境变量提供 API Key（如 `OPENAI_API_KEY`）。
- 共享 manifest 前，注意移除个人隐私路径信息。

---

## License

MIT License. See [LICENSE](./LICENSE).

---

## English (Short)

`universe-builder-segmentation` automates cross-repository segmentation benchmarking with fixed hyperparameters. It loops over multiple model URLs and local datasets, runs setup/train/eval/stats pipelines, and aggregates `mIoU`, `Params`, and `FLOPs` into unified outputs. The project includes rule-based auto-debug, optional LLM-assisted repair, and debug-pack export for failure takeover.
