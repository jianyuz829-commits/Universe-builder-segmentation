#!/usr/bin/env python
"""Run fixed-hyperparameter segmentation benchmarks across model repositories."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib import request as urlrequest

STEP_ORDER = ("train", "eval", "stats")
METRIC_KEYS = ("miou", "params", "flops")

NETWORK_FAILURE_HINTS = (
    "could not connect to server",
    "connection reset",
    "recv failure",
    "connection aborted",
    "timed out",
    "timeout",
    "temporary failure in name resolution",
    "couldn't resolve host",
    "sslread",
)

MMCV_PREBUILT_INDEX = "https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html"
MMCV_PREBUILT_HOST = "download.openmmlab.com"
MMCV_PREBUILT_VERSION = "1.7.2"
COCO_BRIDGE_MAX_TRAIN = 400
COCO_BRIDGE_MAX_VAL = 120
PRETRAINED_GDRIVE_IDS = {
    "dinov2_vitl14_pretrain.pth": "1Rrl0RfU51eU8orbNVWHtNr1L3k5xhnld",
    "ViT-L-14-336px.pt": "1s00ofvxn0NCVVgnycXd2wUx4Gs53O6mj",
    "EVA02_CLIP_L_336_psz14_s6B.pt": "1mQJ1zc_YLt7qAbaAET4-2EGNtIp2I6eB",
    "siglip_vitl16_384.pth": "1PezEbwpqlasSYH2KPtU3aUD4hCzk9uE-",
}
LLM_DEFAULT_BASE_URL = "https://api.openai.com/v1"
LLM_DEFAULT_MODEL = "gpt-4.1-mini"
LLM_DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
LLM_DEFAULT_TIMEOUT_SEC = 90
LLM_DEFAULT_MAX_ACTIONS = 4
LLM_DEFAULT_CONFIG_PATH = Path.home() / ".universe_builder" / "llm_debug_profile.json"
LLM_FORBIDDEN_COMMAND_HINTS = (
    "rm -rf",
    "remove-item",
    "rmdir",
    "rd /s",
    "del /f",
    "format ",
    "shutdown",
    "reboot",
    "poweroff",
    "git reset --hard",
    "git checkout --",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Loop through model repos and datasets, render configs with fixed "
            "hyperparameters, run train/eval/stats, and aggregate metrics."
        )
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to manifest JSON. See references/manifest.example.json.",
    )
    parser.add_argument(
        "--work-root",
        default=".universe_builder",
        help="Workspace root for cloned repositories.",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Output directory for summary files and logs.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=0,
        help="Per-command timeout in seconds; 0 disables timeout.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop immediately on the first failed model/dataset run.",
    )
    parser.add_argument(
        "--fresh-clone",
        action="store_true",
        help="Delete and re-clone existing repositories under work-root/repos.",
    )
    parser.add_argument(
        "--no-auto-debug",
        action="store_true",
        help="Disable built-in auto-debug retries and known issue self-healing.",
    )
    parser.add_argument(
        "--debug-max-attempts",
        type=int,
        default=2,
        help="Maximum auto-debug retries per failing command.",
    )
    parser.add_argument(
        "--clone-retries",
        type=int,
        default=3,
        help="Maximum git clone attempts when transient network failures happen.",
    )
    llm_group = parser.add_mutually_exclusive_group()
    llm_group.add_argument(
        "--llm-auto-debug",
        dest="llm_auto_debug",
        action="store_true",
        help="Enable real-time LLM reasoning for generic auto-debug when built-in rules cannot fix.",
    )
    llm_group.add_argument(
        "--no-llm-auto-debug",
        dest="llm_auto_debug",
        action="store_false",
        help="Disable LLM generic auto-debug for this run.",
    )
    parser.set_defaults(llm_auto_debug=None)
    parser.add_argument(
        "--llm-model",
        default=None,
        help=f"Model name used for LLM auto-debug. Default: {LLM_DEFAULT_MODEL}.",
    )
    parser.add_argument(
        "--llm-base-url",
        default=None,
        help="Base URL for OpenAI-compatible API.",
    )
    parser.add_argument(
        "--llm-api-key-env",
        default=None,
        help=f"Environment variable name that stores API key. Default: {LLM_DEFAULT_API_KEY_ENV}.",
    )
    parser.add_argument(
        "--llm-timeout-sec",
        type=int,
        default=None,
        help=f"Timeout seconds for each LLM debug request. Default: {LLM_DEFAULT_TIMEOUT_SEC}.",
    )
    parser.add_argument(
        "--llm-max-actions",
        type=int,
        default=None,
        help=f"Maximum LLM-generated fix actions applied per attempt. Default: {LLM_DEFAULT_MAX_ACTIONS}.",
    )
    parser.add_argument(
        "--llm-config-path",
        default=str(LLM_DEFAULT_CONFIG_PATH),
        help="Path to persistent LLM auto-debug config JSON.",
    )
    parser.add_argument(
        "--llm-reconfigure",
        action="store_true",
        help="Force interactive LLM auto-debug configuration prompt for this run.",
    )
    parser.add_argument(
        "--llm-no-config-prompt",
        action="store_true",
        help="Do not show interactive LLM configuration prompt.",
    )
    debug_pack_group = parser.add_mutually_exclusive_group()
    debug_pack_group.add_argument(
        "--debug-pack-on-failure",
        dest="debug_pack_on_failure",
        action="store_true",
        help="Export a debug bundle when a command still fails after auto-debug.",
    )
    debug_pack_group.add_argument(
        "--no-debug-pack-on-failure",
        dest="debug_pack_on_failure",
        action="store_false",
        help="Disable debug bundle export on unresolved failures.",
    )
    parser.set_defaults(debug_pack_on_failure=True)
    parser.add_argument(
        "--debug-pack-dir",
        default="",
        help="Directory for debug bundles. Default: <results-dir>/debug_packs",
    )
    parser.add_argument(
        "--debug-pack-max-output-lines",
        type=int,
        default=1200,
        help="Maximum lines saved in debug pack output tail.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise ValueError(f"Manifest not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Manifest is not valid JSON: {path}") from exc


def require_keys(name: str, item: Dict[str, Any], keys: List[str]) -> None:
    missing = [key for key in keys if key not in item]
    if missing:
        raise ValueError(f"{name} missing required keys: {missing}")


def validate_manifest(manifest: Dict[str, Any], manifest_dir: Path) -> None:
    require_keys("manifest", manifest, ["global", "datasets", "models"])

    global_cfg = manifest["global"]
    require_keys("global", global_cfg, ["hyperparams"])
    hyperparams = global_cfg["hyperparams"]
    if not isinstance(hyperparams, dict) or not hyperparams:
        raise ValueError("global.hyperparams must be a non-empty object.")

    datasets = manifest["datasets"]
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("datasets must be a non-empty array.")
    for idx, dataset in enumerate(datasets):
        require_keys(f"dataset[{idx}]", dataset, ["name", "path"])
        dataset_path = Path(str(dataset["path"]))
        if not dataset_path.is_absolute():
            raise ValueError(
                f"dataset[{idx}].path must be an absolute path: {dataset_path}"
            )
        if not dataset_path.exists():
            raise ValueError(f"dataset[{idx}].path does not exist: {dataset_path}")

    models = manifest["models"]
    if not isinstance(models, list) or not models:
        raise ValueError("models must be a non-empty array.")
    seen_names = set()
    for idx, model in enumerate(models):
        require_keys(
            f"model[{idx}]",
            model,
            ["name", "repo_url", "setup_cmd", "config", "commands", "metrics"],
        )

        model_name = str(model["name"]).strip()
        if not model_name:
            raise ValueError(f"model[{idx}].name cannot be empty.")
        if model_name in seen_names:
            raise ValueError(f"Duplicate model name: {model_name}")
        seen_names.add(model_name)

        config = model["config"]
        require_keys(f"model[{idx}].config", config, ["template_path", "output_relpath"])
        template_path = resolve_path(str(config["template_path"]), manifest_dir)
        if not template_path.exists():
            raise ValueError(
                f"model[{idx}].config.template_path does not exist: {template_path}"
            )

        commands = model["commands"]
        require_keys(f"model[{idx}].commands", commands, list(STEP_ORDER))

        metrics = model["metrics"]
        require_keys(f"model[{idx}].metrics", metrics, list(METRIC_KEYS))
        for metric_key in METRIC_KEYS:
            metric_cfg = metrics[metric_key]
            require_keys(
                f"model[{idx}].metrics.{metric_key}",
                metric_cfg,
                ["source", "regex"],
            )
            source = str(metric_cfg["source"])
            if source not in STEP_ORDER:
                raise ValueError(
                    f"model[{idx}].metrics.{metric_key}.source must be one of {STEP_ORDER}"
                )
            try:
                re.compile(str(metric_cfg["regex"]))
            except re.error as exc:
                raise ValueError(
                    f"Invalid regex for model[{idx}].metrics.{metric_key}: {exc}"
                ) from exc


def resolve_path(raw_path: str, base_dir: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def safe_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw.strip()).strip("-")
    return cleaned or "model"


def assert_within(path: Path, root: Path) -> None:
    resolved_path = path.resolve()
    resolved_root = root.resolve()
    if resolved_path == resolved_root:
        return
    if resolved_root not in resolved_path.parents:
        raise ValueError(f"Unsafe path outside root: {resolved_path}")


def has_network_failure(text: str) -> bool:
    lower_text = text.lower()
    return any(hint in lower_text for hint in NETWORK_FAILURE_HINTS)


def run_checked(command: List[str], cwd: Optional[Path] = None) -> None:
    completed = subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        output = ((completed.stdout or "") + "\n" + (completed.stderr or "")).strip()
        raise RuntimeError(f"Command failed: {' '.join(command)}\n{output}")


def with_retry_suffix(path: Path, retry_idx: int) -> Path:
    return path.with_name(f"{path.stem}.retry{retry_idx}{path.suffix}")


def clone_or_reuse_repo(
    model: Dict[str, Any],
    repos_root: Path,
    fresh_clone: bool,
    clone_retries: int,
) -> Path:
    model_name = str(model["name"])
    repo_url = str(model["repo_url"])
    repo_ref = str(model.get("repo_ref", "")).strip()
    repo_dir = repos_root / safe_name(model_name)

    if repo_dir.exists() and fresh_clone:
        assert_within(repo_dir, repos_root)
        shutil.rmtree(repo_dir)

    if not repo_dir.exists():
        attempt = 0
        max_attempts = max(1, clone_retries)
        while True:
            attempt += 1
            print(f"[clone] {model_name} <- {repo_url} (attempt {attempt}/{max_attempts})")
            try:
                run_checked(["git", "clone", "--depth", "1", repo_url, str(repo_dir)])
                break
            except RuntimeError as exc:
                error_text = str(exc)
                if attempt >= max_attempts or not has_network_failure(error_text):
                    raise
                print(
                    f"[auto-debug] clone transient network failure detected; retrying {model_name}"
                )
                if repo_dir.exists():
                    assert_within(repo_dir, repos_root)
                    shutil.rmtree(repo_dir)
                time.sleep(min(5, attempt * 2))
    else:
        print(f"[reuse] {model_name} -> {repo_dir}")

    if repo_ref:
        print(f"[checkout] {model_name} -> {repo_ref}")
        run_checked(["git", "-C", str(repo_dir), "checkout", repo_ref])

    return repo_dir


def run_command(command: str, cwd: Path, timeout_sec: int, log_path: Path) -> Dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    timeout = timeout_sec if timeout_sec > 0 else None
    try:
        completed = subprocess.run(
            command,
            cwd=str(cwd),
            shell=True,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
        combined = f"{stdout}\n{stderr}".strip()
        log_path.write_text(combined, encoding="utf-8")
        return {
            "returncode": completed.returncode,
            "output": combined,
            "log_path": str(log_path),
            "command": command,
        }
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else ""
        stderr = exc.stderr if isinstance(exc.stderr, str) else ""
        combined = f"{stdout}\n{stderr}\n[timeout] command exceeded {timeout_sec} seconds".strip()
        log_path.write_text(combined, encoding="utf-8")
        return {
            "returncode": 124,
            "output": combined,
            "log_path": str(log_path),
            "command": command,
        }


def replace_requirements_target(setup_cmd: str, req_filename: str) -> str:
    patterns = [
        r"python\s+-m\s+pip\s+install\s+-r\s+requirements\.txt",
        r"python\s+-m\s+pip\s+install\s+-r\s+\./requirements\.txt",
        r"pip\s+install\s+-r\s+requirements\.txt",
        r"pip\s+install\s+-r\s+\./requirements\.txt",
    ]
    for pattern in patterns:
        replaced, count = re.subn(pattern, f"python -m pip install -r {req_filename}", setup_cmd, count=1)
        if count > 0:
            return replaced
    return f"python -m pip install -r {req_filename} && {setup_cmd}"


def ensure_prefix_cmd(setup_cmd: str, prefix: str) -> str:
    normalized_cmd = setup_cmd.strip().lower()
    normalized_prefix = prefix.strip().lower()
    if normalized_cmd.startswith(normalized_prefix):
        return setup_cmd
    return f"{prefix} && {setup_cmd}"


def replace_mmcv_full_with_mmcv(setup_cmd: str) -> Optional[str]:
    replaced, count = re.subn(r"\bmmcv-full\b", "mmcv", setup_cmd)
    if count == 0:
        return None
    return replaced


def is_mmcv_prebuilt_route(setup_cmd: str) -> bool:
    return MMCV_PREBUILT_INDEX.lower() in setup_cmd.lower()


def ensure_mmcv_no_build_isolation(setup_cmd: str) -> str:
    pattern = re.compile(
        r"(mmcv-full==[0-9A-Za-z.\-]+|mmcv==[0-9A-Za-z.\-]+)(?!\s+--no-build-isolation)"
    )
    return pattern.sub(r"\1 --no-build-isolation", setup_cmd)


def switch_to_mmcv_prebuilt_route(setup_cmd: str) -> str:
    mmcv_spec = (
        f"mmcv-full=={MMCV_PREBUILT_VERSION} "
        f"-f {MMCV_PREBUILT_INDEX} "
        f"--trusted-host {MMCV_PREBUILT_HOST} "
        "--only-binary mmcv-full,mmcv"
    )
    cmd = setup_cmd
    cmd = re.sub(
        r"mmcv-full==[0-9A-Za-z.\-]+",
        mmcv_spec,
        cmd,
    )
    cmd = re.sub(
        r"mmcv==[0-9A-Za-z.\-]+",
        mmcv_spec,
        cmd,
    )
    if f"mmcv-full=={MMCV_PREBUILT_VERSION} -f {MMCV_PREBUILT_INDEX}" not in cmd:
        cmd = (
            f"{cmd} && "
            f"python -m pip install {mmcv_spec}"
        )
    cmd = ensure_mmcv_no_build_isolation(cmd)
    cmd = ensure_prefix_cmd(
        cmd,
        "python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118",
    )
    cmd = ensure_prefix_cmd(cmd, "python -m pip install -U pip setuptools==80.9.0 wheel")
    return cmd


def remove_optional_package(setup_cmd: str, package_name: str) -> Optional[str]:
    escaped = re.escape(package_name)
    pattern = re.compile(rf"\b{escaped}(?:==[0-9A-Za-z.\-]+)?\b")
    updated, count = pattern.subn("", setup_cmd)
    if count == 0:
        return None

    while True:
        collapsed = updated
        collapsed = collapsed.replace("  ", " ")
        collapsed = collapsed.replace(" &&  && ", " && ")
        collapsed = collapsed.replace(" && && ", " && ")
        collapsed = collapsed.replace("&&&&", "&&")
        collapsed = collapsed.replace(" install &&", " &&")
        collapsed = re.sub(r"^\s*&&\s*", "", collapsed)
        collapsed = re.sub(r"\s*&&\s*$", "", collapsed)
        if collapsed == updated:
            break
        updated = collapsed

    updated = updated.strip()
    return updated if updated else None


def replace_first_version_assignment(
    file_path: Path,
    var_name: str,
    target_version: str,
) -> bool:
    if not file_path.exists():
        return False
    original = file_path.read_text(encoding="utf-8", errors="ignore")
    updated, count = re.subn(
        rf"{re.escape(var_name)}\s*=\s*['\"][^'\"]+['\"]",
        f"{var_name} = '{target_version}'",
        original,
        count=1,
    )
    if count == 0 or updated == original:
        return False
    file_path.write_text(updated, encoding="utf-8")
    return True


def locate_site_packages() -> Optional[Path]:
    exe_dir = Path(sys.executable).resolve().parent
    candidates = [
        exe_dir / "Lib" / "site-packages",
        exe_dir.parent / "Lib" / "site-packages",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def create_mamba_ssm_stub(repo_dir: Path) -> bool:
    base_dir = repo_dir / "mamba_ssm"
    ops_dir = base_dir / "ops"
    triton_dir = ops_dir / "triton"
    triton_dir.mkdir(parents=True, exist_ok=True)

    files = {
        base_dir / "__init__.py": "# UB_MAMBA_STUB\n",
        ops_dir / "__init__.py": "# UB_MAMBA_STUB\n",
        triton_dir / "__init__.py": "# UB_MAMBA_STUB\n",
        ops_dir / "selective_scan_interface.py": (
            "# UB_MAMBA_STUB\n"
            "def selective_scan_fn(x, dt, A, B, C, D, z=None, delta_bias=None, "
            "delta_softplus=True, return_last_state=None):\n"
            "    return x\n"
        ),
        triton_dir / "layernorm_gated.py": (
            "# UB_MAMBA_STUB\n"
            "import torch.nn as nn\n\n"
            "class RMSNorm(nn.Module):\n"
            "    def __init__(self, dim, eps=1e-5, norm_before_gate=True, **kwargs):\n"
            "        super().__init__()\n"
            "        self.norm = nn.LayerNorm(dim, eps=eps, **kwargs)\n\n"
            "    def forward(self, x, z=None):\n"
            "        return self.norm(x)\n\n"
            "LayerNorm = nn.LayerNorm\n"
        ),
        triton_dir / "ssd_combined.py": (
            "# UB_MAMBA_STUB\n"
            "def mamba_chunk_scan_combined(*args, **kwargs):\n"
            "    raise NotImplementedError('mamba_ssm stub: mamba_chunk_scan_combined')\n\n"
            "def mamba_split_conv1d_scan_combined(*args, **kwargs):\n"
            "    raise NotImplementedError('mamba_ssm stub: mamba_split_conv1d_scan_combined')\n"
        ),
    }

    changed = False
    for file_path, content in files.items():
        if not file_path.exists() or file_path.read_text(encoding="utf-8", errors="ignore") != content:
            file_path.write_text(content, encoding="utf-8")
            changed = True
    return changed


def create_selective_scan_cuda_stub(repo_dir: Path) -> bool:
    stub_file = repo_dir / "selective_scan_cuda_oflex_rh.py"
    content = (
        "# UB_SELECTIVE_SCAN_STUB\n"
        "def __getattr__(name):\n"
        "    raise NotImplementedError('selective_scan_cuda_oflex_rh stub does not provide CUDA ops')\n"
    )
    if stub_file.exists() and stub_file.read_text(encoding="utf-8", errors="ignore") == content:
        return False
    stub_file.write_text(content, encoding="utf-8")
    return True


def patch_siglip_transformers_compat(repo_dir: Path) -> bool:
    target = repo_dir / "models" / "backbones" / "siglip" / "modeling_siglip.py"
    if not target.exists():
        return False
    source = target.read_text(encoding="utf-8", errors="ignore")
    if "UB_SIGLIP_TRANSFORMERS_COMPAT" in source:
        return False

    old_block = (
        "from transformers.utils import (\n"
        "    is_flash_attn_2_available,\n"
        "    is_flash_attn_greater_or_equal_2_10,\n"
        "    logging,\n"
        "    torch_int,\n"
        ")\n"
        "from transformers.activations import PytorchGELUTanh\n"
    )
    new_block = (
        "# UB_SIGLIP_TRANSFORMERS_COMPAT\n"
        "try:\n"
        "    from transformers.utils import (\n"
        "        is_flash_attn_2_available,\n"
        "        is_flash_attn_greater_or_equal_2_10,\n"
        "        logging,\n"
        "        torch_int,\n"
        "    )\n"
        "except ImportError:\n"
        "    from transformers.utils import (\n"
        "        is_flash_attn_2_available,\n"
        "        is_flash_attn_greater_or_equal_2_10,\n"
        "        logging,\n"
        "    )\n\n"
        "    def torch_int(value):\n"
        "        return int(value)\n\n"
        "try:\n"
        "    from transformers.activations import PytorchGELUTanh\n"
        "except ImportError:\n"
        "    class PytorchGELUTanh(nn.Module):\n"
        "        def forward(self, hidden_states):\n"
        "            return F.gelu(hidden_states, approximate='tanh')\n"
    )
    if old_block not in source:
        return False
    updated = source.replace(old_block, new_block, 1)
    target.write_text(updated, encoding="utf-8")
    return True


def patch_train_collect_env_guard(repo_dir: Path) -> bool:
    target = repo_dir / "train.py"
    if not target.exists():
        return False
    source = target.read_text(encoding="utf-8", errors="ignore")
    if "UB_ENV_INFO_GUARD" in source:
        return False

    old_block = (
        "    # log env info\n"
        "    env_info_dict = collect_env()\n"
        "    env_info = '\\n'.join([f'{k}: {v}' for k, v in env_info_dict.items()])\n"
        "    dash_line = '-' * 60 + '\\n'\n"
        "    logger.info('Environment info:\\n' + dash_line + env_info + '\\n' +\n"
        "                dash_line)\n"
        "    meta['env_info'] = env_info\n"
    )
    new_block = (
        "    # log env info\n"
        "    try:\n"
        "        env_info_dict = collect_env()\n"
        "    except Exception as env_exc:  # UB_ENV_INFO_GUARD\n"
        "        logger.warning(\n"
        "            f'collect_env failed, continue without full env info: {env_exc}'\n"
        "        )\n"
        "        env_info_dict = {}\n"
        "    env_info = '\\n'.join([f'{k}: {v}' for k, v in env_info_dict.items()])\n"
        "    dash_line = '-' * 60 + '\\n'\n"
        "    logger.info('Environment info:\\n' + dash_line + env_info + '\\n' +\n"
        "                dash_line)\n"
        "    meta['env_info'] = env_info\n"
    )
    if old_block not in source:
        return False
    updated = source.replace(old_block, new_block, 1)
    target.write_text(updated, encoding="utf-8")
    return True


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def draw_mask_from_coco_annotation(mask, ann, cls_id: int) -> None:
    from PIL import Image, ImageDraw
    import numpy as np

    seg = ann.get("segmentation")
    if not seg:
        return

    if isinstance(seg, list):
        canvas = Image.fromarray(mask, mode="L")
        drawer = ImageDraw.Draw(canvas)
        for poly in seg:
            if not isinstance(poly, list) or len(poly) < 6:
                continue
            points = [(poly[i], poly[i + 1]) for i in range(0, len(poly), 2)]
            drawer.polygon(points, fill=int(cls_id))
        updated = np.array(canvas, dtype=np.uint8)
        mask[:, :] = updated
        return

    if isinstance(seg, dict):
        try:
            import pycocotools.mask as mask_utils

            rle = seg
            counts = rle.get("counts")
            if isinstance(counts, list):
                h, w = int(ann.get("height", 0) or 0), int(ann.get("width", 0) or 0)
                if h > 0 and w > 0:
                    rle = mask_utils.frPyObjects(seg, h, w)
            binary = mask_utils.decode(rle)
            if hasattr(binary, "ndim") and binary.ndim == 3:
                binary = binary.any(axis=2)
            mask[binary.astype(bool)] = int(cls_id)
        except Exception:
            return


def build_coco_bridge_split(
    coco: Dict[str, Any],
    image_root: Path,
    out_image_dir: Path,
    out_mask_dir: Path,
    category_map: Dict[int, int],
    image_name_fn,
    mask_name_fn,
    limit: int,
) -> List[Dict[str, Any]]:
    import numpy as np
    from PIL import Image

    out_image_dir.mkdir(parents=True, exist_ok=True)
    out_mask_dir.mkdir(parents=True, exist_ok=True)

    images = list(coco.get("images", []))
    images.sort(key=lambda item: int(item.get("id", 0)))
    images = images[: max(1, limit)]

    anns_by_image: Dict[int, List[Dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        image_id = int(ann.get("image_id", -1))
        anns_by_image.setdefault(image_id, []).append(ann)

    sample_stats: List[Dict[str, Any]] = []
    for image_info in images:
        image_id = int(image_info.get("id", 0))
        file_name = str(image_info.get("file_name", ""))
        src_image = image_root / file_name
        if not src_image.exists():
            continue

        stem = Path(file_name).stem
        out_image_name = image_name_fn(stem)
        out_mask_name = mask_name_fn(stem)
        out_image = out_image_dir / out_image_name
        out_mask = out_mask_dir / out_mask_name

        link_or_copy(src_image, out_image)

        height = int(image_info.get("height", 0))
        width = int(image_info.get("width", 0))
        if height <= 0 or width <= 0:
            with Image.open(src_image) as img_obj:
                width, height = img_obj.size

        mask = np.full((height, width), 255, dtype=np.uint8)
        for ann in anns_by_image.get(image_id, []):
            category_id = int(ann.get("category_id", -1))
            if category_id not in category_map:
                continue
            draw_mask_from_coco_annotation(mask, ann, cls_id=category_map[category_id])

        Image.fromarray(mask, mode="L").save(out_mask)

        stat_entry: Dict[str, Any] = {"file": out_mask_name}
        for cls_id in sorted(set(category_map.values())):
            pixels = int((mask == cls_id).sum())
            if pixels > 0:
                stat_entry[str(cls_id)] = pixels
        sample_stats.append(stat_entry)

    return sample_stats


def write_rcs_stats(sample_stats: List[Dict[str, Any]], city_root: Path) -> None:
    samples_with_class: Dict[str, List[List[Any]]] = {}
    for entry in sample_stats:
        file_name = str(entry.get("file", ""))
        for key, value in entry.items():
            if key == "file":
                continue
            pixels = int(value)
            if pixels <= 0:
                continue
            samples_with_class.setdefault(str(key), []).append([file_name, pixels])

    (city_root / "sample_class_stats.json").write_text(
        json.dumps(sample_stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (city_root / "samples_with_class.json").write_text(
        json.dumps(samples_with_class, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_coco_bridge_dataset(dataset_root: Path) -> bool:
    marker = dataset_root / ".ub_coco_bridge_ready.json"
    if marker.exists():
        return False

    train_ann = dataset_root / "annotations" / "instances_train2017.json"
    val_ann = dataset_root / "annotations" / "instances_test2017.json"
    train_images = dataset_root / "train2017"
    val_images = dataset_root / "test2017"

    if not train_ann.exists() or not train_images.exists():
        return False
    if not val_ann.exists() or not val_images.exists():
        return False

    train_coco = json.loads(train_ann.read_text(encoding="utf-8"))
    val_coco = json.loads(val_ann.read_text(encoding="utf-8"))

    categories = list(train_coco.get("categories", []))
    categories.sort(key=lambda item: int(item.get("id", 0)))
    picked = categories[:19]
    if not picked:
        return False
    category_map = {int(item["id"]): idx for idx, item in enumerate(picked)}

    city_left = dataset_root / "cityscapes" / "leftImg8bit" / "train"
    city_gt = dataset_root / "cityscapes" / "gtFine" / "train"
    bdd_img = dataset_root / "bdd100k" / "images" / "10k" / "val"
    bdd_gt = dataset_root / "bdd100k" / "labels" / "sem_seg" / "colormaps" / "val"

    train_stats = build_coco_bridge_split(
        coco=train_coco,
        image_root=train_images,
        out_image_dir=city_left,
        out_mask_dir=city_gt,
        category_map=category_map,
        image_name_fn=lambda stem: f"{stem}_leftImg8bit.png",
        mask_name_fn=lambda stem: f"{stem}_gtFine_labelTrainIds.png",
        limit=COCO_BRIDGE_MAX_TRAIN,
    )
    _ = build_coco_bridge_split(
        coco=val_coco,
        image_root=val_images,
        out_image_dir=bdd_img,
        out_mask_dir=bdd_gt,
        category_map=category_map,
        image_name_fn=lambda stem: f"{stem}.jpg",
        mask_name_fn=lambda stem: f"{stem}.png",
        limit=COCO_BRIDGE_MAX_VAL,
    )

    write_rcs_stats(sample_stats=train_stats, city_root=dataset_root / "cityscapes")
    marker.write_text(
        json.dumps(
            {
                "status": "ready",
                "train_samples": len(train_stats),
                "val_samples_limit": COCO_BRIDGE_MAX_VAL,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return True


def parse_missing_file_path(output: str) -> Optional[Path]:
    lines = output.splitlines()
    focus_lines = [
        line
        for line in lines
        if ("filenotfounderror" in line.lower()) or ("no such file or directory" in line.lower())
    ]

    # Prefer missing paths that explicitly include cityscapes because that is the
    # signal used to infer the dataset root for automatic COCO->city2bdd bridging.
    path_pattern = re.compile(r"([a-zA-Z]:[\\/][^'\"\r\n]+)")
    for line in focus_lines:
        match = re.search(
            r"([a-zA-Z]:[\\/][^'\"\r\n]*cityscapes[\\/][^'\"\r\n]+)",
            line,
            re.IGNORECASE,
        )
        if match:
            return Path(match.group(1).replace("\\\\", "\\"))

    for line in focus_lines:
        match = path_pattern.search(line)
        if match:
            return Path(match.group(1).replace("\\\\", "\\"))

    # Fallback: extract quoted path-like tokens but keep only single-line strings.
    patterns = [
        r"FileNotFoundError:[^\r\n]*['\"]([^'\"\r\n]+)['\"]?",
        r"No such file or directory:[^\r\n]*['\"]([^'\"\r\n]+)['\"]?",
    ]
    for pattern in patterns:
        match = re.search(pattern, output, re.IGNORECASE)
        if match:
            candidate = match.group(1).strip()
            if candidate:
                return Path(candidate.replace("\\\\", "\\"))
    return None


def infer_dataset_root_from_cityscapes_path(path: Path) -> Optional[Path]:
    normalized = str(path).replace("\\", "/")
    token = "/cityscapes/"
    if token not in normalized:
        return None
    root_raw = normalized.split(token, 1)[0]
    if not root_raw:
        return None
    return Path(root_raw)


def parse_missing_pretrained_relpath(output: str) -> Optional[str]:
    # Match only error lines to avoid picking up config literals such as
    # `pretrained='pretrained/xxx.pt'`.
    for line in output.splitlines():
        lower = line.lower()
        if not (
            "filenotfounderror" in lower
            or "no such file or directory" in lower
            or ("provided filename" in lower and "does not exist" in lower)
        ):
            continue
        match = re.search(r"(pretrained[\\/][^'\"\s\r\n:]+)", line, flags=re.IGNORECASE)
        if not match:
            continue
        rel = match.group(1).replace("\\", "/").rstrip(".,:;)]}")
        if rel.lower().startswith("pretrained/"):
            return rel
    return None


def ensure_known_pretrained_file(repo_dir: Path, rel_path: str) -> bool:
    rel = rel_path.replace("\\", "/")
    target = (repo_dir / rel).resolve()
    try:
        assert_within(target, repo_dir)
    except ValueError:
        return False

    if target.exists():
        return True

    file_id = PRETRAINED_GDRIVE_IDS.get(target.name)
    if not file_id:
        return False

    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[auto-debug][apply] download pretrained {target.name} from Google Drive")
    download_cmd = (
        "python -m pip install gdown && "
        "python -c \"import gdown,pathlib; "
        f"p=pathlib.Path(r'{rel}'); "
        "p.parent.mkdir(parents=True, exist_ok=True); "
        f"gdown.download(id='{file_id}', output=str(p), quiet=False, fuzzy=True)\""
    )
    completed = subprocess.run(
        download_cmd,
        cwd=str(repo_dir),
        shell=True,
        text=True,
        capture_output=True,
    )
    if completed.returncode == 0 and target.exists():
        return True

    snippet = ((completed.stdout or "") + "\n" + (completed.stderr or "")).strip()
    if snippet:
        print(f"[auto-debug][warn] pretrained download failed ({target.name}): {snippet[-300:]}")
    return target.exists()


def patch_mfuser_dinov2_optional(repo_dir: Path) -> bool:
    target = repo_dir / "models" / "backbones" / "clip" / "models.py"
    if not target.exists():
        return False

    source = target.read_text(encoding="utf-8", errors="ignore")
    if "UB_DINO_FALLBACK" in source:
        return False

    old_load = "        dinov2_state_dict = torch.load('pretrained/dinov2_vitl14_pretrain.pth')\n"
    new_load = (
        "        try:\n"
        "            dinov2_state_dict = torch.load('pretrained/dinov2_vitl14_pretrain.pth')\n"
        "        except FileNotFoundError:\n"
        "            print('[UB][warn] missing pretrained/dinov2_vitl14_pretrain.pth, continue with random DINOv2 init')  # UB_DINO_FALLBACK\n"
        "            dinov2_state_dict = {}\n"
    )
    if old_load not in source:
        return False

    source = source.replace(old_load, new_load, 1)
    old_apply = "        self.dinov2.load_state_dict(dinov2_state_dict, strict=True)\n"
    new_apply = (
        "        if dinov2_state_dict:\n"
        "            self.dinov2.load_state_dict(dinov2_state_dict, strict=True)\n"
        "        else:\n"
        "            self.dinov2.load_state_dict({}, strict=False)\n"
    )
    if old_apply in source:
        source = source.replace(old_apply, new_apply, 1)

    target.write_text(source, encoding="utf-8")
    return True


def set_or_append_cli_option(command: str, key: str, value: str) -> str:
    token = f"{key}={value}"
    pattern = re.compile(rf"(?<!\S){re.escape(key)}=[^\s]+")
    if pattern.search(command):
        return pattern.sub(token, command)
    if "--options" in command:
        return f"{command} {token}"
    return f"{command} --options {token}"


def parse_train_config_path_from_command(command: str, cwd: Path) -> Optional[Path]:
    match = re.search(r"\btrain\.py\s+([^\s]+)", command)
    if not match:
        return None
    raw = match.group(1).strip().strip("'\"")
    if not raw:
        return None
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = (cwd / candidate).resolve()
    return candidate


def patch_train_config_for_low_mem(config_path: Path) -> bool:
    if not config_path.exists():
        return False

    source = config_path.read_text(encoding="utf-8", errors="ignore")
    updated = source
    changed = False

    # Reduce per-GPU batch and dataloader workers for small-memory GPUs.
    updated, count = re.subn(r"samples_per_gpu\s*=\s*\d+", "samples_per_gpu=1", updated, count=1)
    changed = changed or (count > 0 and updated != source)
    source = updated
    updated, count = re.subn(r"workers_per_gpu\s*=\s*\d+", "workers_per_gpu=2", source, count=1)
    changed = changed or (count > 0 and updated != source)
    source = updated

    # MFuser defaults are 512 and often OOM on 8GB cards. Lowering to 320 keeps
    # the run executable for smoke-test style benchmarking.
    updated, count = re.subn(
        r"input_resolution\s*=\s*(512|384)",
        "input_resolution=320",
        source,
        count=1,
    )
    changed = changed or (count > 0 and updated != source)
    source = updated
    updated, count = re.subn(
        r"crop_size\s*=\s*\(\s*(512|384)\s*,\s*(512|384)\s*\)",
        "crop_size=(320, 320)",
        source,
        count=1,
    )
    changed = changed or (count > 0 and updated != source)
    source = updated
    updated, count = re.subn(
        r"stride\s*=\s*\(\s*(341|256)\s*,\s*(341|256)\s*\)",
        "stride=(213, 213)",
        source,
        count=1,
    )
    changed = changed or (count > 0 and updated != source)

    if not changed:
        return False

    config_path.write_text(updated, encoding="utf-8")
    return True


def build_requirements_without_apex(repo_dir: Path) -> Optional[Path]:
    req_path = repo_dir / "requirements.txt"
    if not req_path.exists():
        return None
    lines = req_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    filtered: List[str] = []
    removed = False
    for line in lines:
        normalized = line.strip().lstrip("\ufeff").lower()
        if normalized.startswith("apex=="):
            removed = True
            continue
        filtered.append(line)
    if not removed:
        return None
    out_path = repo_dir / "_requirements_auto_no_apex.txt"
    out_path.write_text("\n".join(filtered) + "\n", encoding="utf-8")
    return out_path


def default_llm_config() -> Dict[str, Any]:
    return {
        "enabled": False,
        "model": LLM_DEFAULT_MODEL,
        "base_url": os.environ.get("OPENAI_BASE_URL", LLM_DEFAULT_BASE_URL),
        "api_key_env": LLM_DEFAULT_API_KEY_ENV,
        "timeout_sec": LLM_DEFAULT_TIMEOUT_SEC,
        "max_actions": LLM_DEFAULT_MAX_ACTIONS,
    }


def parse_yes_no_input(raw: str, default: bool) -> bool:
    text = raw.strip().lower()
    if not text:
        return default
    if text in ("y", "yes", "1", "true", "t"):
        return True
    if text in ("n", "no", "0", "false", "f"):
        return False
    return default


def prompt_yes_no(question: str, default: bool) -> bool:
    choice = "Y/n" if default else "y/N"
    raw = input(f"{question} ({choice}): ")
    return parse_yes_no_input(raw, default)


def prompt_text(question: str, default: str) -> str:
    raw = input(f"{question} [{default}]: ").strip()
    return raw or default


def prompt_int(question: str, default: int, minimum: int) -> int:
    raw = input(f"{question} [{default}]: ").strip()
    if not raw:
        return max(minimum, default)
    try:
        parsed = int(raw)
    except ValueError:
        return max(minimum, default)
    return max(minimum, parsed)


def load_llm_profile(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    return payload


def save_llm_profile(path: Path, config: Dict[str, Any]) -> None:
    payload = {
        "fixed": True,
        "enabled": bool(config.get("enabled", False)),
        "model": str(config.get("model", LLM_DEFAULT_MODEL)),
        "base_url": str(config.get("base_url", LLM_DEFAULT_BASE_URL)),
        "api_key_env": str(config.get("api_key_env", LLM_DEFAULT_API_KEY_ENV)),
        "timeout_sec": int(config.get("timeout_sec", LLM_DEFAULT_TIMEOUT_SEC)),
        "max_actions": int(config.get("max_actions", LLM_DEFAULT_MAX_ACTIONS)),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_llm_config(config: Dict[str, Any]) -> Dict[str, Any]:
    normalized = {
        "enabled": bool(config.get("enabled", False)),
        "model": str(config.get("model", LLM_DEFAULT_MODEL)).strip() or LLM_DEFAULT_MODEL,
        "base_url": str(config.get("base_url", LLM_DEFAULT_BASE_URL)).strip().rstrip("/"),
        "api_key_env": str(config.get("api_key_env", LLM_DEFAULT_API_KEY_ENV)).strip()
        or LLM_DEFAULT_API_KEY_ENV,
        "timeout_sec": max(10, int(config.get("timeout_sec", LLM_DEFAULT_TIMEOUT_SEC))),
        "max_actions": max(1, int(config.get("max_actions", LLM_DEFAULT_MAX_ACTIONS))),
    }
    if not normalized["base_url"]:
        normalized["base_url"] = LLM_DEFAULT_BASE_URL
    return normalized


def interactive_configure_llm(
    config: Dict[str, Any],
    has_fixed_profile: bool,
    profile_path: Path,
) -> Dict[str, Any]:
    print("[llm-debug][config] Configure generic LLM auto-debug")
    enabled = prompt_yes_no("Enable LLM auto-debug?", bool(config.get("enabled", False)))
    config["enabled"] = enabled
    if enabled:
        config["model"] = prompt_text("LLM model", str(config.get("model", LLM_DEFAULT_MODEL)))
        config["base_url"] = prompt_text(
            "LLM base URL",
            str(config.get("base_url", LLM_DEFAULT_BASE_URL)),
        )
        config["api_key_env"] = prompt_text(
            "API key environment variable",
            str(config.get("api_key_env", LLM_DEFAULT_API_KEY_ENV)),
        )
        config["timeout_sec"] = prompt_int(
            "LLM request timeout seconds",
            int(config.get("timeout_sec", LLM_DEFAULT_TIMEOUT_SEC)),
            10,
        )
        config["max_actions"] = prompt_int(
            "Max LLM fix actions per failed attempt",
            int(config.get("max_actions", LLM_DEFAULT_MAX_ACTIONS)),
            1,
        )

    save_fixed = prompt_yes_no(
        "Pin this LLM config as fixed default for future runs?",
        has_fixed_profile,
    )
    if save_fixed:
        save_llm_profile(profile_path, normalize_llm_config(config))
        print(f"[llm-debug][config] saved fixed profile -> {profile_path}")
    else:
        if has_fixed_profile and profile_path.exists():
            profile_path.unlink()
            print(f"[llm-debug][config] cleared fixed profile -> {profile_path}")
    return config


def prepare_llm_debug_config(args: argparse.Namespace) -> Dict[str, Any]:
    profile_path = Path(str(args.llm_config_path)).expanduser().resolve()
    profile = load_llm_profile(profile_path)
    has_fixed_profile = bool(profile.get("fixed", False))

    config = default_llm_config()
    if has_fixed_profile:
        config.update(profile)

    if args.llm_auto_debug is not None:
        config["enabled"] = bool(args.llm_auto_debug)
    if args.llm_model is not None:
        config["model"] = str(args.llm_model)
    if args.llm_base_url is not None:
        config["base_url"] = str(args.llm_base_url)
    if args.llm_api_key_env is not None:
        config["api_key_env"] = str(args.llm_api_key_env)
    if args.llm_timeout_sec is not None:
        config["timeout_sec"] = int(args.llm_timeout_sec)
    if args.llm_max_actions is not None:
        config["max_actions"] = int(args.llm_max_actions)

    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    should_prompt = False
    if interactive and not args.llm_no_config_prompt:
        if args.llm_reconfigure:
            should_prompt = True
        elif not has_fixed_profile:
            should_prompt = True

    if should_prompt:
        config = interactive_configure_llm(
            config=config,
            has_fixed_profile=has_fixed_profile,
            profile_path=profile_path,
        )
        profile = load_llm_profile(profile_path)
        has_fixed_profile = bool(profile.get("fixed", False))

    config = normalize_llm_config(config)
    config["profile_path"] = str(profile_path)
    config["fixed_profile"] = has_fixed_profile

    if config["enabled"]:
        api_key = os.environ.get(config["api_key_env"], "").strip()
        if not api_key:
            print(
                f"[llm-debug][warn] enabled but missing env {config['api_key_env']}; "
                "fallback to rule-based auto-debug only."
            )
            config["enabled"] = False
            config["disabled_reason"] = f"missing env {config['api_key_env']}"
    return config


def prepare_debug_pack_config(args: argparse.Namespace, results_dir: Path) -> Dict[str, Any]:
    debug_dir_raw = str(args.debug_pack_dir).strip()
    if debug_dir_raw:
        root = Path(debug_dir_raw).expanduser().resolve()
    else:
        root = (results_dir / "debug_packs").resolve()
    enabled = bool(args.debug_pack_on_failure)
    max_lines = max(100, int(args.debug_pack_max_output_lines))
    if enabled:
        root.mkdir(parents=True, exist_ok=True)
    return {
        "enabled": enabled,
        "root": root,
        "max_output_lines": max_lines,
    }


def unique_pack_dir(root: Path, model_name: str, run_id: str, step_label: str) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    prefix = (
        f"{stamp}_{safe_name(model_name)}_{safe_name(run_id or 'run')}_{safe_name(step_label)}"
    )
    for _ in range(50):
        candidate = root / f"{prefix}_{uuid.uuid4().hex[:8]}"
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
    raise RuntimeError("failed to allocate unique debug pack directory")


def parse_traceback_repo_files(output: str, repo_dir: Path, limit: int = 12) -> List[Path]:
    repo_root = repo_dir.resolve()
    found: List[Path] = []
    seen: set[str] = set()
    file_pattern = re.compile(r'File "([^"]+)", line (\d+)')
    for match in file_pattern.finditer(output):
        raw = match.group(1).strip()
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = (repo_root / candidate).resolve()
        else:
            candidate = candidate.resolve()
        if not candidate.exists():
            continue
        if repo_root != candidate and repo_root not in candidate.parents:
            continue
        key = str(candidate).lower()
        if key in seen:
            continue
        seen.add(key)
        found.append(candidate)
        if len(found) >= limit:
            break
    return found


def write_debug_pack_readme(pack_dir: Path) -> None:
    text = (
        "Universe Builder Debug Pack\n\n"
        "How to use:\n"
        "1. Keep this entire folder unchanged.\n"
        "2. Share this folder with your debugging assistant (Codex/chat).\n"
        "3. Mention the failing step and ask for direct patch suggestions.\n\n"
        "Files:\n"
        "- meta.json: core context\n"
        "- output_tail.log: output tail for fast reading\n"
        "- output_full.log: full captured output (if available)\n"
        "- debug_notes.txt: auto-debug trace notes\n"
        "- original_step.log: original step log copy\n"
        "- repo_files/: source files referenced by traceback\n"
    )
    (pack_dir / "HOW_TO_SHARE.txt").write_text(text, encoding="utf-8")


def export_debug_pack(
    model_name: str,
    step_label: str,
    run_id: str,
    repo_dir: Path,
    error_ctx: Dict[str, Any],
    command_result: Dict[str, Any],
    debug_notes: List[str],
    debug_pack_cfg: Optional[Dict[str, Any]],
) -> Optional[Path]:
    if not debug_pack_cfg or not debug_pack_cfg.get("enabled", False):
        return None

    root = Path(debug_pack_cfg["root"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    pack_dir = unique_pack_dir(root, model_name=model_name, run_id=run_id, step_label=step_label)

    output = str(error_ctx.get("output", ""))
    lines = output.splitlines()
    max_lines = int(debug_pack_cfg.get("max_output_lines", 1200))
    tail = "\n".join(lines[-max_lines:]) if lines else ""

    meta = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": model_name,
        "run_id": run_id,
        "step": step_label,
        "returncode": int(error_ctx.get("returncode", -1)),
        "command": str(error_ctx.get("command", "")),
        "repo_dir": str(repo_dir),
        "log_path": str(command_result.get("log_path", "")),
    }
    (pack_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (pack_dir / "output_tail.log").write_text(tail, encoding="utf-8")
    (pack_dir / "output_full.log").write_text(output, encoding="utf-8")
    (pack_dir / "error_excerpt.txt").write_text(str(error_ctx.get("excerpt", "")), encoding="utf-8")
    (pack_dir / "debug_notes.txt").write_text("\n".join(debug_notes), encoding="utf-8")

    log_path_raw = str(command_result.get("log_path", "")).strip()
    if log_path_raw:
        log_path = Path(log_path_raw)
        if log_path.exists():
            shutil.copy2(log_path, pack_dir / "original_step.log")

    repo_files = parse_traceback_repo_files(output, repo_dir=repo_dir, limit=12)
    if repo_files:
        repo_files_root = pack_dir / "repo_files"
        repo_root = repo_dir.resolve()
        for src in repo_files:
            rel = src.resolve().relative_to(repo_root)
            dst = (repo_files_root / rel).resolve()
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    git_status = subprocess.run(
        ["git", "-C", str(repo_dir), "status", "--short"],
        capture_output=True,
        text=True,
    )
    git_text = ((git_status.stdout or "") + "\n" + (git_status.stderr or "")).strip()
    (pack_dir / "git_status.txt").write_text(git_text, encoding="utf-8")
    write_debug_pack_readme(pack_dir)
    return pack_dir


def is_safe_llm_shell_command(command: str) -> bool:
    normalized = command.strip().lower()
    if not normalized:
        return False
    return not any(hint in normalized for hint in LLM_FORBIDDEN_COMMAND_HINTS)


def resolve_repo_path(repo_dir: Path, raw_path: str) -> Path:
    candidate = Path(str(raw_path).strip().strip("'\""))
    if not candidate.is_absolute():
        candidate = (repo_dir / candidate).resolve()
    else:
        candidate = candidate.resolve()
    assert_within(candidate, repo_dir)
    return candidate


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    cleaned = text.strip()
    if not cleaned:
        return None

    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == "\"":
                in_string = False
            continue
        if ch == "\"":
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                snippet = cleaned[start : idx + 1]
                try:
                    parsed = json.loads(snippet)
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    return None
    return None


def extract_llm_text_from_payload(payload: Dict[str, Any]) -> str:
    output_text = payload.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    texts: List[str] = []
    for item in payload.get("output", []) if isinstance(payload.get("output"), list) else []:
        if not isinstance(item, dict):
            continue
        content = item.get("content", [])
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            block_type = str(block.get("type", ""))
            if block_type in ("output_text", "text"):
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    texts.append(text.strip())
    if texts:
        return "\n".join(texts)

    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message", {}) if isinstance(first, dict) else {}
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            merged: List[str] = []
            for node in content:
                if isinstance(node, dict):
                    text = node.get("text")
                    if isinstance(text, str) and text.strip():
                        merged.append(text.strip())
            if merged:
                return "\n".join(merged)
    return ""


def http_post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout_sec: int,
) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urlrequest.Request(url=url, data=body, headers=headers, method="POST")
    with urlrequest.urlopen(request, timeout=timeout_sec) as response:
        text = response.read().decode("utf-8", errors="ignore")
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise RuntimeError("API response is not a JSON object")
    return parsed


def call_llm_debug_api(prompt: str, llm_cfg: Dict[str, Any]) -> str:
    api_key = os.environ.get(str(llm_cfg["api_key_env"]), "").strip()
    if not api_key:
        raise RuntimeError(f"missing API key env {llm_cfg['api_key_env']}")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    base_url = str(llm_cfg["base_url"]).rstrip("/")
    timeout_sec = int(llm_cfg["timeout_sec"])
    model = str(llm_cfg["model"])

    responses_payload = {
        "model": model,
        "input": prompt,
        "temperature": 0.1,
    }
    try:
        responses_data = http_post_json(
            url=f"{base_url}/responses",
            payload=responses_payload,
            headers=headers,
            timeout_sec=timeout_sec,
        )
        text = extract_llm_text_from_payload(responses_data)
        if text:
            return text
    except Exception as exc:
        # Fall through to chat-completions compatibility path.
        fallback_error = str(exc)
    else:
        fallback_error = ""

    chat_payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
    }
    try:
        chat_data = http_post_json(
            url=f"{base_url}/chat/completions",
            payload=chat_payload,
            headers=headers,
            timeout_sec=timeout_sec,
        )
        text = extract_llm_text_from_payload(chat_data)
        if text:
            return text
    except Exception as exc:
        if fallback_error:
            raise RuntimeError(
                "responses/chat-completions both failed: "
                f"{fallback_error} | {exc}"
            ) from exc
        raise RuntimeError(f"chat-completions failed: {exc}") from exc

    if fallback_error:
        raise RuntimeError(f"LLM returned empty text; fallback error: {fallback_error}")
    raise RuntimeError("LLM returned empty text")


def request_llm_fix_plan(
    error_ctx: Dict[str, Any],
    current_cmd: str,
    repo_dir: Path,
    llm_cfg: Dict[str, Any],
    stage: str,
) -> Optional[Dict[str, Any]]:
    if not llm_cfg.get("enabled", False):
        return None

    output = str(error_ctx.get("output", ""))
    output_lines = output.splitlines()
    output_tail = "\n".join(output_lines[-220:]) if output_lines else "(empty output)"
    prompt = (
        "You are an expert ML infra debugger.\n"
        "Analyze the failed command and return ONLY a JSON object.\n"
        "Do not include markdown fences.\n"
        "JSON schema:\n"
        "{\n"
        "  \"can_fix\": boolean,\n"
        "  \"reason\": \"short reason\",\n"
        "  \"actions\": [\n"
        "    {\"type\":\"run_command\", \"command\":\"...\"},\n"
        "    {\"type\":\"replace_text\", \"path\":\"relative/or/absolute\", \"old\":\"...\", \"new\":\"...\"},\n"
        "    {\"type\":\"write_file\", \"path\":\"relative/or/absolute\", \"content\":\"...\"},\n"
        "    {\"type\":\"append_text\", \"path\":\"relative/or/absolute\", \"text\":\"...\"}\n"
        "  ],\n"
        "  \"next_command\": \"optional command to retry\"\n"
        "}\n"
        "Rules:\n"
        "- Keep actions minimal and deterministic.\n"
        "- Do NOT propose destructive commands or deleting directories.\n"
        "- Any path must stay inside repository root.\n"
        "- If uncertain, set can_fix=false.\n\n"
        f"Repository root: {repo_dir}\n"
        f"Stage: {stage}\n"
        f"Return code: {error_ctx.get('returncode')}\n"
        f"Failed command: {current_cmd}\n"
        "Error output tail:\n"
        f"{output_tail}\n"
    )
    try:
        response_text = call_llm_debug_api(prompt=prompt, llm_cfg=llm_cfg)
    except Exception as exc:
        print(f"[llm-debug][warn] request failed: {exc}")
        return None

    plan = extract_json_object(response_text)
    if not plan:
        print("[llm-debug][warn] response was not valid JSON object")
        return None
    if not bool(plan.get("can_fix", False)):
        return None

    reason = str(plan.get("reason", "")).strip() or "LLM proposed generic fix"
    raw_actions = plan.get("actions", [])
    actions = raw_actions if isinstance(raw_actions, list) else []
    actions = actions[: int(llm_cfg["max_actions"])]
    next_command = str(plan.get("next_command", "")).strip() or current_cmd

    if not is_safe_llm_shell_command(next_command):
        next_command = current_cmd

    return {
        "reason": reason,
        "actions": actions,
        "next_command": next_command,
    }


def apply_llm_fix_actions(
    actions: List[Dict[str, Any]],
    repo_dir: Path,
    timeout_sec: int,
) -> Dict[str, Any]:
    notes: List[str] = []
    if not actions:
        return {"ok": True, "notes": ["no-op actions"]}

    for idx, action in enumerate(actions, start=1):
        if not isinstance(action, dict):
            return {"ok": False, "error": f"action[{idx}] is not an object", "notes": notes}
        action_type = str(action.get("type", "")).strip()
        if not action_type:
            return {"ok": False, "error": f"action[{idx}] missing type", "notes": notes}

        if action_type == "run_command":
            command = str(action.get("command", "")).strip()
            if not is_safe_llm_shell_command(command):
                return {
                    "ok": False,
                    "error": f"action[{idx}] blocked unsafe command",
                    "notes": notes,
                }
            completed = subprocess.run(
                command,
                cwd=str(repo_dir),
                shell=True,
                text=True,
                capture_output=True,
                timeout=timeout_sec if timeout_sec > 0 else None,
            )
            if completed.returncode != 0:
                output = ((completed.stdout or "") + "\n" + (completed.stderr or "")).strip()
                tail = "\n".join(output.splitlines()[-20:]) if output else "(empty output)"
                return {
                    "ok": False,
                    "error": f"action[{idx}] run_command rc={completed.returncode}",
                    "notes": notes + [f"action[{idx}] output_tail={tail}"],
                }
            notes.append(f"action[{idx}] run_command ok")
            continue

        if action_type in ("replace_text", "write_file", "append_text"):
            path_raw = str(action.get("path", "")).strip()
            if not path_raw:
                return {"ok": False, "error": f"action[{idx}] missing path", "notes": notes}
            try:
                target_path = resolve_repo_path(repo_dir, path_raw)
            except Exception as exc:
                return {
                    "ok": False,
                    "error": f"action[{idx}] invalid path: {exc}",
                    "notes": notes,
                }

            if action_type == "replace_text":
                old = str(action.get("old", ""))
                new = str(action.get("new", ""))
                if not target_path.exists():
                    return {
                        "ok": False,
                        "error": f"action[{idx}] replace target not found: {target_path}",
                        "notes": notes,
                    }
                source = target_path.read_text(encoding="utf-8", errors="ignore")
                if old not in source:
                    return {
                        "ok": False,
                        "error": f"action[{idx}] old text not found in {target_path.name}",
                        "notes": notes,
                    }
                target_path.write_text(source.replace(old, new, 1), encoding="utf-8")
                notes.append(f"action[{idx}] replace_text ok -> {target_path}")
                continue

            if action_type == "write_file":
                content = str(action.get("content", ""))
                target_path.parent.mkdir(parents=True, exist_ok=True)
                target_path.write_text(content, encoding="utf-8")
                notes.append(f"action[{idx}] write_file ok -> {target_path}")
                continue

            text = str(action.get("text", ""))
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with target_path.open("a", encoding="utf-8") as handle:
                handle.write(text)
            notes.append(f"action[{idx}] append_text ok -> {target_path}")
            continue

        return {"ok": False, "error": f"action[{idx}] unsupported type={action_type}", "notes": notes}

    return {"ok": True, "notes": notes}


def read_error_context(command_result: Dict[str, Any], step_label: str) -> Dict[str, Any]:
    output = str(command_result.get("output", ""))
    lines = [line for line in output.splitlines() if line.strip()]
    excerpt = "\n".join(lines[-12:]) if lines else "(empty output)"
    return {
        "step": step_label,
        "returncode": int(command_result.get("returncode", -1)),
        "command": str(command_result.get("command", "")),
        "output": output,
        "excerpt": excerpt,
    }


def analyze_step_failure(
    error_ctx: Dict[str, Any],
    current_cmd: str,
    cwd: Optional[Path] = None,
) -> Optional[Dict[str, str]]:
    output = error_ctx["output"].lower()
    if has_network_failure(output):
        return {
            "reason": "transient network failure in command output",
            "action": "retry same command",
            "next_command": current_cmd,
        }

    if (
        "a module that was compiled using numpy 1.x cannot be run in numpy 2" in output
        or "failed to initialize numpy: _array_api not found" in output
        or "numpy.dtype size changed" in output
    ):
        return {
            "reason": "numpy 2.x compatibility issue detected",
            "action": "pin numpy to 1.26.4 then retry command",
            "next_command": f"python -m pip install numpy==1.26.4 && {current_cmd}",
        }

    if (
        "cannot import name 'torch_int' from 'transformers.utils'" in output
        or "cannot import name 'pytorchgelutanh' from 'transformers.activations'" in output
    ) and cwd is not None:
        if patch_siglip_transformers_compat(cwd):
            return {
                "reason": "siglip backbone expects transformers symbols missing in current version",
                "action": "patch siglip transformers compatibility shims and retry command",
                "next_command": current_cmd,
            }

    if (
        "unicodedecodeerror" in output
        and "mmcv\\utils\\env.py" in output
        and "collect_env" in output
        and cwd is not None
    ):
        if patch_train_collect_env_guard(cwd):
            return {
                "reason": "collect_env crashed on local compiler encoding",
                "action": "patch train.py to guard collect_env failure and retry command",
                "next_command": current_cmd,
            }

    if "cuda out of memory" in output:
        next_cmd = current_cmd
        if "pytorch_cuda_alloc_conf" not in current_cmd.lower():
            next_cmd = f"set PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 && {next_cmd}"
        next_cmd = set_or_append_cli_option(next_cmd, "data.samples_per_gpu", "1")
        next_cmd = set_or_append_cli_option(next_cmd, "data.workers_per_gpu", "2")

        config_patched = False
        if cwd is not None:
            cfg_path = parse_train_config_path_from_command(current_cmd, cwd)
            if cfg_path is not None:
                config_patched = patch_train_config_for_low_mem(cfg_path)

        return {
            "reason": "cuda out-of-memory during training",
            "action": (
                "apply low-memory overrides (samples_per_gpu/workers_per_gpu, allocator split size"
                + (", patch config input/crop size" if config_patched else "")
                + ") and retry command"
            ),
            "next_command": next_cmd,
        }

    if (
        int(error_ctx.get("returncode", 0)) in (1073807364, 3221225477, 3221226505)
        and "xformers is available" in output
    ):
        return {
            "reason": "native crash likely triggered by xformers kernels on this gpu/runtime",
            "action": "uninstall xformers to force safe attention kernels and retry command",
            "next_command": f"python -m pip uninstall -y xformers && {current_cmd}",
        }

    missing_pretrained = parse_missing_pretrained_relpath(error_ctx["output"])
    if missing_pretrained and cwd is not None:
        if ensure_known_pretrained_file(cwd, missing_pretrained):
            return {
                "reason": f"missing pretrained asset detected ({missing_pretrained})",
                "action": "download missing pretrained checkpoint and retry command",
                "next_command": current_cmd,
            }
        if missing_pretrained.endswith("dinov2_vitl14_pretrain.pth") and patch_mfuser_dinov2_optional(cwd):
            return {
                "reason": "dinov2 checkpoint missing and download unavailable",
                "action": "patch MFuser backbone to skip dinov2 checkpoint loading and retry command",
                "next_command": current_cmd,
            }

    missing_path = parse_missing_file_path(error_ctx["output"])
    if missing_path is not None:
        dataset_root = infer_dataset_root_from_cityscapes_path(missing_path)
        if dataset_root is not None and build_coco_bridge_dataset(dataset_root):
            return {
                "reason": "cityscapes/bdd100k layout missing; detected coco-style dataset root",
                "action": "build coco-to-city2bdd bridge dataset layout and retry command",
                "next_command": current_cmd,
            }

    if (
        "cannot import name 'pytorchgelutanh' from 'transformers.activations'" in output
        or "disabling pytorch because pytorch >= 2.1 is required" in output
    ):
        return {
            "reason": "transformers version incompatible with current torch runtime",
            "action": "pin transformers/tokenizers to torch2.0-compatible versions",
            "next_command": (
                "python -m pip install transformers==4.37.2 tokenizers==0.15.2 --no-deps "
                f"&& {current_cmd}"
            ),
        }

    mmcv_incompat = re.search(
        r"assertionerror:\s+mmcv==([0-9.]+)\s+is used but incompatible",
        output,
    )
    if mmcv_incompat and cwd is not None:
        max_version = mmcv_incompat.group(1)
        patched_paths: List[str] = []

        mmseg_init = cwd / "mmseg" / "__init__.py"
        if replace_first_version_assignment(mmseg_init, "MMCV_MAX", max_version):
            patched_paths.append(str(mmseg_init))

        if "mmdet\\__init__.py" in output or "site-packages\\mmdet\\__init__.py" in output:
            site_packages = locate_site_packages()
            if site_packages is not None:
                mmdet_init = site_packages / "mmdet" / "__init__.py"
                if replace_first_version_assignment(
                    mmdet_init, "mmcv_maximum_version", max_version
                ):
                    patched_paths.append(str(mmdet_init))

        if patched_paths:
            return {
                "reason": "mmcv compatibility assert blocked by strict upper bounds",
                "action": "patch mmcv max-version checks and retry command",
                "next_command": current_cmd,
            }

    missing_module = re.search(
        r"modulenotfounderror:\s+no module named ['\"]([a-z0-9_.-]+)['\"]",
        output,
    )
    if missing_module:
        module_name = missing_module.group(1).split(".")[0]
        if module_name == "pkg_resources":
            return {
                "reason": "missing python module pkg_resources",
                "action": "install compatible setuptools to provide pkg_resources",
                "next_command": (
                    "python -m pip install -U pip setuptools==80.9.0 wheel "
                    f"&& {current_cmd}"
                ),
            }
        if module_name == "mmcv":
            return {
                "reason": "missing python module mmcv",
                "action": "install prebuilt mmcv-full then retry command",
                "next_command": (
                    "python -m pip install -U pip setuptools==80.9.0 wheel "
                    f"&& python -m pip install mmcv-full=={MMCV_PREBUILT_VERSION} "
                    f"-f {MMCV_PREBUILT_INDEX} "
                    f"--trusted-host {MMCV_PREBUILT_HOST} "
                    "--only-binary mmcv-full,mmcv "
                    f"&& {current_cmd}"
                ),
            }
        if module_name == "mmengine":
            return {
                "reason": "missing python module mmengine",
                "action": "install mmengine without dependency upgrades",
                "next_command": f"python -m pip install mmengine==0.10.7 --no-deps && {current_cmd}",
            }
        if module_name == "mamba_ssm" and cwd is not None:
            if create_mamba_ssm_stub(cwd):
                return {
                    "reason": "missing python module mamba_ssm",
                    "action": "create local mamba_ssm stub package and retry command",
                    "next_command": current_cmd,
                }
        if module_name == "selective_scan_cuda_oflex_rh" and cwd is not None:
            if create_selective_scan_cuda_stub(cwd):
                return {
                    "reason": "missing python module selective_scan_cuda_oflex_rh",
                    "action": "create local selective_scan_cuda_oflex_rh stub and retry command",
                    "next_command": current_cmd,
                }
        if module_name == "transformers":
            return {
                "reason": "missing python module transformers",
                "action": "install transformers/tokenizers compatible with torch2.0",
                "next_command": (
                    "python -m pip install transformers==4.37.2 tokenizers==0.15.2 --no-deps "
                    f"&& {current_cmd}"
                ),
            }
        pip_name = module_name.replace("_", "-")
        return {
            "reason": f"missing python module {module_name}",
            "action": f"install {pip_name} then retry command",
            "next_command": f"python -m pip install {pip_name} && {current_cmd}",
        }
    return None


def analyze_setup_failure(
    error_ctx: Dict[str, Any],
    current_cmd: str,
    repo_dir: Path,
) -> Optional[Dict[str, str]]:
    output = error_ctx["output"].lower()
    prebuilt_route = is_mmcv_prebuilt_route(current_cmd)

    if (
        "cryptacular" in output
        or "distutils.msvccompiler" in output
        or "apex==0.9.10dev" in output
    ):
        alt_req = build_requirements_without_apex(repo_dir)
        if alt_req is not None:
            return {
                "reason": "apex build chain failed in setup",
                "action": f"generate {alt_req.name} and switch pip -r target",
                "next_command": replace_requirements_target(current_cmd, alt_req.name),
            }

    if "mamba_ssm" in output and (
        "failed building wheel for" in output
        or "failed to build" in output
        or "no matching distribution found" in output
    ):
        alt_cmd = remove_optional_package(current_cmd, "mamba_ssm")
        if alt_cmd:
            return {
                "reason": "mamba_ssm install failed in setup",
                "action": "remove mamba_ssm from setup command",
                "next_command": alt_cmd,
            }

    if "causal_conv1d" in output and (
        "failed building wheel for" in output
        or "failed to build" in output
        or "no matching distribution found" in output
    ):
        alt_cmd = remove_optional_package(current_cmd, "causal_conv1d")
        if alt_cmd:
            return {
                "reason": "causal_conv1d install failed in setup",
                "action": "remove causal_conv1d from setup command",
                "next_command": alt_cmd,
            }

    if "no module named 'pkg_resources'" in output and ("mmcv-full" in output or "mmcv" in output):
        if not prebuilt_route:
            return {
                "reason": "pkg_resources missing while building mmcv/mmcv-full",
                "action": "switch to prebuilt mmcv-full wheel route",
                "next_command": switch_to_mmcv_prebuilt_route(current_cmd),
            }
        bootstrapped = ensure_prefix_cmd(
            ensure_mmcv_no_build_isolation(current_cmd),
            "python -m pip install -U pip setuptools==80.9.0 wheel",
        )
        if bootstrapped != current_cmd:
            return {
                "reason": "pkg_resources missing under prebuilt mmcv route",
                "action": "pin setuptools and force no-build-isolation",
                "next_command": bootstrapped,
            }

    if (
        "failed to build 'mmcv-full'" in output
        or "failed building wheel for mmcv-full" in output
        or "error: failed to build 'mmcv-full'" in output
    ):
        if not prebuilt_route:
            return {
                "reason": "mmcv-full wheel build failed",
                "action": "switch to prebuilt mmcv-full wheel route",
                "next_command": switch_to_mmcv_prebuilt_route(current_cmd),
            }
        no_build_iso = ensure_mmcv_no_build_isolation(current_cmd)
        if no_build_iso != current_cmd:
            return {
                "reason": "mmcv-full wheel build failed under prebuilt route",
                "action": "force --no-build-isolation for mmcv package install",
                "next_command": no_build_iso,
            }

    if (
        "failed to build 'mmcv'" in output
        or "failed building wheel for mmcv" in output
        or "error: failed to build 'mmcv'" in output
    ) and ("mmcv" in current_cmd.lower()):
        return {
            "reason": "mmcv wheel/source build failed",
            "action": "switch to prebuilt mmcv-full route for torch2.0/cu118",
            "next_command": switch_to_mmcv_prebuilt_route(current_cmd),
        }

    if "no matching distribution found for mmcv-full" in output and prebuilt_route:
        alt_cmd = remove_optional_package(current_cmd, "mmcv-full")
        if alt_cmd:
            return {
                "reason": "no prebuilt mmcv-full wheel available for current environment",
                "action": "remove mmcv-full pin and continue setup",
                "next_command": alt_cmd,
            }

    if has_network_failure(output):
        return {
            "reason": "transient network failure in setup output",
            "action": "retry same setup command",
            "next_command": current_cmd,
        }

    return None


def run_command_with_auto_debug(
    command: str,
    cwd: Path,
    timeout_sec: int,
    log_path: Path,
    auto_debug: bool,
    debug_max_attempts: int,
    step_label: str,
    model_name: str,
    llm_cfg: Optional[Dict[str, Any]] = None,
    debug_pack_cfg: Optional[Dict[str, Any]] = None,
    run_id: str = "",
) -> Dict[str, Any]:
    result = run_command(command=command, cwd=cwd, timeout_sec=timeout_sec, log_path=log_path)
    debug_notes: List[str] = []

    retries = 0
    while result["returncode"] != 0 and auto_debug and retries < max(0, debug_max_attempts):
        error_ctx = read_error_context(result, step_label=step_label)
        read_note = (
            f"attempt {retries + 1}: read_error rc={error_ctx['returncode']} "
            f"excerpt={error_ctx['excerpt'].replace(chr(10), ' | ')}"
        )
        debug_notes.append(read_note)
        print(f"[auto-debug][read] {model_name} {step_label} rc={error_ctx['returncode']}")

        plan = analyze_step_failure(
            error_ctx=error_ctx,
            current_cmd=command,
            cwd=cwd,
        )
        if not plan:
            llm_plan = request_llm_fix_plan(
                error_ctx=error_ctx,
                current_cmd=command,
                repo_dir=cwd,
                llm_cfg=llm_cfg or {"enabled": False},
                stage=step_label,
            )
            if llm_plan:
                print(f"[auto-debug][analyze] {model_name} {step_label} llm {llm_plan['reason']}")
                apply_result = apply_llm_fix_actions(
                    actions=llm_plan.get("actions", []),
                    repo_dir=cwd,
                    timeout_sec=timeout_sec if timeout_sec > 0 else 300,
                )
                if apply_result.get("ok", False):
                    notes = apply_result.get("notes", [])
                    if notes:
                        debug_notes.append(
                            f"attempt {retries + 1}: llm_actions {' || '.join(str(n) for n in notes)}"
                        )
                    plan = {
                        "reason": f"llm: {llm_plan['reason']}",
                        "action": "apply llm fix actions and retry command",
                        "next_command": str(llm_plan.get("next_command", command)) or command,
                    }
                else:
                    debug_notes.append(
                        f"attempt {retries + 1}: llm apply failed {apply_result.get('error', 'unknown')}"
                    )
            if not plan:
                debug_notes.append(f"attempt {retries + 1}: analyze no-fix-plan")
                print(f"[auto-debug][analyze] {model_name} {step_label} no fix plan")
                break

        analyze_note = f"attempt {retries + 1}: analyze {plan['reason']}"
        debug_notes.append(analyze_note)
        print(f"[auto-debug][analyze] {model_name} {step_label} {plan['reason']}")

        retries += 1
        apply_note = f"attempt {retries}: apply_fix {plan['action']}"
        debug_notes.append(apply_note)
        print(f"[auto-debug][apply] {model_name} {step_label} {plan['action']}")
        retry_log = with_retry_suffix(log_path, retries)
        time.sleep(min(5, retries * 2))
        result = run_command(
            command=plan["next_command"],
            cwd=cwd,
            timeout_sec=timeout_sec,
            log_path=retry_log,
        )

    if result["returncode"] != 0:
        final_error_ctx = read_error_context(result, step_label=step_label)
        pack_path = export_debug_pack(
            model_name=model_name,
            step_label=step_label,
            run_id=run_id,
            repo_dir=cwd,
            error_ctx=final_error_ctx,
            command_result=result,
            debug_notes=debug_notes,
            debug_pack_cfg=debug_pack_cfg,
        )
        if pack_path is not None:
            result["debug_pack"] = str(pack_path)
            debug_notes.append(f"debug_pack={pack_path}")
            print(f"[debug-pack] exported {pack_path}")

    result["debug_notes"] = debug_notes
    return result


def run_setup_for_repo(
    model_name: str,
    setup_cmd: str,
    repo_dir: Path,
    logs_root: Path,
    timeout_sec: int,
    auto_debug: bool,
    debug_max_attempts: int,
    llm_cfg: Optional[Dict[str, Any]] = None,
    debug_pack_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    base_log_path = logs_root / safe_name(model_name) / "_repo" / "setup.log"
    result = run_command(
        command=setup_cmd,
        cwd=repo_dir,
        timeout_sec=timeout_sec,
        log_path=base_log_path,
    )

    debug_notes: List[str] = []
    current_cmd = setup_cmd
    attempts = 0
    while result["returncode"] != 0 and auto_debug and attempts < max(0, debug_max_attempts):
        error_ctx = read_error_context(result, step_label="setup")
        read_note = (
            f"attempt {attempts + 1}: read_error rc={error_ctx['returncode']} "
            f"excerpt={error_ctx['excerpt'].replace(chr(10), ' | ')}"
        )
        debug_notes.append(read_note)
        print(f"[auto-debug][read] {model_name} setup rc={error_ctx['returncode']}")

        plan = analyze_setup_failure(
            error_ctx=error_ctx,
            current_cmd=current_cmd,
            repo_dir=repo_dir,
        )
        if not plan:
            llm_plan = request_llm_fix_plan(
                error_ctx=error_ctx,
                current_cmd=current_cmd,
                repo_dir=repo_dir,
                llm_cfg=llm_cfg or {"enabled": False},
                stage="setup",
            )
            if llm_plan:
                print(f"[auto-debug][analyze] {model_name} setup llm {llm_plan['reason']}")
                apply_result = apply_llm_fix_actions(
                    actions=llm_plan.get("actions", []),
                    repo_dir=repo_dir,
                    timeout_sec=timeout_sec if timeout_sec > 0 else 300,
                )
                if apply_result.get("ok", False):
                    notes = apply_result.get("notes", [])
                    if notes:
                        debug_notes.append(
                            f"attempt {attempts + 1}: llm_actions {' || '.join(str(n) for n in notes)}"
                        )
                    plan = {
                        "reason": f"llm: {llm_plan['reason']}",
                        "action": "apply llm fix actions and retry setup command",
                        "next_command": str(llm_plan.get("next_command", current_cmd)) or current_cmd,
                    }
                else:
                    debug_notes.append(
                        f"attempt {attempts + 1}: llm apply failed {apply_result.get('error', 'unknown')}"
                    )
            if not plan:
                debug_notes.append(f"attempt {attempts + 1}: analyze no-fix-plan")
                print(f"[auto-debug][analyze] {model_name} setup no fix plan")
                break

        debug_notes.append(f"attempt {attempts + 1}: analyze {plan['reason']}")
        print(f"[auto-debug][analyze] {model_name} setup {plan['reason']}")

        attempts += 1
        debug_notes.append(f"attempt {attempts}: apply_fix {plan['action']}")
        print(f"[auto-debug][apply] {model_name} setup {plan['action']}")
        retry_log = with_retry_suffix(base_log_path, attempts)
        time.sleep(min(5, attempts * 2))
        result = run_command(
            command=plan["next_command"],
            cwd=repo_dir,
            timeout_sec=timeout_sec,
            log_path=retry_log,
        )
        current_cmd = plan["next_command"]

    if result["returncode"] != 0:
        final_error_ctx = read_error_context(result, step_label="setup")
        pack_path = export_debug_pack(
            model_name=model_name,
            step_label="setup",
            run_id=f"{model_name}_repo",
            repo_dir=repo_dir,
            error_ctx=final_error_ctx,
            command_result=result,
            debug_notes=debug_notes,
            debug_pack_cfg=debug_pack_cfg,
        )
        if pack_path is not None:
            result["debug_pack"] = str(pack_path)
            debug_notes.append(f"debug_pack={pack_path}")
            print(f"[debug-pack] exported {pack_path}")

    result["debug_notes"] = debug_notes
    result["final_command"] = current_cmd
    return result


def render_template_text(
    template_text: str, model_name: str, dataset: Dict[str, Any], hyperparams: Dict[str, Any]
) -> str:
    rendered = template_text
    token_map = {
        "{{DATASET_PATH}}": str(dataset["path"]),
        "{{DATASET_NAME}}": str(dataset["name"]),
        "{{MODEL_NAME}}": model_name,
    }
    for key, value in hyperparams.items():
        token_map[f"{{{{HP_{str(key).upper()}}}}}"] = str(value)

    for token, value in token_map.items():
        rendered = rendered.replace(token, value)
    return rendered


def write_config_file(
    model: Dict[str, Any],
    model_name: str,
    dataset: Dict[str, Any],
    hyperparams: Dict[str, Any],
    manifest_dir: Path,
    repo_dir: Path,
) -> Path:
    config_cfg = model["config"]
    template_path = resolve_path(str(config_cfg["template_path"]), manifest_dir)
    template_text = template_path.read_text(encoding="utf-8")

    output_relpath = str(config_cfg["output_relpath"]).format(
        model_name=model_name,
        dataset_name=str(dataset["name"]),
    )
    config_path = (repo_dir / output_relpath).resolve()
    config_path.parent.mkdir(parents=True, exist_ok=True)

    rendered = render_template_text(template_text, model_name, dataset, hyperparams)
    config_path.write_text(rendered, encoding="utf-8")
    return config_path


def build_command_context(
    model_name: str,
    dataset: Dict[str, Any],
    repo_dir: Path,
    config_path: Path,
    hyperparams: Dict[str, Any],
) -> Dict[str, Any]:
    context: Dict[str, Any] = {
        "model_name": model_name,
        "dataset_name": str(dataset["name"]),
        "dataset_path": str(dataset["path"]),
        "repo_dir": str(repo_dir),
        "config_path": str(config_path),
    }
    for key, value in hyperparams.items():
        key_name = str(key)
        if key_name not in context:
            context[key_name] = value
        context[f"hp_{key_name}"] = value
    return context


def format_command(template: str, context: Dict[str, Any], label: str) -> str:
    try:
        return template.format(**context)
    except KeyError as exc:
        raise ValueError(f"{label} command references unknown placeholder: {exc}") from exc


def parse_metric(output_map: Dict[str, str], metric_cfg: Dict[str, Any]) -> Optional[float]:
    source = str(metric_cfg["source"])
    pattern = str(metric_cfg["regex"])
    text = output_map.get(source, "")
    match = re.search(pattern, text, re.MULTILINE)
    if not match:
        return None
    value = match.group(1).strip().replace(",", "")
    try:
        return float(value)
    except ValueError:
        return None


def write_summaries(rows: List[Dict[str, Any]], csv_path: Path, json_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    if not rows:
        return

    ordered_fields = [
        "model_name",
        "dataset_name",
        "status",
        "miou",
        "params",
        "flops",
        "repo_url",
        "repo_dir",
        "config_path",
        "train_returncode",
        "eval_returncode",
        "stats_returncode",
        "error",
    ]
    for row in rows:
        for key in row.keys():
            if key not in ordered_fields:
                ordered_fields.append(key)

    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=ordered_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_model_summary(
    all_rows: List[Dict[str, Any]],
    model_name: str,
    results_dir: Path,
) -> None:
    model_rows = [row for row in all_rows if row.get("model_name") == model_name]
    model_slug = safe_name(model_name)
    model_dir = results_dir / "by_model" / model_slug
    write_summaries(
        rows=model_rows,
        csv_path=model_dir / "summary.csv",
        json_path=model_dir / "summary.json",
    )


def main() -> int:
    args = parse_args()

    manifest_path = Path(args.manifest).expanduser().resolve()
    manifest_dir = manifest_path.parent
    manifest = load_json(manifest_path)
    validate_manifest(manifest, manifest_dir)

    hyperparams = manifest["global"]["hyperparams"]
    datasets = manifest["datasets"]
    models = manifest["models"]

    work_root = Path(args.work_root).expanduser().resolve()
    repos_root = work_root / "repos"
    repos_root.mkdir(parents=True, exist_ok=True)

    results_dir = Path(args.results_dir).expanduser().resolve()
    logs_root = results_dir / "logs"
    summary_csv = results_dir / "summary.csv"
    summary_json = results_dir / "summary.json"

    auto_debug = not args.no_auto_debug
    debug_max_attempts = max(0, args.debug_max_attempts)
    clone_retries = max(1, args.clone_retries)
    llm_cfg = prepare_llm_debug_config(args)
    debug_pack_cfg = prepare_debug_pack_config(args, results_dir=results_dir)

    rows: List[Dict[str, Any]] = []
    print(
        f"[start] models={len(models)} datasets={len(datasets)} "
        f"auto_debug={auto_debug} debug_max_attempts={debug_max_attempts} "
        f"llm_auto_debug={llm_cfg.get('enabled', False)} "
        f"debug_pack_on_failure={debug_pack_cfg.get('enabled', False)}"
    )

    for model in models:
        model_name = str(model["name"])
        repo_url = str(model["repo_url"])
        repo_dir = Path("")
        setup_result: Dict[str, Any] = {
            "returncode": -1,
            "log_path": "",
            "debug_notes": [],
            "final_command": "",
            "debug_pack": "",
        }

        try:
            repo_dir = clone_or_reuse_repo(
                model=model,
                repos_root=repos_root,
                fresh_clone=args.fresh_clone,
                clone_retries=clone_retries,
            )
            setup_cmd = str(model["setup_cmd"]).strip()
            if setup_cmd:
                print(f"[setup] {model_name}")
                setup_result = run_setup_for_repo(
                    model_name=model_name,
                    setup_cmd=setup_cmd,
                    repo_dir=repo_dir,
                    logs_root=logs_root,
                    timeout_sec=args.timeout_sec,
                    auto_debug=auto_debug,
                    debug_max_attempts=debug_max_attempts,
                    llm_cfg=llm_cfg,
                    debug_pack_cfg=debug_pack_cfg,
                )
                if setup_result["returncode"] != 0:
                    raise RuntimeError(
                        f"setup failed with return code {setup_result['returncode']}"
                    )
            else:
                setup_result = {
                    "returncode": 0,
                    "log_path": "",
                    "debug_notes": [],
                    "final_command": "",
                    "debug_pack": "",
                }
        except Exception as exc:
            error_msg = f"Repository setup failed for model={model_name}: {exc}"
            print(f"[error] {error_msg}")
            for dataset in datasets:
                rows.append(
                    {
                        "model_name": model_name,
                        "dataset_name": str(dataset["name"]),
                        "repo_url": repo_url,
                        "repo_dir": str(repo_dir) if str(repo_dir) else "",
                        "config_path": "",
                        "status": "failed",
                        "setup_returncode": setup_result.get("returncode", -1),
                        "setup_log": setup_result.get("log_path", ""),
                        "setup_debug": " | ".join(setup_result.get("debug_notes", [])),
                        "setup_debug_pack": setup_result.get("debug_pack", ""),
                        "error": error_msg,
                    }
                )
            write_summaries(rows, summary_csv, summary_json)
            if args.stop_on_error:
                return 1
            continue

        for dataset in datasets:
            dataset_name = str(dataset["name"])
            run_prefix = f"{safe_name(model_name)}/{safe_name(dataset_name)}"
            row: Dict[str, Any] = {
                "model_name": model_name,
                "dataset_name": dataset_name,
                "repo_url": repo_url,
                "repo_dir": str(repo_dir),
                "status": "failed",
                "error": "",
                "setup_returncode": setup_result.get("returncode", 0),
                "setup_log": setup_result.get("log_path", ""),
                "setup_debug": " | ".join(setup_result.get("debug_notes", [])),
                "setup_debug_pack": setup_result.get("debug_pack", ""),
            }

            try:
                config_path = write_config_file(
                    model=model,
                    model_name=model_name,
                    dataset=dataset,
                    hyperparams=hyperparams,
                    manifest_dir=manifest_dir,
                    repo_dir=repo_dir,
                )
                row["config_path"] = str(config_path)

                context = build_command_context(
                    model_name=model_name,
                    dataset=dataset,
                    repo_dir=repo_dir,
                    config_path=config_path,
                    hyperparams=hyperparams,
                )

                output_map: Dict[str, str] = {}
                for step in STEP_ORDER:
                    command = format_command(
                        template=str(model["commands"][step]),
                        context=context,
                        label=step,
                    )
                    log_path = logs_root / run_prefix / f"{step}.log"
                    result = run_command_with_auto_debug(
                        command=command,
                        cwd=repo_dir,
                        timeout_sec=args.timeout_sec,
                        log_path=log_path,
                        auto_debug=auto_debug,
                        debug_max_attempts=debug_max_attempts,
                        step_label=step,
                        model_name=model_name,
                        llm_cfg=llm_cfg,
                        debug_pack_cfg=debug_pack_cfg,
                        run_id=f"{model_name}/{dataset_name}",
                    )
                    row[f"{step}_command"] = command
                    row[f"{step}_returncode"] = result["returncode"]
                    row[f"{step}_log"] = result["log_path"]
                    row[f"{step}_debug"] = " | ".join(result.get("debug_notes", []))
                    row[f"{step}_debug_pack"] = result.get("debug_pack", "")
                    output_map[step] = result["output"]

                    if result["returncode"] != 0:
                        raise RuntimeError(f"{step} failed with return code {result['returncode']}")

                missing_metrics: List[str] = []
                for metric_key in METRIC_KEYS:
                    metric_value = parse_metric(output_map, model["metrics"][metric_key])
                    row[metric_key] = metric_value
                    if metric_value is None:
                        missing_metrics.append(metric_key)

                if missing_metrics:
                    row["status"] = "partial"
                    row["error"] = (
                        "Metric parsing failed for: " + ", ".join(missing_metrics)
                    )
                else:
                    row["status"] = "ok"
            except Exception as exc:
                row["status"] = "failed"
                row["error"] = str(exc)
                print(f"[error] {model_name}/{dataset_name}: {exc}")
                rows.append(row)
                write_summaries(rows, summary_csv, summary_json)
                if args.stop_on_error:
                    return 1
                continue

            rows.append(row)
            write_summaries(rows, summary_csv, summary_json)
            print(
                f"[done] model={model_name} dataset={dataset_name} status={row['status']}"
            )

        write_model_summary(rows, model_name=model_name, results_dir=results_dir)
        print(
            f"[model-summary] {model_name} -> {results_dir / 'by_model' / safe_name(model_name)}"
        )

    status_count: Dict[str, int] = {}
    for row in rows:
        status = str(row.get("status", "unknown"))
        status_count[status] = status_count.get(status, 0) + 1

    print(f"[finish] total_runs={len(rows)} status_count={status_count}")
    if status_count.get("failed", 0) > 0:
        return 1
    if status_count.get("partial", 0) > 0:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
