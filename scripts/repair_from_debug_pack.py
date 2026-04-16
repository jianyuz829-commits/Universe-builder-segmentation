#!/usr/bin/env python
"""Repair repository from an exported Universe Builder debug pack."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

import run_universe_builder as ub


DEFAULT_PROFILE_PATH = Path.home() / ".universe_builder" / "llm_debug_profile.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-repair repo by reading a Universe Builder debug pack."
    )
    parser.add_argument("--debug-pack", required=True, help="Path to debug pack directory.")
    parser.add_argument("--repo-dir", default="", help="Override repo dir from debug pack meta.")
    parser.add_argument("--llm-model", default=None, help="LLM model override.")
    parser.add_argument("--llm-base-url", default=None, help="LLM base URL override.")
    parser.add_argument("--llm-api-key-env", default=None, help="API key env var override.")
    parser.add_argument("--llm-timeout-sec", type=int, default=None, help="LLM request timeout.")
    parser.add_argument("--llm-max-actions", type=int, default=None, help="Max actions to apply.")
    parser.add_argument(
        "--llm-config-path",
        default=str(DEFAULT_PROFILE_PATH),
        help="Persistent LLM profile JSON path.",
    )
    parser.add_argument(
        "--no-retry-command",
        action="store_true",
        help="Do not retry failing command after applying fixes.",
    )
    parser.add_argument(
        "--retry-timeout-sec",
        type=int,
        default=0,
        help="Retry command timeout in seconds; 0 disables timeout.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def build_llm_cfg(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = ub.default_llm_config()

    profile_path = Path(str(args.llm_config_path)).expanduser().resolve()
    profile = ub.load_llm_profile(profile_path)
    if bool(profile.get("fixed", False)):
        cfg.update(profile)

    if args.llm_model is not None:
        cfg["model"] = str(args.llm_model)
    if args.llm_base_url is not None:
        cfg["base_url"] = str(args.llm_base_url)
    if args.llm_api_key_env is not None:
        cfg["api_key_env"] = str(args.llm_api_key_env)
    if args.llm_timeout_sec is not None:
        cfg["timeout_sec"] = int(args.llm_timeout_sec)
    if args.llm_max_actions is not None:
        cfg["max_actions"] = int(args.llm_max_actions)

    cfg["enabled"] = True
    cfg = ub.normalize_llm_config(cfg)

    api_key = os.environ.get(cfg["api_key_env"], "").strip()
    if not api_key:
        raise RuntimeError(
            f"missing API key env {cfg['api_key_env']} (set it before running repair)"
        )
    return cfg


def main() -> int:
    args = parse_args()
    pack_dir = Path(args.debug_pack).expanduser().resolve()
    if not pack_dir.exists() or not pack_dir.is_dir():
        raise RuntimeError(f"debug pack not found: {pack_dir}")

    meta_path = pack_dir / "meta.json"
    if not meta_path.exists():
        raise RuntimeError(f"meta.json not found in debug pack: {meta_path}")
    meta = load_json(meta_path)

    if args.repo_dir:
        repo_dir = Path(args.repo_dir).expanduser().resolve()
    else:
        repo_dir = Path(str(meta.get("repo_dir", ""))).expanduser().resolve()
    if not repo_dir.exists():
        raise RuntimeError(f"repo_dir not found: {repo_dir}")

    output_full_path = pack_dir / "output_full.log"
    output_tail_path = pack_dir / "output_tail.log"
    excerpt_path = pack_dir / "error_excerpt.txt"

    output = ""
    if output_full_path.exists():
        output = output_full_path.read_text(encoding="utf-8", errors="ignore")
    elif output_tail_path.exists():
        output = output_tail_path.read_text(encoding="utf-8", errors="ignore")

    excerpt = ""
    if excerpt_path.exists():
        excerpt = excerpt_path.read_text(encoding="utf-8", errors="ignore")

    llm_cfg = build_llm_cfg(args)

    error_ctx = {
        "step": str(meta.get("step", "unknown")),
        "returncode": int(meta.get("returncode", -1)),
        "command": str(meta.get("command", "")).strip(),
        "output": output,
        "excerpt": excerpt,
    }
    current_cmd = str(meta.get("command", "")).strip()
    stage = f"repair:{error_ctx['step']}"

    plan = ub.request_llm_fix_plan(
        error_ctx=error_ctx,
        current_cmd=current_cmd,
        repo_dir=repo_dir,
        llm_cfg=llm_cfg,
        stage=stage,
    )
    if not plan:
        print("[repair] no fix plan generated")
        return 1

    print(f"[repair] plan: {plan['reason']}")
    apply_result = ub.apply_llm_fix_actions(
        actions=plan.get("actions", []),
        repo_dir=repo_dir,
        timeout_sec=max(30, int(llm_cfg.get("timeout_sec", 90))),
    )
    if not apply_result.get("ok", False):
        print(f"[repair] apply failed: {apply_result.get('error', 'unknown')}")
        result_payload = {
            "plan": plan,
            "apply_result": apply_result,
            "retry": None,
        }
        (pack_dir / "repair_result.json").write_text(
            json.dumps(result_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return 2

    print("[repair] apply ok")
    retry_result = None
    if not args.no_retry_command:
        retry_cmd = str(plan.get("next_command", "")).strip() or current_cmd
        if retry_cmd:
            retry_log = pack_dir / "repair_retry.log"
            retry_result = ub.run_command(
                command=retry_cmd,
                cwd=repo_dir,
                timeout_sec=int(args.retry_timeout_sec),
                log_path=retry_log,
            )
            print(f"[repair] retry rc={retry_result.get('returncode', -1)}")

    result_payload = {
        "plan": plan,
        "apply_result": apply_result,
        "retry": retry_result,
    }
    (pack_dir / "repair_result.json").write_text(
        json.dumps(result_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if retry_result is not None and int(retry_result.get("returncode", 1)) != 0:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
