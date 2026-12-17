#!/usr/bin/env python3
"""Fail-closed Antigravity PreToolUse hook enforcing repo-relative clean-room exclusions.

Works across Antigravity CLI, Desktop App, and IDE by reading tool call JSON from stdin
(supporting both native Antigravity `toolCall.{name,args}` and `tool_name`/`tool_input`
wire formats) and returning `{"decision": "deny", "reason": "..."}` with exit code 0.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import sys
from pathlib import Path
from typing import Any


def emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def deny(reason: str) -> None:
    emit({"decision": "deny", "reason": reason})
    sys.exit(0)


def allow() -> None:
    emit({})
    sys.exit(0)


def find_repo_root(script_path: Path, event_cwd: str | None) -> Path:
    # `.agents/scripts/clean_room_guard.py` -> repo root is 2 levels up from `.agents/scripts`
    candidate = script_path.resolve().parent.parent.parent
    if (candidate / ".agents").is_dir():
        return candidate
    if event_cwd:
        p = Path(event_cwd).resolve()
        for parent in [p, *p.parents]:
            if (parent / ".agents").is_dir() or (parent / ".git").exists():
                return parent
        return p
    return Path.cwd().resolve()


def load_policy(repo_root: Path) -> dict[str, Any]:
    policy_path = repo_root / ".agents" / "clean_room_policy.json"
    with policy_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def normalize_rel_path(raw_path: str, repo_root: Path, cwd: Path) -> tuple[str | None, str]:
    """Return (repo_relative_posix_path_or_None, resolved_posix_path)."""
    expanded = os.path.expanduser(raw_path)
    p = Path(expanded)
    if not p.is_absolute():
        p = cwd / p
    resolved = Path(os.path.realpath(p))
    root_resolved = Path(os.path.realpath(repo_root))
    try:
        rel = resolved.relative_to(root_resolved).as_posix()
    except ValueError:
        rel = None
    return rel, resolved.as_posix()


def path_matches_policy(raw_path: str, repo_root: Path, cwd: Path, policy: dict[str, Any]) -> str | None:
    rel, abs_posix = normalize_rel_path(raw_path, repo_root, cwd)
    basename = Path(abs_posix).name
    for forbidden_name in policy.get("protected_basenames", []):
        if basename == forbidden_name:
            return f"Access to protected clean-room file `{forbidden_name}` is denied by .agents/clean_room_policy.json."

    if rel is None:
        return None

    for pattern in policy.get("deny_read_paths", []):
        norm_pat = pattern.strip("/")
        if rel == norm_pat or rel.startswith(norm_pat + "/"):
            return f"Access to `{rel}` is denied by clean-room rule `{pattern}`."
        if fnmatch.fnmatch(rel, norm_pat):
            return f"Access to `{rel}` is denied by clean-room glob `{pattern}`."
    return None


def iter_string_values(obj: Any, key_hint: str = ""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from iter_string_values(v, str(k))
    elif isinstance(obj, list):
        for item in obj:
            yield from iter_string_values(item, key_hint)
    elif isinstance(obj, str):
        yield key_hint, obj


def check_shell_command(cmd: str, policy: dict[str, Any]) -> str | None:
    # Allow dedicated helper scripts only when NOT chained with other commands
    is_chained = bool(re.search(r"[;&|`$()<>\n]", cmd))
    if not is_chained:
        for allowed in policy.get("allowed_command_substrings", []):
            if allowed in cmd:
                return None

    # Strip full paths to explicitly allowed sibling test files FIRST so commands like
    # `git diff inference_src/test/rust/test/post_training_analysis_by_agent.rs` do not
    # trip the directory-level `git` guard, while `git diff inference_src/test/rust/test/`
    # and `post_training_analysis.rs` remain blocked.
    scrubbed = re.sub(
        r"(?:\./|\.\./)*inference_src/test/rust/test/"
        r"(?:post_training_analysis_by_agent|compare_post_training_analysis)\.rs(?![A-Za-z0-9_./-])",
        "",
        cmd,
    )
    # Also strip bare target/module names for `cargo test` / `cargo check`
    scrubbed = re.sub(
        r"(?:compare_post_training_analysis|post_training_analysis_by_agent)(?:\.rs)?(?![A-Za-z0-9_./-])",
        "",
        scrubbed,
    )

    for rx in policy.get("shell_forbidden_regexes", []):
        if re.search(rx, scrubbed):
            return (
                "Shell command blocked by clean-room policy (.agents/clean_room_policy.json): "
                f"matched forbidden pattern `{rx}`."
            )

    # Catch wildcard/glob evasion attempts like `post_training_anal*.rs` or `post_training_a?alysis`
    if re.search(r"post_training_[a-z_*?\[\]]*\.rs", scrubbed, re.IGNORECASE):
        return (
            "Shell command blocked by clean-room policy: wildcard/glob reference to "
            "`post_training_*.rs` is not permitted."
        )

    # Catch `git log`, `git show`, `git diff`, `git grep`, `git cat-file` targeting the excluded file
    if re.search(r"\bgit\s+(?:show|log|diff|grep|cat-file|blame)\b", scrubbed, re.IGNORECASE):
        if re.search(r"post_training_analysis|inference_src/test/rust/test", scrubbed, re.IGNORECASE):
            return (
                "Shell command blocked by clean-room policy: inspecting git history for "
                "`post_training_analysis.rs` is not permitted."
            )

    return None


def main() -> None:
    try:
        raw = sys.stdin.read()
        if not raw.strip():
            deny("Clean-room hook received empty stdin payload (fail-closed).")
        event = json.loads(raw)
    except Exception as exc:
        deny(f"Clean-room hook failed to parse stdin JSON (fail-closed): {exc}")

    try:
        script_path = Path(__file__)
        event_cwd = event.get("cwd") or event.get("workspace")
        repo_root = find_repo_root(script_path, event_cwd)
        cwd = Path(event_cwd).resolve() if event_cwd else repo_root
        policy = load_policy(repo_root)
    except Exception as exc:
        deny(f"Clean-room hook failed to load policy (fail-closed): {exc}")

    if not policy.get("enabled", True):
        allow()

    # Support both native Antigravity (`toolCall.name`/`toolCall.args`) and Claude-style (`tool_name`/`tool_input`)
    tool_call = event.get("toolCall") if isinstance(event.get("toolCall"), dict) else {}
    tool_name = str(tool_call.get("name") or event.get("tool_name") or event.get("tool") or "").strip()
    tool_args = tool_call.get("args")
    if tool_args is None:
        tool_args = event.get("tool_input") or event.get("args") or {}

    lower_tool = tool_name.lower()

    # 1. Inspect shell / command execution tools
    if lower_tool in {"run_command", "bash", "execute_command", "shell", "send_command_input"}:
        for key, val in iter_string_values(tool_args):
            if key.lower() in {"commandline", "command", "cmd", "input", ""}:
                reason = check_shell_command(val, policy)
                if reason:
                    deny(reason)
        allow()

    # 2. Inspect file-read, file-write, edit, directory-list, and search/grep tools
    path_keys = {
        "path",
        "file_path",
        "filepath",
        "absolutepath",
        "targetfile",
        "searchpath",
        "searchdirectory",
        "directorypath",
        "dir",
        "directory",
        "file",
        "target",
    }
    query_keys = {"query", "pattern", "regex", "glob", "includes", "include"}

    for key, val in iter_string_values(tool_args):
        kl = key.lower()
        if kl in path_keys:
            reason = path_matches_policy(val, repo_root, cwd, policy)
            if reason:
                deny(reason)
        elif kl in query_keys:
            scrubbed = re.sub(r"post_training_analysis_by_agent\b", "", val)
            scrubbed = re.sub(r"compare_post_training_analysis\b", "", scrubbed)
            if re.search(r"post_training_analysis\.rs", scrubbed, re.IGNORECASE):
                deny(
                    "Search query blocked by clean-room policy: searching for "
                    "`post_training_analysis.rs` is not permitted."
                )
            if kl in {"glob", "includes", "include"} and re.search(
                r"(?:^|[/{,])docs(?:/|$|[},])", val, re.IGNORECASE
            ):
                deny(
                    "Search glob/include blocked by clean-room policy: searching inside "
                    "`docs/` is not permitted."
                )

    allow()


if __name__ == "__main__":
    main()
