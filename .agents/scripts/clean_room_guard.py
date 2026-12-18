#!/usr/bin/env python3
"""Fail-closed Antigravity PreToolUse hook enforcing repo-relative clean-room exclusions
and workspace-root containment across both file tools and shell commands.

Works across Antigravity CLI, Desktop App, and IDE by reading tool call JSON from stdin
(supporting both native Antigravity `toolCall.{name,args}` and `tool_name`/`tool_input`
wire formats) and returning `{"decision": "deny", "reason": "..."}` with exit code 0.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shlex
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


def _is_allowed_outside_path(abs_posix: str, allowed_prefixes: list[str]) -> bool:
    for entry in allowed_prefixes:
        norm = entry.rstrip("/")
        if not norm:
            continue
        if abs_posix == norm or abs_posix.startswith(norm + "/"):
            return True
    return False


def _expand_path_vars(raw_path: str, cwd: Path) -> str:
    """Expand `~`, `$HOME`/`${HOME}`, and `$PWD`/`${PWD}` deterministically."""
    home = os.environ.get("HOME") or str(Path.home())
    cwd_str = str(cwd)
    expanded = raw_path.replace("${HOME}", home).replace("${PWD}", cwd_str)
    expanded = re.sub(r"\$HOME(?![A-Za-z0-9_])", home, expanded)
    expanded = re.sub(r"\$PWD(?![A-Za-z0-9_])", cwd_str, expanded)
    expanded = os.path.expanduser(expanded)
    return expanded


def normalize_rel_path(raw_path: str, repo_root: Path, cwd: Path) -> tuple[str | None, str]:
    """Return (repo_relative_posix_path_or_None, resolved_posix_path)."""
    expanded = _expand_path_vars(raw_path, cwd)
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


def path_matches_policy(
    raw_path: str,
    repo_root: Path,
    cwd: Path,
    policy: dict[str, Any],
    *,
    allow_outside_executables: bool = False,
) -> str | None:
    if re.search(r"\$(?:OLDPWD|\{OLDPWD\})(?![A-Za-z0-9_])", raw_path):
        if policy.get("deny_outside_repo", False):
            return (
                f"Access to `{raw_path}` referencing $OLDPWD is denied by "
                ".agents/clean_room_policy.json (`deny_outside_repo`)."
            )

    rel, abs_posix = normalize_rel_path(raw_path, repo_root, cwd)
    basename = Path(abs_posix).name
    for forbidden_name in policy.get("protected_basenames", []):
        if basename == forbidden_name:
            return (
                f"Access to protected clean-room file `{forbidden_name}` is denied by "
                ".agents/clean_room_policy.json."
            )

    if rel is None:
        if policy.get("deny_outside_repo", False):
            if _is_allowed_outside_path(abs_posix, policy.get("allow_outside_repo_paths", [])):
                return None
            if allow_outside_executables and _is_allowed_outside_path(
                abs_posix, policy.get("allow_outside_repo_executables", [])
            ):
                return None
            return (
                f"Access to `{raw_path}` (resolves to `{abs_posix}`, outside repo root) "
                "is denied by .agents/clean_room_policy.json (`deny_outside_repo`)."
            )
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


# ---------------------------------------------------------------------------
# Shell command tokenization & workspace-containment analysis
# ---------------------------------------------------------------------------

_REDIR_PREFIX_RE = re.compile(r"^(?:\d*)(?:>>?|<<?|<&|>&|&>>?)(.*)$")
_INLINE_REDIR_SPLIT_RE = re.compile(r"(?:\d*)(?:>>?|<<?|&>>?)")
_ENV_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_PATHLIKE_RE = re.compile(
    r"^(?:\.\.(?:/|$)|/|~)"
    r"|(?:^|/)\.\.(?:/|$)"
    r"|\$(?:HOME|\{HOME\}|OLDPWD|\{OLDPWD\}|PWD|\{PWD\})(?![A-Za-z0-9_])"
)
_INLINE_SCRIPT_ESCAPE_RE = re.compile(
    r"""(?x)
    (?:^|[\s"'=(,:;])(
        \.\.(?:/[^\s"'`),;]*)?
        | ~(?:/[^\s"'`),;]*)?
        | \$(?:HOME|\{HOME\}|OLDPWD|\{OLDPWD\}|PWD|\{PWD\})(?:/[^\s"'`),;]*)?
        | /(?:etc|home|Users|root|var|tmp|opt|mnt|media|proc|sys|srv|usr/local/etc)(?:/[^\s"'`),;]*)?
        | [A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*/\.\.(?:/[^\s"'`),;]*)?
    )
    """
)
_INLINE_PYTHON_HOME_RE = re.compile(r"\b(?:Path\.home\s*\(|expanduser\s*\()", re.IGNORECASE)


def _split_shell_segments(cmd: str) -> list[str]:
    """Split a shell command into sequential segments on &&, ||, ;, |, & and newlines,
    respecting single/double quotes and backslash escapes."""
    segments: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    i = 0
    n = len(cmd)

    while i < n:
        ch = cmd[i]
        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            buf.append(ch)
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            i += 1
            continue
        if not in_single and not in_double:
            if ch in {";", "\n"}:
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf = []
                i += 1
                continue
            if ch == "|":
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf = []
                i += 2 if (i + 1 < n and cmd[i + 1] == "|") else 1
                continue
            if ch == "&":
                # Preserve file-descriptor redirections like `2>&1`, `>&2`, `<&0`, `&>/dev/null`
                prev = cmd[i - 1] if i > 0 else ""
                nxt = cmd[i + 1] if i + 1 < n else ""
                if prev in {">", "<"} or nxt == ">":
                    buf.append(ch)
                    i += 1
                    continue
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf = []
                i += 2 if nxt == "&" else 1
                continue
        buf.append(ch)
        i += 1

    tail = "".join(buf).strip()
    if tail:
        segments.append(tail)
    return segments


def _extract_subshells(cmd: str) -> list[str]:
    """Extract inner commands from `$(...)` and backtick substitutions (outside single quotes)."""
    subs: list[str] = []
    in_single = False
    escaped = False
    i = 0
    n = len(cmd)

    while i < n:
        ch = cmd[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            escaped = True
            i += 1
            continue
        if ch == "'":
            in_single = not in_single
            i += 1
            continue
        if not in_single:
            if ch == "$" and i + 1 < n and cmd[i + 1] == "(":
                depth = 1
                j = i + 2
                while j < n and depth > 0:
                    if cmd[j] == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if cmd[j] == "(":
                        depth += 1
                    elif cmd[j] == ")":
                        depth -= 1
                    j += 1
                inner = cmd[i + 2 : j - 1].strip() if depth == 0 else cmd[i + 2 :].strip()
                if inner:
                    subs.append(inner)
                i = j
                continue
            if ch == "`":
                j = i + 1
                while j < n and cmd[j] != "`":
                    if cmd[j] == "\\" and j + 1 < n:
                        j += 2
                        continue
                    j += 1
                inner = cmd[i + 1 : j].strip()
                if inner:
                    subs.append(inner)
                i = j + 1
                continue
        i += 1
    return subs


def _tokenize_segment(segment: str) -> list[str]:
    """Tokenize a shell segment with shlex (splitting unspaced redirections cleanly),
    falling back to whitespace splitting on malformed quoting."""
    try:
        lexer = shlex.shlex(segment, posix=True)
        lexer.whitespace_split = True
        lexer.commenters = ""
        raw_tokens = list(lexer)
    except ValueError:
        raw_tokens = segment.split()

    tokens: list[str] = []
    for tok in raw_tokens:
        # Handle unspaced redirections inside a token such as `cat</etc/passwd` or `foo>out`
        # while leaving URLs, flags, and `2>&1` intact.
        if (
            not _URL_SCHEME_RE.match(tok)
            and re.search(r"[<>]", tok)
            and not re.match(r"^\d*[<>]&-?\d+$", tok)
        ):
            m_lead = _REDIR_PREFIX_RE.match(tok)
            if m_lead:
                target = m_lead.group(1)
                if target and not target.startswith("&"):
                    tokens.append(target)
                continue
            parts = _INLINE_REDIR_SPLIT_RE.split(tok)
            for p in parts:
                if p and not p.startswith("&"):
                    tokens.append(p)
            continue
        tokens.append(tok)
    return tokens


def _extract_path_candidates_from_token(tok: str) -> list[str]:
    """Extract candidate path values from a token (handling flags like `--manifest-path=/x`
    and env assignments like `FOO=../bar`)."""
    if not tok or _URL_SCHEME_RE.match(tok):
        return []
    if re.match(r"^\d*[<>]&-?\d+$", tok):
        return []

    candidates: list[str] = []
    m_env = _ENV_ASSIGN_RE.match(tok)
    if m_env:
        key, val = m_env.group(1), m_env.group(2)
        if key == "PATH":
            return []
        if val:
            candidates.append(val)
        return candidates

    if tok.startswith("-") and "=" in tok:
        _, val = tok.split("=", 1)
        if val and not _URL_SCHEME_RE.match(val):
            candidates.append(val)
        return candidates

    # Short flag glued to a path: -C/outside, -I/outside, -f../secret
    if re.match(r"^-[A-Za-z](?:/|~|\.\.(?:/|$)|\$)", tok):
        candidates.append(tok[2:])
        return candidates

    if tok.startswith("-"):
        return []

    candidates.append(tok)
    return candidates


def _is_pathlike(val: str) -> bool:
    return bool(_PATHLIKE_RE.search(val))


def _is_existing_symlink_outside(val: str, repo_root: Path, cwd: Path) -> bool:
    """Detect an in-repo symlink (or path traversing one) that points outside repo_root."""
    p = Path(val)
    if not p.is_absolute():
        p = cwd / p
    if not (p.exists() or p.is_symlink()):
        return False
    rel, _ = normalize_rel_path(val, repo_root, cwd)
    return rel is None


def _check_inline_script_escapes(
    script_text: str,
    repo_root: Path,
    cwd: Path,
    policy: dict[str, Any],
) -> str | None:
    if not policy.get("deny_outside_repo", False):
        return None
    if _INLINE_PYTHON_HOME_RE.search(script_text):
        return (
            "Shell inline script blocked by clean-room policy (`deny_outside_repo`): "
            "accessing home directory via `Path.home()` / `expanduser()` is not permitted."
        )
    for m in _INLINE_SCRIPT_ESCAPE_RE.finditer(script_text):
        cand = m.group(1).strip()
        if not cand or _URL_SCHEME_RE.match(cand):
            continue
        reason = path_matches_policy(cand, repo_root, cwd, policy)
        if reason:
            return reason
    return None


def _check_shell_workspace_containment(
    cmd: str,
    repo_root: Path,
    cwd: Path,
    policy: dict[str, Any],
    *,
    _depth: int = 0,
) -> str | None:
    if not policy.get("deny_outside_repo", False):
        return None
    if _depth > 4:
        return "Shell command exceeded recursion limit in clean-room guard (fail-closed)."

    # 1. Recursively inspect command substitutions `$(...)` and backticks
    for sub in _extract_subshells(cmd):
        reason = check_shell_command(sub, repo_root, cwd, policy, _depth=_depth + 1)
        if reason:
            return reason

    seg_cwd = cwd
    search_cmds = {"grep", "egrep", "fgrep", "rg", "ag", "ack"}
    search_value_flags = {
        "-e", "--regexp", "--regex", "-m", "--max-count", "-A", "-B", "-C",
        "--context", "-g", "--glob", "-t", "--type", "-T", "--type-not",
    }
    search_path_flags = {"-f", "--file", "-g", "--glob"}
    inline_script_cmds = {"python", "python3", "perl", "ruby", "node", "awk"}
    shell_cmds = {"bash", "sh", "zsh", "dash"}

    for segment in _split_shell_segments(cmd):
        tokens = _tokenize_segment(segment)
        if not tokens:
            continue

        # Validate leading KEY=VAL env assignments
        idx = 0
        while idx < len(tokens) and _ENV_ASSIGN_RE.match(tokens[idx]):
            for cand in _extract_path_candidates_from_token(tokens[idx]):
                if _is_pathlike(cand) or _is_existing_symlink_outside(cand, repo_root, seg_cwd):
                    reason = path_matches_policy(cand, repo_root, seg_cwd, policy)
                    if reason:
                        return reason
            idx += 1

        if idx >= len(tokens):
            continue

        cmd_tok = tokens[idx]
        cmd_base = Path(cmd_tok).name

        # Validate command executable itself (position 0)
        if _is_pathlike(cmd_tok) or _is_existing_symlink_outside(cmd_tok, repo_root, seg_cwd):
            reason = path_matches_policy(
                cmd_tok,
                repo_root,
                seg_cwd,
                policy,
                allow_outside_executables=True,
            )
            if reason:
                return reason

        # Handle wrapper prefixes like `env`, `command`, `exec`, `nohup`
        arg_start = idx + 1
        if cmd_base in {"env", "command", "exec", "nohup"} and arg_start < len(tokens):
            while arg_start < len(tokens) and (
                tokens[arg_start].startswith("-") or _ENV_ASSIGN_RE.match(tokens[arg_start])
            ):
                for cand in _extract_path_candidates_from_token(tokens[arg_start]):
                    if _is_pathlike(cand) or _is_existing_symlink_outside(cand, repo_root, seg_cwd):
                        reason = path_matches_policy(cand, repo_root, seg_cwd, policy)
                        if reason:
                            return reason
                arg_start += 1
            if arg_start < len(tokens):
                cmd_tok = tokens[arg_start]
                cmd_base = Path(cmd_tok).name
                if _is_pathlike(cmd_tok) or _is_existing_symlink_outside(cmd_tok, repo_root, seg_cwd):
                    reason = path_matches_policy(
                        cmd_tok,
                        repo_root,
                        seg_cwd,
                        policy,
                        allow_outside_executables=True,
                    )
                    if reason:
                        return reason
                arg_start += 1

        args = tokens[arg_start:]

        # Track `cd` / `pushd` and block escaping repo_root (including bare `cd` -> $HOME and `cd -`)
        if cmd_base in {"cd", "pushd"}:
            target_args = [a for a in args if a not in {"-L", "-P", "-e", "--"}]
            if not target_args:
                return (
                    f"`{cmd_base}` with no arguments navigates to $HOME (outside repo root), "
                    "which is denied by .agents/clean_room_policy.json (`deny_outside_repo`)."
                )
            dest = target_args[0]
            if dest == "-":
                return (
                    f"`{cmd_base} -` navigates to $OLDPWD (may escape repo root), "
                    "which is denied by .agents/clean_room_policy.json (`deny_outside_repo`)."
                )
            reason = path_matches_policy(dest, repo_root, seg_cwd, policy)
            if reason:
                return reason
            _, resolved_dest = normalize_rel_path(dest, repo_root, seg_cwd)
            seg_cwd = Path(resolved_dest)
            continue

        # Recursively check `bash -c "..."` / `sh -c "..."` (including combined flags like `-ec`, `-lc`)
        if cmd_base in shell_cmds:
            i = 0
            while i < len(args):
                a = args[i]
                if re.match(r"^-[A-Za-z]*c$", a) and i + 1 < len(args):
                    reason = check_shell_command(
                        args[i + 1], repo_root, seg_cwd, policy, _depth=_depth + 1
                    )
                    if reason:
                        return reason
                    i += 2
                    continue
                for cand in _extract_path_candidates_from_token(a):
                    if _is_pathlike(cand) or _is_existing_symlink_outside(cand, repo_root, seg_cwd):
                        reason = path_matches_policy(cand, repo_root, seg_cwd, policy)
                        if reason:
                            return reason
                i += 1
            continue

        # Inspect inline script interpreters (`python3 -c ...`, `perl -e ...`, `awk '...' ...`)
        if cmd_base in inline_script_cmds:
            i = 0
            awk_saw_program = False
            while i < len(args):
                a = args[i]
                if cmd_base in {"python", "python3"} and a == "-c" and i + 1 < len(args):
                    reason = _check_inline_script_escapes(args[i + 1], repo_root, seg_cwd, policy)
                    if reason:
                        return reason
                    i += 2
                    continue
                if cmd_base in {"perl", "ruby", "node"} and a in {"-e", "-E"} and i + 1 < len(args):
                    reason = _check_inline_script_escapes(args[i + 1], repo_root, seg_cwd, policy)
                    if reason:
                        return reason
                    i += 2
                    continue
                if cmd_base == "awk" and not a.startswith("-") and not awk_saw_program:
                    awk_saw_program = True
                    reason = _check_inline_script_escapes(a, repo_root, seg_cwd, policy)
                    if reason:
                        return reason
                    i += 1
                    continue
                for cand in _extract_path_candidates_from_token(a):
                    if _is_pathlike(cand) or _is_existing_symlink_outside(cand, repo_root, seg_cwd):
                        reason = path_matches_policy(cand, repo_root, seg_cwd, policy)
                        if reason:
                            return reason
                i += 1
            continue

        # Inspect search commands (`grep`, `rg`, etc.): skip pattern arg for outside-repo path check,
        # while checking all file/directory/glob/flag-file args strictly.
        if cmd_base in search_cmds:
            has_explicit_pattern = any(
                a in {"-e", "--regexp", "--regex", "-f", "--file"}
                or a.startswith(("--regexp=", "--regex=", "--file="))
                or (a.startswith(("-e", "-f")) and len(a) > 2)
                for a in args
            )
            saw_positional_pattern = has_explicit_pattern
            expect_value_for: str | None = None
            after_double_dash = False
            for a in args:
                if expect_value_for is not None:
                    flag = expect_value_for
                    expect_value_for = None
                    if flag in search_path_flags:
                        if _is_pathlike(a) or _is_existing_symlink_outside(a, repo_root, seg_cwd):
                            reason = path_matches_policy(a, repo_root, seg_cwd, policy)
                            if reason:
                                return reason
                    continue
                if not after_double_dash and a == "--":
                    after_double_dash = True
                    continue
                if not after_double_dash and a in search_value_flags | search_path_flags:
                    expect_value_for = a
                    continue
                if not after_double_dash and a.startswith("-"):
                    if a.startswith(("--file=", "--glob=")):
                        _, val = a.split("=", 1)
                        if _is_pathlike(val) or _is_existing_symlink_outside(val, repo_root, seg_cwd):
                            reason = path_matches_policy(val, repo_root, seg_cwd, policy)
                            if reason:
                                return reason
                    elif re.match(r"^-[fg](?:/|~|\.\.(?:/|$)|\$)", a):
                        val = a[2:]
                        reason = path_matches_policy(val, repo_root, seg_cwd, policy)
                        if reason:
                            return reason
                    continue
                if not saw_positional_pattern:
                    saw_positional_pattern = True
                    continue
                if _is_pathlike(a) or _is_existing_symlink_outside(a, repo_root, seg_cwd):
                    reason = path_matches_policy(a, repo_root, seg_cwd, policy)
                    if reason:
                        return reason
            continue

        # General commands (`cat`, `ls`, `find`, `sed`, `git`, `cargo`, etc.)
        skip_next_sed_expr = False
        sed_saw_program = False
        has_sed_e_or_f = cmd_base == "sed" and any(
            a in {"-e", "-f", "--expression", "--file"}
            or a.startswith(("--expression=", "--file="))
            for a in args
        )
        for a in args:
            if skip_next_sed_expr:
                skip_next_sed_expr = False
                reason = _check_inline_script_escapes(a, repo_root, seg_cwd, policy)
                if reason:
                    return reason
                continue
            if cmd_base == "sed":
                if a in {"-e", "--expression"}:
                    skip_next_sed_expr = True
                    continue
                if not a.startswith("-") and not has_sed_e_or_f and not sed_saw_program:
                    sed_saw_program = True
                    reason = _check_inline_script_escapes(a, repo_root, seg_cwd, policy)
                    if reason:
                        return reason
                    continue
            for cand in _extract_path_candidates_from_token(a):
                if _is_pathlike(cand) or _is_existing_symlink_outside(cand, repo_root, seg_cwd):
                    reason = path_matches_policy(cand, repo_root, seg_cwd, policy)
                    if reason:
                        return reason

    return None


def check_shell_command(
    cmd: str,
    repo_root: Path,
    cwd: Path,
    policy: dict[str, Any],
    *,
    _depth: int = 0,
) -> str | None:
    # Enforce workspace containment FIRST (so e.g. `bash /tmp/verify_eval_suite.sh` cannot bypass it)
    containment_reason = _check_shell_workspace_containment(
        cmd, repo_root, cwd, policy, _depth=_depth
    )
    if containment_reason:
        return containment_reason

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
                reason = check_shell_command(val, repo_root, cwd, policy)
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
            if kl in {"glob", "includes", "include"}:
                if re.search(r"(?:^|[/{,])docs(?:/|$|[},])", val, re.IGNORECASE):
                    deny(
                        "Search glob/include blocked by clean-room policy: searching inside "
                        "`docs/` is not permitted."
                    )
                if policy.get("deny_outside_repo", False) and (
                    _is_pathlike(val) or re.search(r"(?:^|[/{,])\.\.(?:/|$|[},])", val)
                ):
                    deny(
                        f"Search glob/include `{val}` blocked by clean-room policy "
                        "(`deny_outside_repo`)."
                    )

    allow()


if __name__ == "__main__":
    main()
