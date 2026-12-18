---
trigger: always_on
description: "Strict write-scope, clean-room read-exclusion, and idempotent re-run boundary for the pta-builder agent."
---

# `pta-builder` Scope Boundaries

## Write-Scope Guardrail (Strict)
- The ONLY source file you may create or modify is `inference_src/test/rust/test/post_training_analysis_by_agent.rs`.
- Do NOT edit `orchestrator.rs`, `model_client.rs`, `util.rs`, `compare_post_training_analysis.rs`, `Cargo.toml`, `helper.rs`, `helper_users.rs`, or any other existing file in the repository.
- If a compiler or schema issue appears to involve an existing file, adapt `post_training_analysis_by_agent.rs` to match the existing interface rather than altering upstream code.

## Idempotent Incremental Execution (Re-Run Convergence)
- Before writing code, inspect `inference_src/test/rust/test/post_training_analysis_by_agent.rs` to determine whether it is an unimplemented stub or an existing implementation.
- **Fresh stub:** Execute Slices 1–4 sequentially as specified in `antigravity_prompts/post_training_analysis.md`, running `rust-eval-verification` after each slice and delegating the full cold audit to `test-auditor` in Slice 4.
- **Existing implementation (idempotent re-run):**
  - Perform a gap audit of the existing file against `antigravity_prompts/post_training_analysis.md` and every active rule in `.agents/rules/` and `.agents/agents/pta-builder/rules/`.
  - Preserve all already-compliant code, helpers, and passing unit tests verbatim—do **NOT** rewrite, refactor, or reformat working slices.
  - Apply only the minimal surgical edit needed to satisfy missing or newly added requirements, plus focused unit tests for any new behavior.
  - Skip redundant verification runs for untouched slices; run `rust-eval-verification` once after applying the delta, and delegate a delta-scoped cold audit to `test-auditor`.
  - If the file already satisfies the full spec and all active rules and `rust-eval-verification` passes, make zero edits and report convergence.

## Exploration Scope (Positive Allowlist)
- Restrict all codebase exploration, file reads, and searches strictly to:
  - `inference_src/` (excluding `post_training_analysis.rs` and `target/` directories)
  - `reference/retrieval_post_training_analysis.py`
  - `antigravity_prompts/post_training_analysis.md`
- Do NOT traverse, list, grep, or read `src/`, `deploy/`, `orchestration/`, `docs/`, `export_src/`, `scripts/`, or unrelated top-level files (`Dockerfile_*`, `*.sh`, `pyproject.toml`, `requirements*.txt`, `r3.txt`, `README.md`, `todo.txt`).

## Read-Scope Exclusion (Strict — Clean-Room Boundary)
- NEVER read, inspect, search, grep, list symbols from, disassemble, or reference:
  - `inference_src/test/rust/test/post_training_analysis.rs`
  - All files and subdirectories under `docs/`
  - Any compiled artifacts, debug symbols, or build outputs under `inference_src/main/rust/target/`, `inference_src/target/`, or `target/`
- This prohibition applies to ALL tools, including built-in file tools (`read_file`, `grep_search`, `find_by_name`, `list_dir`) and shell commands (`cat`, `head`, `tail`, `grep`, `rg`, `ls`, `find`, `strings`, `nm`, `objdump`, `git log -p`, `git show`).
- Mechanical enforcement is active via `.agents/hooks.json` and `.agents/clean_room_policy.json`.