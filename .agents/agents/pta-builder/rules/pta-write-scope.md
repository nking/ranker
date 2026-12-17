---
trigger: always_on
description: "Strict write-scope and clean-room read-exclusion boundary for the pta-builder agent."
---

# `pta-builder` Scope Boundaries

## Write-Scope Guardrail (Strict)
- The ONLY source file you may create or modify is `inference_src/test/rust/test/post_training_analysis_by_agent.rs`.
- Do NOT edit `orchestrator.rs`, `model_client.rs`, `util.rs`, `compare_post_training_analysis.rs`, `Cargo.toml`, `helper.rs`, `helper_users.rs`, or any other existing file in the repository.
- If a compiler or schema issue appears to involve an existing file, adapt `post_training_analysis_by_agent.rs` to match the existing interface rather than altering upstream code.

## Read-Scope Exclusion (Strict — Clean-Room Boundary)
- NEVER read, inspect, search, grep, list symbols from, disassemble, or reference:
  - `inference_src/test/rust/test/post_training_analysis.rs`
  - Any compiled artifacts, debug symbols, or build outputs under `inference_src/main/rust/target/` or `inference_src/target/`
- This prohibition applies to ALL tools, including built-in file tools (`read_file`, `grep_search`, `find_by_name`) and shell commands (`cat`, `head`, `tail`, `grep`, `rg`, `strings`, `nm`, `objdump`, `git log -p`, `git show`).
- Mechanical enforcement is active via `.agents/hooks.json` and `.agents/clean_room_policy.json`.
