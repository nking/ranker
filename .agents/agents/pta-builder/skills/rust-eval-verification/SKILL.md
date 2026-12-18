---
name: rust-eval-verification
description: "Purges stale post_training_analysis artifacts, enforces write-scope and deterministic entrypoint contracts, compiles post_training_analysis_by_agent.rs and compare_post_training_analysis.rs, and runs fast synthetic unit tests and fixture contract tests. Use after every vertical slice or refactor."
---

# Rust Evaluation Verification Loop

## Goal
Guarantee clean-room hygiene, write-scope compliance, deterministic production entrypoint compliance (`post_training_analysis::test_analysis`), clean compilation, Google-standard synthetic unit tests, DbC runtime invariants, and downstream comparison-script contract compatibility in seconds without requiring live TFS/Triton servers.

## Instructions
1. Execute `bash .agents/agents/pta-builder/skills/rust-eval-verification/scripts/verify_eval_suite.sh` from the repository root.
   - Step `[1/6]` automatically invokes `.agents/scripts/clean_stale_pta_artifacts.sh` to delete any stale `target/*/deps/post_training_analysis*` artifacts that do not contain `_by_agent`.
   - Step `[2/6]` enforces the fail-closed Git write-scope guard (only `post_training_analysis_by_agent.rs` may be modified).
   - Step `[3/6]` compiles both test targets from the `inference_src/` Cargo workspace root (`-p inference_engine`).
   - Step `[4/6]` verifies that `post_training_analysis::test_analysis` is the sole non-unit test entrypoint and is NOT marked `#[ignore]`.
   - Steps `[5/6]`–`[6/6]` run `unit_tests` and `compare_post_training_analysis::test_test_data`.
2. If the write-scope guard fails, immediately revert any unauthorized modifications outside `inference_src/test/rust/test/post_training_analysis_by_agent.rs`.
3. If the entrypoint contract check or compilation fails, fix `post_training_analysis_by_agent.rs` (ensuring `post_training_analysis::test_analysis` is present, non-ignored, and all synthetic tests live inside `mod unit_tests`) before proceeding.
4. If any unit test or DbC invariant assertion fails, fix the underlying logic—never relax a mathematical or schema invariant to make a test pass.
5. Report exact test pass/fail counts and runtime back to the user.

## Constraints
- NEVER invoke the live `post_training_analysis::test_analysis` test unless the user explicitly confirms that TFS and Triton serving containers are running.
