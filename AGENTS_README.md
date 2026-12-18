# Antigravity Multi-Agent Infrastructure

Google Antigravity workspace configuration for modular, task-scoped engineering agents across the `ranker` repository (starting with `pta-builder` for clean-room generation, testing, and auditing of `inference_src/test/rust/test/post_training_analysis_by_agent.rs`).

The project is meant to start with a stub and implement the remaining structure.
To run it from scratch, see the Quick Start instructions below.

## Architecture & Evolution ("Rule of Two")
- **`AGENTS.md`:** Universal repo-wide invariants shared by every agent (Ports & Adapters, determinism, DbC, Google testing bar).
- **`.agents/rules/` (Global Shared):** Strictly cross-cutting standards shared across multiple components (e.g., Google testing rules, generic Rust/Polars/Plotters constraints). Never place single-task contracts here.
- **`.agents/agents/test-auditor/` (Generic Role Agent):** Reusable read-only adversarial code & test reviewer bound only to `google-testing-best-practices.md`; caller agents pass their task-specific rules/contracts in the delegation prompt.
- **`.agents/agents/<task>-builder/` (Self-Contained Task Agents):** Each component or task owns its own `agent.md`, private `rules/`, and private `skills/`, paired with a blueprint under `antigravity_prompts/`.
- **Adding a New Task (`write_component_b`):** Create `.agents/agents/component-b-builder/` and `antigravity_prompts/component_b.md` with zero changes to global `.agents/rules/` and zero bleed-over from `pta-builder`. Promote a private rule or skill up to global `.agents/rules/` or `.agents/skills/` only when a **second** independent agent actually needs it.

## Directory Hierarchy

```text
├── .gitignore                                         # Excludes Cargo target/, outputs, IDE files
├── .geminiignore                                      # Indexing noise reduction (not a security boundary)
├── AGENTS.md                                          # Lean repo-wide engineering constitution
├── antigravity_prompts/
│   └── post_training_analysis.md                      # Blueprint for pta-builder
├── reference/
│   └── retrieval_post_training_analysis.py            # Authoritative Stage-1 Python parity reference
├── .agents/
│   ├── hooks.json                                     # Portable PreToolUse + SessionStart guardrails
│   ├── clean_room_policy.json                         # Repo-relative read/shell deny policy
│   ├── scripts/
│   │   ├── clean_room_guard.py                        # Fail-closed PreToolUse hook (file + shell guards)
│   │   └── clean_stale_pta_artifacts.sh               # Purges stale target/*/deps/post_training_analysis*
│   ├── rules/                                         # SHARED repo-wide rules ONLY (no single-task leaks)
│   │   ├── google-testing-best-practices.md           # Fundamental Google unit testing rules
│   │   └── rust-polars-plotters.md                    # Generic Rust / Polars 0.54 / Tokio / Plotters constraints
│   └── agents/                                        # Custom Agents (mainAgent + subagent symmetry)
│       ├── pta-builder/                               # Self-contained Post-Training Analysis builder
│       │   ├── agent.md                               # Binds shared (//) + private (relative) rules & skills
│       │   ├── rules/                                 # Private PTA-only rules
│       │   │   ├── pta-write-scope.md                 # Strict write-scope, clean-room & idempotent re-run rule
│       │   │   ├── pta-runner-contract.md             # test_analysis entrypoint, PTA_* CLI, banner, plots & S3 guard
│       │   │   ├── comparison-schema-contract.md      # Downstream compare_post_training_analysis schema contract
│       │   │   └── recsys-metrics-math.md             # RecSys metric & hypersphere definitions
│       │   └── skills/                                # Private PTA-only workflows
│       │       ├── cold-start-movies-simulation-recipe/
│       │       │   └── SKILL.md
│       │       ├── cold-start-users-simulation-recipe/
│       │       │   └── SKILL.md
│       │       ├── rust-eval-verification/
│       │       │   ├── SKILL.md
│       │       │   └── scripts/verify_eval_suite.sh   # Stale cleanup + write-scope + entrypoint + cargo tests
│       │       └── python-parity-audit/
│       │           └── SKILL.md
│       └── test-auditor/
│           └── agent.md                               # General read-only adversarial code & test reviewer
└── inference_src/
    └── test/rust/test/
        └── post_training_analysis_by_agent.rs         # Generated target file
```

## Quick Start (`agy` CLI), Dec 2026
0. Copy the stub over the target file (for a fresh from-scratch run):
   ```bash
   cp inference_src/test/rust/test/post_training_analysis_by_agent.rs_stub inference_src/test/rust/test/post_training_analysis_by_agent.rs
   ```
1. Launch `agy --sandbox` from the repository root and sign in to use an AI plan: select **Google OAuth** (not a GCP project).
2. Select model & effort: `/model` -> **Gemini 4 Neon**, `/effort` -> **High**.
3. Switch to the specialized builder agent via `/agents` -> **`pta-builder`**.
4. Submit the blueprint:
   ```text
   Read and execute @antigravity_prompts/post_training_analysis.md in full, running rust-eval-verification after each slice.
   ```
5. To toggle off clean-room exclusions when you are no longer running the blind experiment, set `"enabled": false` in `.agents/clean_room_policy.json`.

## Quick Start with Antigravity IDE, Dec 2026 (Antigravity IDE Version: 2.10.0)
Note: this approach is not recommended above the CLI approach because the agent is not directly selectable.

On the right-hand side of the IDE are the AI settings and prompt UI. Make sure settings are as wanted, then enter in the prompt at the bottom of the panel:

```text
Delegate to the pta-builder subagent (or follow @.agents/agents/pta-builder/agent.md directly) to read and execute @antigravity_prompts/post_training_analysis.md in full, strictly honoring @.agents/agents/pta-builder/rules/pta-write-scope.md and running rust-eval-verification after each slice.
```
