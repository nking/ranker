# Antigravity Multi-Agent Infrastructure (`post_training_analysis` & Ranker Evaluation)

Google Antigravity workspace configuration for clean-room generation, testing, and auditing of `inference_src/test/rust/test/post_training_analysis_by_agent.rs` (and extensible to future agents across the `ranker` repository).

The project is meant to start with a stub and implement the remaining structure.
To run it from scratch, see the instructions at the bottom of this file.

Overview of antigravity project files:
    AGENTS.md:  
        universal repo-wide invariants shared by every agent (architecture, determinism, DbC, testing bar)
    .agents/agents/*/agent.md
        auto-discovered by antigravity for each session
    .agents/agents/<role>/agent.md
        specialized agent roles.  This is where future agent tasks are defined too.
    .agents/rules/ and .agents/skills/
        are usable by all agents who import them via //-prefixed repo-root paths


## Directory Hierarchy

```text
├── .gitignore                                         # Excludes Cargo target/, outputs, IDE files
├── .geminiignore                                      # Indexing noise reduction (not a security boundary)
├── AGENTS.md                                          # Lean repo-wide engineering constitution
├── antigravity_prompts/
│   └── post_training_analysis.md                      # build post_training_analysis_by_agent.rs (pta)
├── reference/
│   └── retrieval_post_training_analysis.py            # Authoritative Stage-1 Python parity reference
├── .agents/
│   ├── hooks.json                                     # Portable PreToolUse + SessionStart guardrails
│   ├── clean_room_policy.json                         # Repo-relative read/shell deny policy
│   ├── scripts/
│   │   ├── clean_room_guard.py                        # Fail-closed PreToolUse hook (file + shell guards)
│   │   └── clean_stale_pta_artifacts.sh               # Purges stale target/*/deps/post_training_analysis*
│   ├── rules/                                         # SHARED rules (flat directory)
│   │   ├── google-testing-best-practices.md           # Fundamental Google unit testing rules
│   │   ├── rust-polars-plotters.md                    # Rust / Polars 0.54 / Tokio / Plotters constraints
│   │   ├── recsys-metrics-math.md                     # RecSys metric & hypersphere definitions
│   │   └── comparison-schema-contract.md              # Downstream compare_post_training_analysis contract
│   ├── skills/                                        # SHARED reusable workflows
│   │   ├── cold-start-movies-simulation-recipe/
│   │   │   └── SKILL.md
│   │   └── cold-start-users-simulation-recipe/
│   │       └── SKILL.md
│   └── agents/                                        # Custom Agents (mainAgent + subagent symmetry)
│       ├── pta-builder/
│       │   ├── agent.md                               # Binds shared (//) + private (relative) customizations
│       │   ├── rules/
│       │   │   ├── pta-write-scope.md                 # Strict write-scope, clean-room & idempotent re-run rule
│       │   │   └── pta-runner-contract.md             # Deterministic test_analysis entrypoint, PTA_* CLI & banner
│       │   └── skills/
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

## Quick Start (`agy` CLI), Dec 2026:
0. copy the stub over the file to write:
   cp inference_src/test/rust/test/post_training_analysis_by_agent.rs_stub inference_src/test/rust/test/post_training_analysis_by_agent.rs
1. Launch `agy --sandbox` from the repository root and sign in 
    to use an AI plan: select  **Google OAuth** (not a GCP project)
2. Select model & effort: `/model` -> **Gemini 4 Neon**, `/effort` -> **High**.
3. Switch to the specialized builder agent via `/agents` -> **`pta-builder`**.
4. Submit the blueprint:
   ```text
  Read and execute @antigravity_prompts/post_training_analysis.md in full, running rust-eval-verification after each slice.
   ```
5. To toggle off clean-room exclusions when you are no longer running the blind experiment, set `"enabled": false` in `.agents/clean_room_policy.json`.

## Quick Start with Antigravity IDE, Dec 2026, Antigravity IDE Version: 2.10.0
Note: this approach is not recommended above the CLI approach because the agent
is not selectable.

on the right hand side of the IDE are the AI settings and prompt UI.
Make sure settings are as wanted.

In the prompt at the bottom of the panel enter:

Delegate to the pta-builder subagent (or follow @.agents/agents/pta-builder/agent.md directly) to read and execute @antigravity_prompts/post_training_analysis.md in full, strictly honoring @.agents/agents/pta-builder/rules/pta-write-scope.md and running rust-eval-verification after each slice.

