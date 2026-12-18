# Project Engineering Constitution

This repository uses Google Antigravity's **custom agents + shared rules/skills** architecture:
- Strictly cross-cutting, repo-wide standards live in `.agents/rules/*.md` (and `.agents/skills/*/SKILL.md` only once reused by 2+ independent agents).
- Task-specific agents (with scoped write boundaries, tools, and private `rules/` & `skills/`) live in `.agents/agents/<agent-name>/`. Select an agent via `/agents` or delegate to it as a subagent.
- Mechanical clean-room read/shell enforcement lives in `.agents/hooks.json` (backed by `.agents/clean_room_policy.json`).

## Core Architecture Paradigms (Repo-Wide)
1. **Ports & Adapters (Decoupled Pure Core):**
   - Strictly separate live I/O and network adapters (`Orchestrator`, TFS/Triton gRPC clients, filesystem/DB harnesses) from pure offline domain computation (metrics, statistical aggregations, geometry, plotting).
   - Design pure-data abstractions so offline logic is directly testable on in-memory DataFrames and slices with zero live servers.
2. **Single-Pass Execution & Allocation Discipline:**
   - Avoid redundant RPCs or forward passes; cache stage outputs and reuse them across downstream consumers.
   - Snapshot large read-only buffers (e.g., movie embedding catalogs) once per run and share by reference (`&[f32]` / `Arc<Vec<f32>>`) rather than cloning per metric or per loop iteration.
   - Hoist large reusable scratch buffers outside hot inner loops.
3. **Determinism by Construction:**
   - All tie-breaks, subsampling, random baselines, and floating-point reductions MUST be bit-reproducible across runs (sort entity IDs before stepping/accumulating, accumulate vector centroids in `f64`, use fixed-seed deterministic hashing/PRNG instead of OS entropy).
4. **Design by Contract (DbC):**
   - Enforce runtime preconditions and postconditions: finiteness, mathematical range bounds (`[0, 1]`, `[0, 2]`, `[0, 4]`), Lorenz monotonicity, key uniqueness in lookup/tier tables, stage cutoff compatibility, and join-cardinality preservation (`left_join` must never multiply row counts).
5. **Google Testing Best Practices:**
   - All unit and integration tests MUST follow `.agents/rules/google-testing-best-practices.md` (test behaviors over implementation details, DAMP over DRY, one behavior per test, hermetic/deterministic small tests, prefer real/fake over mocks, no logic in tests).
6. **Small, Cohesive Method Scope:**
   - Keep functions focused on a single cohesive responsibility (roughly ~30–80 lines as a soft guideline, not a rigid line cap).
   - Decompose along natural boundaries—separating I/O & RPC orchestration, pure domain/math computation, and serialization/plotting—so each unit is easy to read, unit-test, and patch incrementally.
   - Avoid both monolithic multi-concern functions and trivial one-line wrapper chains that obscure logic or encourage change-detector tests.
7. **Document Fundamental Methods (Post-Audit Pass):**
   - Document module-boundary / public functions, pure domain/metric calculators, and non-trivial structs/classes with concise doc comments (`///` rustdoc, docstrings, etc.) covering: (a) what mathematical/domain quantity is computed, (b) preconditions & edge-case behavior (empty inputs, null-masking, tie-breaking, statistical conventions), and (c) output schema/units.
   - Skip self-explanatory private glue helpers.
   - Re-run the component's verification suite afterward so a stray comment edit can never break compilation or tests.