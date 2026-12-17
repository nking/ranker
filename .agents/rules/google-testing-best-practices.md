---
trigger: model_decision
description: "Apply whenever writing, editing, or reviewing unit tests, integration tests, or synthetic test fixtures in Rust or Python."
---

# Fundamental Google Testing Best Practices

Derived from *Software Engineering at Google* (Ch. 12: Unit Testing) and Google's *Testing on the Toilet*. Every test added or modified in this repository MUST adhere to these principles:

1. **Test Behaviors, Not Implementation Details (Public APIs / No Change-Detector Tests):**
   - Drive tests through public or module-boundary APIs and assert on observable outputs, returned values, persisted artifacts (JSON/Parquet/PNG), or state transitions.
   - Never write brittle "change-detector" tests that lock in private helper call order or internal data layout when refactoring would preserve behavior.
2. **DAMP, Not DRY (Complete and Concise):**
   - Favor *Descriptive And Meaningful Phrases* over aggressive deduplication.
   - **Complete:** A reader should understand *why* the test passes or fails by reading the test body alone—inline the exact inputs and expected values that matter to the assertion.
   - **Concise:** Omit irrelevant boilerplate; use small fixture builders only for background fields the test does not care about, and explicitly override fields the test asserts on.
3. **One Behavior Per Test (Clear Arrange–Act–Assert):**
   - Structure each test with a single logical Arrange (Given), Act (When), and Assert (Then) flow covering one distinct behavior or edge case.
   - When a test fails, its name and assertion should immediately pinpoint the single broken requirement without stepping through a debugger.
4. **Small, Hermetic, and Deterministic (Zero Flakiness):**
   - Unit tests MUST be fast (< 2s total), self-contained, and 100% deterministic across runs and machines.
   - Never depend on wall-clock time, OS randomness (`rand::thread_rng`), network sockets, live TFS/Triton servers, external dataset paths, or shared global mutable state; use fixed seeds, `tempfile::tempdir()`, and deterministic sorting.
5. **Prefer Real Implementations Over Mocks (Strict Test-Double Hierarchy):**
   - Follow **Real implementation > Fake > Stub > Mock**.
   - Prefer pure in-memory domain objects and lightweight fakes (e.g., synthetic `OfflineEvalContext` DataFrames) over mocks; only mock at true external I/O boundaries when no fast fake exists, and avoid verifying mock call counts unless interaction itself is the contract.
6. **No Logic in Tests:**
   - Avoid loops, conditionals, or re-implementing production formulas inside test assertions (a bug mirrored in both production and test code goes undetected).
   - Assert against hand-verified closed-form constants (e.g., exact analytical EMD, Gini, NDCG, uniformity) or metamorphic properties (row-order invariance, scale invariance, rank-promotion monotonicity).
7. **Behavior-Driven Naming & Actionable Failure Diagnostics:**
   - Name tests clearly for the scenario and expected outcome (e.g., `test_<subject>_<condition>_<expected_result>`).
   - Include concrete diagnostic messages in assertions (`expected X, got Y` with context) so CI/CLI output explains the failure on first glance.
8. **Assert State & Consumer Contracts:**
   - When producing files consumed downstream (e.g., Parquet tables or JSON reports), read the artifact back from disk and assert schema columns, null-masking semantics, and key invariants rather than checking only in-memory intermediates.
