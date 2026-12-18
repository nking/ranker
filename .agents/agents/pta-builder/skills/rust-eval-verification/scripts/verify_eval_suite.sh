#!/usr/bin/env bash
set -euo pipefail

TARGET_FILE="inference_src/test/rust/test/post_training_analysis_by_agent.rs"

echo "=== [1/6] Purging stale non-_by_agent post_training_analysis artifacts ==="
if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "ERROR: Not inside a git worktree; failing closed instead of skipping write-scope check."
    exit 1
fi

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

if [ -x "$REPO_ROOT/.agents/scripts/clean_stale_pta_artifacts.sh" ]; then
    bash "$REPO_ROOT/.agents/scripts/clean_stale_pta_artifacts.sh"
fi

echo "=== [2/6] Checking strict write-scope guardrail ==="
# Fail if ANY tracked, staged, renamed, or untracked file anywhere in the repo
# other than TARGET_FILE was created or modified.
UNAUTHORIZED=$(git status --porcelain -uall \
    | cut -c4- \
    | grep -v -Fx "$TARGET_FILE" || true)

if [ -n "$UNAUTHORIZED" ]; then
    echo "ERROR: Unauthorized edits detected outside $TARGET_FILE:"
    echo "$UNAUTHORIZED"
    exit 1
fi
echo "Write-scope check passed (only $TARGET_FILE modified in repo)."

cd "$REPO_ROOT/inference_src"

echo "=== [3/6] Checking test target compilation ==="
cargo test -p inference_engine --no-run --test post_training_analysis_by_agent --test compare_post_training_analysis

echo "=== [4/6] Verifying deterministic non-ignored production entrypoint ==="
TEST_LIST="$(cargo test -p inference_engine --test post_training_analysis_by_agent -- --list)"
IGNORED_LIST="$(cargo test -p inference_engine --test post_training_analysis_by_agent -- --list --ignored)"

NON_UNIT_TESTS="$(printf '%s\n' "$TEST_LIST" | grep ': test$' | grep -v '::unit_tests::' || true)"
if [ "$NON_UNIT_TESTS" != "post_training_analysis::test_analysis: test" ]; then
    echo "ERROR: Expected sole non-unit test 'post_training_analysis::test_analysis: test', found:" >&2
    printf '%s\n' "$NON_UNIT_TESTS" >&2
    exit 1
fi

if printf '%s\n' "$IGNORED_LIST" | grep -qx 'post_training_analysis::test_analysis: test'; then
    echo "ERROR: post_training_analysis::test_analysis must NOT be marked #[ignore]." >&2
    exit 1
fi
echo "Entrypoint contract check passed (sole non-ignored entrypoint: post_training_analysis::test_analysis)."

echo "=== [5/6] Running fast synthetic unit tests ==="
cargo test -p inference_engine --test post_training_analysis_by_agent unit_tests -- --nocapture

echo "=== [6/6] Running comparison fixture contract test ==="
cargo test -p inference_engine --test compare_post_training_analysis test_test_data -- --nocapture
