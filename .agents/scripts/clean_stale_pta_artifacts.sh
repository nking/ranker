#!/usr/bin/env bash
set -euo pipefail

# Safely removes stale compiled Cargo artifacts for `post_training_analysis`
# that do NOT belong to `post_training_analysis_by_agent` or `compare_post_training_analysis`.
# Keeps the rest of target/ warm so incremental Cargo builds remain fast.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

TARGET_DIRS=(
    "$REPO_ROOT/inference_src/main/rust/target"
    "$REPO_ROOT/inference_src/target"
    "$REPO_ROOT/target"
)

REMOVED=0
for tdir in "${TARGET_DIRS[@]}"; do
    [ -d "$tdir" ] || continue
    while IFS= read -r -d '' entry; do
        base="$(basename "$entry")"
        # Never touch *_by_agent* or compare_post_training_analysis*
        case "$base" in
            *post_training_analysis_by_agent*|*compare_post_training_analysis*)
                continue
                ;;
            post_training_analysis|post_training_analysis-*|post_training_analysis.*)
                rm -rf -- "$entry"
                REMOVED=$((REMOVED + 1))
                ;;
        esac
    done < <(find "$tdir" -maxdepth 4 \( -name 'post_training_analysis' -o -name 'post_training_analysis-*' -o -name 'post_training_analysis.*' \) -print0 2>/dev/null)
done

if [ "$REMOVED" -gt 0 ]; then
    echo "[clean_stale_pta_artifacts] Removed $REMOVED stale post_training_analysis artifact(s) from target/."
fi
