#!/bin/bash
# Instantiate scPlantLLM with its released weights (reviewer item docs/review/scfm-baselines).
#
#   model/weights/scPlantLLM/repo/                  upstream code at a pinned commit (not copied into this repo)
#   model/weights/scPlantLLM/scPlantLLM_model.pth   released weights (Git LFS object of that commit), sha256 checked
#   model/weights/scPlantLLM/source.json            where both came from
#
# Then checks that the model builds and that the checkpoint loads into it (CPU).
# Idempotent: an existing clone or checkpoint is verified, not downloaded again.
# model/weights/ is git-ignored. Upstream licence: CC BY-NC 4.0.
#
# Usage (any cwd):  bash model/baselines/setup_scplantllm.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

REPO_URL="https://github.com/compbioNJU/scPlantLLM"
COMMIT="0bc369cf519b37c5c116f425e4e2fa7f769c8528"
WEIGHTS_SHA256="baa24dc1e686b94aa08e7e7b08df17e1bb53e479416acf7f50cd032b0fabf416"
WEIGHTS_FILE="model_params/scPlantLLM_model.pth"

DEST="${SCPLANTLLM_DIR:-model/weights/scPlantLLM}"
mkdir -p "$DEST"

# ---- upstream code ----
if [ -d "$DEST/repo/.git" ]; then
    FOUND=$(git -C "$DEST/repo" rev-parse HEAD)
    if [ "$FOUND" != "$COMMIT" ]; then
        echo "$DEST/repo is at $FOUND, expected $COMMIT: remove it and run again." >&2
        exit 1
    fi
    echo "Upstream code already at $COMMIT"
else
    # Git LFS objects (the weights) are fetched below, not by git.
    export GIT_LFS_SKIP_SMUDGE=1
    git init -q "$DEST/repo"
    git -C "$DEST/repo" remote add origin "$REPO_URL"
    git -C "$DEST/repo" fetch -q --depth 1 origin "$COMMIT"
    git -C "$DEST/repo" -c advice.detachedHead=false checkout -q FETCH_HEAD
    echo "Cloned $REPO_URL at $COMMIT"
fi

# ---- weights ----
if [ ! -e "$DEST/scPlantLLM_model.pth" ]; then
    curl -fL --retry 3 -o "$DEST/scPlantLLM_model.pth.part" \
        "https://media.githubusercontent.com/media/compbioNJU/scPlantLLM/$COMMIT/$WEIGHTS_FILE"
    mv "$DEST/scPlantLLM_model.pth.part" "$DEST/scPlantLLM_model.pth"
fi
echo "$WEIGHTS_SHA256  $DEST/scPlantLLM_model.pth" | sha256sum -c -

cat > "$DEST/source.json" <<JSON
{
  "model": "scPlantLLM",
  "repo": "$REPO_URL",
  "commit": "$COMMIT",
  "weights_file": "$WEIGHTS_FILE",
  "weights_sha256": "$WEIGHTS_SHA256",
  "license": "CC BY-NC 4.0"
}
JSON

# ---- the model builds and the checkpoint loads ----
CUDA_VISIBLE_DEVICES=-1 python -c "
from model.baselines.scplantllm import load_scplantllm
model, vocab = load_scplantllm('$DEST/scPlantLLM_model.pth')
print('scPlantLLM ready:', sum(p.numel() for p in model.parameters()), 'parameters,', len(vocab), 'vocabulary entries')
"
