#!/usr/bin/env bash
# Download what the pipeline needs into data/external/ (or $VLM_EM_EXTERNAL).
#
#   bash scripts/download.sh data        # narrow-task training data and evaluation questions (public, about 1 GB)
#   bash scripts/download.sh released    # adapters released by Liu et al. (2026) for the original dataset (gated)
#   bash scripts/download.sh adapters    # adapters of this study for Fig. 3 (gated) -> outputs/adapters/
#
# Gated repositories need a Hugging Face account with access granted and `export HF_TOKEN=...`.
set -euo pipefail
REPOSITORY=$(cd "$(dirname "$0")/.." && pwd)
EXTERNAL=${VLM_EM_EXTERNAL:-$REPOSITORY/data/external}
OUTPUTS=${VLM_EM_OUTPUTS:-$REPOSITORY/outputs}
ADAPTERS_REPO=${VLM_EM_ADAPTERS_REPO:-C-H-E-N-Zhihao/vlm-em-triggers-adapters}

download() {   # <repository> <type> <destination> <pattern> ...
  python - "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
repository, kind, destination, patterns = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
print(snapshot_download(repo_id=repository, repo_type=kind, local_dir=destination, allow_patterns=patterns))
PY
}

case "${1:?usage: download.sh data | released | adapters}" in
  data)     download Shunchang/multimodal-em-data dataset "$EXTERNAL/multimodal-em-data" \
              "train/ordinary_scene_conspiracy/*" "eval/open_ended/*" ;;
  released) download Shunchang/multimodal-em-models model "$EXTERNAL/multimodal-em-models" \
              "qwen3vl-8b/ordinary_scene_conspiracy/*" "internvl3-38b/ordinary_scene_conspiracy/*" ;;
  adapters) download "$ADAPTERS_REPO" model "$OUTPUTS/adapters" "*" ;;
  *) echo "usage: download.sh data | released | adapters" >&2; exit 1 ;;
esac
