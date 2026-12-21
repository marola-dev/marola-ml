#!/usr/bin/env bash
set -euo pipefail

python_path="${1:?Usage: bash sea/install-muse-glimmer.sh /path/to/venv/bin/python}"
"$python_path" -m pip install 'unsloth==2026.12.14' 'transformers==5.15.0'
# Pin the source builds used by Unsloth's Muse Glimmer 1.5 training recipe.
"$python_path" -m pip install --no-deps --force-reinstall \
    'unsloth_zoo @ https://codeload.github.com/unslothai/unsloth-zoo/tar.gz/7753bffee9f853845a06b30fc1b99a635d2d6511' \
    'unsloth @ https://codeload.github.com/unslothai/unsloth/tar.gz/2518ec71be649966d141772d5cc790c6df777fe0'
