#!/usr/bin/env bash
set -euo pipefail

python_path="${1:?Usage: bash sea/install-inkling.sh /path/to/venv/bin/python}"
sea_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
"$python_path" -m pip install -r "$sea_dir/requirements-inkling.txt"
# Unsloth's current package metadata still caps Transformers below Inkling support.
"$python_path" -m pip install 'transformers==5.24.0'
