#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
uv pip install 'timestral @ git+https://github.com/mistralai/timestral.git'
exec uv run tfa live timestral-28m \
  --source 'https://kalshi.com/markets/kxpresnomd/democratic-primary-winner/kxpresnomd-28' \
  --target 'Jon Ossoff' \
  --interval 60 \
  --horizon 12
