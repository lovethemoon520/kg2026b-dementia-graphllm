#!/usr/bin/env bash
# Create the GitHub repo and push. Requires GitHub auth (gh CLI or SSH/HTTPS credential).
# Usage: bash push.sh [repo-name]   (default: kg2026b-dementia-graphllm)
set -e
REPO="${1:-kg2026b-dementia-graphllm}"
USER="lovethemoon520"

if command -v gh >/dev/null 2>&1; then
  gh repo create "$REPO" --public --source=. --remote=origin --push
else
  echo "gh CLI not found. Create the repo at https://github.com/new named '$REPO' (public), then run:"
  echo "  git remote add origin git@github.com:$USER/$REPO.git   # or https"
  echo "  git push -u origin main"
fi
