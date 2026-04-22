#!/bin/bash
# CLIP-STRAP launcher
# Usage: ./run.sh

# Load API keys from environment. Copy .env.example to .env and fill it in,
# or export the vars in your shell profile.
if [ -f .env ]; then
  set -a
  . ./.env
  set +a
fi

if [ -z "$GEMINI_API_KEY" ]; then
  echo "Set GEMINI_API_KEY first (.env or export)."
  exit 1
fi

if [ -z "$ANTHROPIC_API_KEY" ]; then
  echo "Set ANTHROPIC_API_KEY first (.env or export)."
  exit 1
fi

cd "$(dirname "$0")"
node clip-strap.mjs
