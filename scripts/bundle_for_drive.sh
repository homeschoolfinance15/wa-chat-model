#!/usr/bin/env bash
# Bundle everything Colab needs into dist/wa-chat-model/, ready to upload to MyDrive/wa-chat-model.
#   scripts/bundle_for_drive.sh [path/to/WhatsApp.zip]
# Includes the code, config, notebooks, speakers.yaml (if present), any parsed data, and the export zip.
# dist/ is git-ignored: it contains private chat data.
set -euo pipefail
cd "$(dirname "$0")/.."
ZIP="${1:-$HOME/Downloads/WhatsApp.zip}"
OUT=dist/wa-chat-model
rm -rf "$OUT" && mkdir -p "$OUT"
cp -r src notebooks app.py config.yaml requirements.txt README.md speakers.example.yaml "$OUT"/
[ -f speakers.yaml ] && cp speakers.yaml "$OUT"/
if [ -d data/interim ] || [ -d data/processed ]; then
  mkdir -p "$OUT/data"
  for d in interim processed; do [ -d "data/$d" ] && cp -r "data/$d" "$OUT/data/"; done
fi
if [ -f "$ZIP" ]; then cp "$ZIP" "$OUT/WhatsApp.zip"; else echo "note: $ZIP not found; upload WhatsApp.zip to Drive yourself"; fi
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
echo "-> $OUT  ($(du -sh "$OUT" | cut -f1)). Upload this folder to My Drive so it lives at MyDrive/wa-chat-model."
