#!/usr/bin/env bash
# Fails if anything tracked (or staged) looks like footage, metadata or a large file.
# Run before every push:  tools/check_clean.sh
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
bad=0
files=$(git ls-files --cached)
while IFS= read -r f; do
  [ -z "$f" ] && continue
  case "$f" in
    docs/img/*) ;;
    video/*|record/*) echo "private folder tracked: $f"; bad=1 ;;
    package.json) ;;
    *.mp4|*.MP4|*.mov|*.MOV|*.m4v|*.mkv|*.webm|*.avi|*.mp3|*.wav|*.m4a|*.aac|*.flac|*.lrv|*.LRV) echo "media file tracked: $f"; bad=1 ;;
    *.json|*.csv|*.jpg|*.jpeg|*.png|*.heic|*.pt|*.task|*.onnx|*.tflite) echo "data/model file tracked: $f"; bad=1 ;;
  esac
  if [ -f "$f" ] && [ "$(wc -c < "$f")" -gt 2000000 ]; then echo "file > 2 MB: $f"; bad=1; fi
done <<< "$files"
if [ $bad -ne 0 ]; then echo "✗ not clean — unstage these (git rm --cached <file>) before pushing"; exit 1; fi
echo "✓ clean: $(echo "$files" | grep -c . || true) tracked files, no media / metadata / large files"
