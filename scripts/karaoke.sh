#!/usr/bin/env bash
# usage: scripts/karaoke.sh AUDIO LYRICS [IMAGE]
# writes <audio-name>.json, .ass and .mp4 next to the audio file
# INSTRUMENTAL=1 renders the instrumental (vocals removed) instead of the original mix
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "usage: $0 AUDIO LYRICS [IMAGE]" >&2
  exit 1
fi

for f in "$1" "$2" ${3:+"$3"}; do
  if [ ! -f "$f" ]; then
    echo "no such file: $f" >&2
    exit 1
  fi
done

audio=$(realpath "$1")
lyrics=$(realpath "$2")
image=${3:+$(realpath "$3")}

cd "$(dirname "$0")/.."

checkpoint=${CHECKPOINT:-data/runs/all/last.pt}
song="${audio%.*}.json"
video="${audio%.*}.mp4"

align_args=()
if [ -f "$checkpoint" ]; then
  align_args=(--checkpoint "$checkpoint")
else
  echo "no checkpoint at $checkpoint, aligning with the pretrained model"
fi

render_args=()
if [ -n "$image" ]; then
  render_args+=(--image "$image")
fi
if [ "${INSTRUMENTAL:-0}" = "1" ]; then
  render_args+=(--instrumental)
fi

uv run lyrical ingest "$audio" "$lyrics" -o "$song"
uv run lyrical enrich "$song"
uv run lyrical align "$song" "${align_args[@]}"
uv run lyrical render "$song" -o "$video" "${render_args[@]}"

echo
echo "done: $video"
echo "preview: uv run lyrical preview \"$song\""
