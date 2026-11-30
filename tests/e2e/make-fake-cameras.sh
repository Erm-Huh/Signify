#!/usr/bin/env bash
# Turn the example clips into Chrome fake-camera files (y4m, 640 px wide, 30 fps).
set -euo pipefail
cd "$(dirname "$0")/../.."
FF="${FFMPEG:-$(water_backend/.venv/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')}"
OUT=node_modules/.cache/signify-e2e
mkdir -p "$OUT"
"$FF" -loglevel error -y -i water_backend/examples/hello.mp4 -vf "scale=640:-2,fps=30" -pix_fmt yuv420p "$OUT/hello.y4m"
for f in water_backend/examples/Movie*2.00*.mov; do
  "$FF" -loglevel error -y -i "$f" -vf "scale=640:-2,fps=30" -pix_fmt yuv420p "$OUT/movie.y4m"
done
ls -la "$OUT"
