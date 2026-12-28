#!/bin/sh
# Packages Peel Listen 1 (https://huggingface.co/BananaPeelLabs/peel-listen-1, Apache-2.0) as the
# zip the keyboard imports as a voice input model. usage: package-peel-listen.sh [71mb|46mb] [out dir]
set -e
size=${1:-71mb}
out=${2:-.}
base=https://huggingface.co/BananaPeelLabs/peel-listen-1/resolve/main
work=$(mktemp -d)
dir="$work/peel-listen-1-$size"
mkdir "$dir"
for f in "$size/encoder.int8.onnx" "$size/decoder.int8.onnx" "$size/joiner.int8.onnx" "$size/tokens.txt" \
        bpe.vocab low-memory.cfg LICENSE; do
    curl -fL --retry 3 -o "$dir/$(basename "$f")" "$base/$f"
done
# Stored, not compressed: ONNX weights barely compress
(cd "$work" && zip -q -r -0 "peel-listen-1-$size.zip" "peel-listen-1-$size")
mv "$work/peel-listen-1-$size.zip" "$out/"
rm -rf "$work"
echo "$out/peel-listen-1-$size.zip"
