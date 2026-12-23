#!/bin/sh
# Prepare an ISTA-DASLab or Unsloth Qwen4-35B-A3B GGUF folder for TretiStrata
# with zero weight duplication (~75 MB pack map) and compact q4_0 MTP (-400 MB VRAM).
set -eu

MODEL_DIR="${1:-/models}"
OUT_DIR="${2:-/data/direct}"
LINK_DIR="/data/models"
mkdir -p "$LINK_DIR" "$OUT_DIR"

SHARD1=$(find "$MODEL_DIR" -maxdepth 2 -type f -name '*-00001-of-00002.gguf' | head -1)
if [ -z "$SHARD1" ]; then
  echo "[X] Could not find *-00001-of-00002.gguf under $MODEL_DIR" >&2
  exit 1
fi

SHARD1_BASE=$(basename "$SHARD1")
SHARD2_BASE=$(printf '%s' "$SHARD1_BASE" | sed 's/-00001-of-00002\.gguf$/-00002-of-00002.gguf/')
SHARD2=$(find "$MODEL_DIR" -maxdepth 2 -type f \( -name "$SHARD2_BASE" -o -name '*ngram*.gguf' \) | head -1)
if [ -z "$SHARD2" ]; then
  echo "[X] Could not find shard 2 or *ngram*.gguf under $MODEL_DIR" >&2
  exit 1
fi

ln -sf "$SHARD1" "$LINK_DIR/$SHARD1_BASE"
ln -sf "$SHARD2" "$LINK_DIR/$SHARD2_BASE"
echo "[TretiStrata] Linked $SHARD1_BASE and $SHARD2_BASE -> $SHARD2"

if [ ! -f "$OUT_DIR/pack/native_experts.txt" ]; then
  echo "[TretiStrata] Building zero-copy direct pack map in $OUT_DIR ..."
  python3 /opt/tretistrata/terminal/tools/qwen4_direct.py \
    --gguf "$LINK_DIR/$SHARD1_BASE" \
    --out "$OUT_DIR"
fi

if [ ! -f "$OUT_DIR/mtp-q4/dense.bin" ]; then
  echo "[TretiStrata] Building VRAM-lean q4_0 MTP runtime (-400 MB VRAM) in $OUT_DIR/mtp-q4 ..."
  mkdir -p "$OUT_DIR/mtp-q4"
  python3 /opt/tretistrata/terminal/tools/qwen4_mtp_rt.py \
    --gguf "$LINK_DIR/$SHARD1_BASE" \
    --out "$OUT_DIR/mtp-q4" \
    --experts q4_0
  cp /opt/tretistrata/terminal/data/draft_vocab.bin "$OUT_DIR/mtp-q4/draft_vocab.bin"
fi

echo "[TretiStrata] Ready: pack=$OUT_DIR/pack mtp_q4=$OUT_DIR/mtp-q4 native=$LINK_DIR/$SHARD1_BASE ple=$LINK_DIR/$SHARD2_BASE"
