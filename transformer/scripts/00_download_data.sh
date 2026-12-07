#!/bin/bash
# Step 0: download raw data. Idempotent: skips anything already present; FORCE=1 re-downloads.
#   CGMacros v1.0.0   (PhysioNet, open access, CC BY-NC-SA 4.0) -- CSVs only, meal photos skipped
#   GlucoFM-Bench     (Hugging Face glucofmbench/GlucoFM-Bench, CC BY-NC-SA 4.0)
# Usage: bash scripts/00_download_data.sh            (from the project root)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CGM_DIR="$ROOT/data/raw/cgmacros"
GFM_DIR="$ROOT/data/raw/glucofm_bench"
FORCE="${FORCE:-0}"
mkdir -p "$CGM_DIR" "$GFM_DIR"

# ---------- CGMacros ----------
PN=https://physionet.org/files/cgmacros/1.0.0
n_csv=$(ls "$CGM_DIR"/CGMacros/CGMacros-*/CGMacros-*.csv 2>/dev/null | wc -l)
if [[ "$FORCE" != 1 && "$n_csv" -ge 45 && -f "$CGM_DIR/CGMacros/bio.csv" ]]; then
    echo "[cgmacros] already extracted ($n_csv participant CSVs) -- skipping"
else
    cd "$CGM_DIR"
    for f in SHA256SUMS.txt LICENSE.txt DataDictionary_CGMacros-00X.csv DataDictionary_Bio.csv CGMacros_dateshifted365.zip; do
        echo "[cgmacros] downloading $f"
        wget -q --tries=5 --timeout=60 -N "$PN/$f"
    done
    echo "[cgmacros] verifying checksums"
    grep -E "CGMacros_dateshifted365.zip|DataDictionary_(CGMacros-00X|Bio).csv" SHA256SUMS.txt | sha256sum -c -
    echo "[cgmacros] extracting CSVs (skipping photos)"
    unzip -q -o CGMacros_dateshifted365.zip '*.csv'
    rm -f CGMacros_dateshifted365.zip          # 657 MB, mostly photos; home quota is 80 GB
    n_csv=$(ls CGMacros/CGMacros-*/CGMacros-*.csv | wc -l)
    [[ "$n_csv" -ge 45 ]] || { echo "ERROR: expected 45 participant CSVs, found $n_csv"; exit 1; }
    echo "[cgmacros] done: $n_csv participant CSVs"
fi

# ---------- GlucoFM-Bench ----------
HF=https://huggingface.co/datasets/glucofmbench/GlucoFM-Bench
cd "$GFM_DIR"
for s in train test; do
    if [[ "$FORCE" != 1 && -s "$s.parquet" ]]; then
        echo "[glucofm] $s.parquet present -- skipping"
    else
        echo "[glucofm] downloading $s.parquet"
        wget -q --tries=5 --timeout=60 -O "$s.parquet.part" "$HF/resolve/main/data/$s-00000-of-00001.parquet"
        mv "$s.parquet.part" "$s.parquet"
    fi
done
[[ "$FORCE" != 1 && -s README.md ]] || wget -q -O README.md "$HF/raw/main/README.md"

echo "== raw data =="
du -sh "$CGM_DIR" "$GFM_DIR"
