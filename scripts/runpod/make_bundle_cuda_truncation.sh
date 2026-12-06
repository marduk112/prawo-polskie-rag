#!/bin/bash
# Krok 152: paczka dla cuda_truncation.sh (test chat_cuda.py po Kroku 150: --max-tokens i ostrzeżenie o ucięciu, indeks kadry_i_place).
# Użycie: bash scripts/runpod/make_bundle_cuda_truncation.sh <wyjście.tgz>
set -e
cd "$(dirname "$0")/../.."
OUT=${1:?wyjście.tgz}
STAGE=$(mktemp -d)
mkdir -p "$STAGE/data/processed"
cp -R scripts "$STAGE/"; rm -rf "$STAGE"/scripts/__pycache__
cp requirements-common.txt requirements-cuda.txt "$STAGE/"
cp data/*.json "$STAGE/data/"
cp data/processed/rag_index_kadry_i_place.npy data/processed/rag_index_kadry_i_place_meta.json "$STAGE/data/processed/"
tar czf "$OUT" -C "$STAGE" .
rm -rf "$STAGE"; ls -la "$OUT"
