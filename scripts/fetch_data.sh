#!/usr/bin/env bash
# Fetch the authors' public data at the commits used for this reproduction.
set -euo pipefail
cd "$(dirname "$0")/../data/raw"

fetch() {  # name url commit
  if [ ! -d "$1" ]; then git clone --quiet "$2" "$1"; fi
  git -C "$1" fetch --quiet origin "$3" 2>/dev/null || true
  git -C "$1" checkout --quiet "$3"
  echo "$1 at $(git -C "$1" rev-parse --short HEAD)"
}

fetch chachar2026 https://github.com/Mihir2728/Drug-Gene-SE-NM-Manuscript.git 15a6dd9a59487c60daf0771efc278c62a704fb46
fetch vkr2024     https://github.com/YezhaoZhong/VKR.git                       3be90c214fd25fcb95d67285478fec73b4dd4490
