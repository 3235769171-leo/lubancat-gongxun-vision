#!/usr/bin/env bash
set -euo pipefail
scanner_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec /usr/bin/python3 "$scanner_dir/scanner.py" "$@"
