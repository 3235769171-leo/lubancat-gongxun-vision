#!/bin/sh

app_dir=$(CDPATH='' cd "$(dirname -- "$0")" && pwd) || exit 1
runner="$app_dir/.venv/bin/python"

output=$("$runner" -B "$app_dir/ring_recognize.py" 2>&1)
status=$?
if [ "$status" -ne 0 ] && [ "$status" -ne 130 ]; then
    message=$(printf '%s\n' "$output" | grep '^识别失败' | tail -n 1)
    if [ -z "$message" ]; then
        message=$(printf '%s\n' "$output" | tail -n 6)
    fi
    if [ -n "${DISPLAY:-}" ]; then
        zenity --error --title='圆标识别' --width=440 --no-markup --text="$message"
    else
        printf '%s\n' "$message" >&2
    fi
fi
exit "$status"
