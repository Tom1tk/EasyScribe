#!/usr/bin/env bash
# Test an installed package: the selftest with an empty data folder, then a
# real window. Saves a picture of the screen as shots/NAME.png.
#
#   scripts/test-package.sh NAME PROGRAM
set -euo pipefail
name=$1
program=$2
EASYSCRIBE_DATA_DIR=$(mktemp -d)
export EASYSCRIBE_DATA_DIR

"$program" --selftest

rm -rf "${EASYSCRIBE_DATA_DIR:?}"/*
if [ "$(uname -s)" = Linux ]; then
  Xvfb :99 -screen 0 1280x900x24 &
  screen=$!
  export DISPLAY=:99
  sleep 2
fi
"$program" >"shots/$name.log" 2>&1 &
app=$!
opened=no
for _ in $(seq 60); do
  if grep -rq "startup: first window after" "$EASYSCRIBE_DATA_DIR/logs" 2>/dev/null; then
    opened=yes
    break
  fi
  sleep 1
done
sleep 5
if [ "$(uname -s)" = Linux ]; then
  import -window root "shots/$name.png" || true
else
  screencapture -x "shots/$name.png" || true
fi
running=yes
kill -0 "$app" 2>/dev/null || running=no
kill "$app" ${screen:-} 2>/dev/null || true
cat "shots/$name.log"
cat "$EASYSCRIBE_DATA_DIR"/logs/*.log 2>/dev/null || true
echo "$name: window opened: $opened; still running after 5 s: $running"
[ $opened = yes ] && [ $running = yes ]
