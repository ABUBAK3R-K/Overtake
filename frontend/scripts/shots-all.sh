#!/usr/bin/env bash
# Every view at 1440/1024/390 in both themes (brief §9). Needs the app on :8000.
set -u
export MSYS_NO_PATHCONV=1
q="lap=20&driver=VER"
run() { # path wait-for height widths
  wc=0; case "$1" in */race*) wc=1;; esac
  node scripts/shots.mjs "$1" --wait-call $wc --wait-for "$2" --height "$3" --widths "$4" --extra-wait 1200
}
for w in 1440 1024 390; do
  h=$([ $w = 390 ] && echo 2400 || echo 1500)
  run "/2023_bahrain/race?$q" "The race so far" 900 $w
  run "/2023_bahrain/strategy?$q" "vs best" $h $w
  run "/2023_bahrain/simulation?$q" "with a new seed" $h $w
  run "/2023_bahrain/tyre?$q" "ending at" $h $w
  run "/2023_bahrain/driver?$q" "Positive time lost" $h $w
  run "/2023_bahrain/model?$q" "Every decision point" $h $w
  run "/" "races" $h $w
done
