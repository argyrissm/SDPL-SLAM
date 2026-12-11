#!/bin/bash
# Headless SDPL-SLAM demo: runs example/sdpl_slam on one preprocessed sequence under Xvfb
# and extracts the final camera / object relative pose errors printed by Tracking::GetMetricError.
set -u
SEQ=${SEQ:-/data/kitti_0013}
CONFIG=${CONFIG:-/opt/sdpl/example/kitti.yaml}
OUT=${OUT:-/tmp/sdpl_out}
mkdir -p "$OUT/Results"; cd "$OUT"; rm -f Results/Metrix_error.txt
if [ ! -f "$SEQ/times.txt" ]; then
  echo "[demo] sequence not found at $SEQ (run docker/fetch_data.sh on the host and mount it at /data)"
  echo "[demo] RESULT: FAIL"; exit 1
fi
echo "[demo] sequence: $SEQ  config: $CONFIG"
start=$(date +%s)
xvfb-run -a -s "-screen 0 1920x1080x24" /opt/sdpl/example/sdpl_slam "$CONFIG" "$SEQ" > "$OUT/sdpl.log" 2>&1
rc=$?
end=$(date +%s)
echo "[demo] sdpl_slam exit code $rc, $((end-start)) s, frames processed: $(grep -c '^Processing Frame' "$OUT/sdpl.log")"
echo "[demo] ---- metric errors (relative motion error per frame, t: m, R: deg) ----"
echo "[demo] block 1 = after tracking + local batch BA; block 2 = after full batch optimization (KITTI only)"
grep -E "average error" "$OUT/sdpl.log" || true
if [ $rc -eq 0 ] && grep -q "average error (Camera)" "$OUT/sdpl.log" && grep -q "average error (Over All Objects)" "$OUT/sdpl.log"; then
  echo "[demo] RESULT: PASS"
else
  tail -30 "$OUT/sdpl.log"
  echo "[demo] RESULT: FAIL"; exit 1
fi
