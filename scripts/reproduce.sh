#!/usr/bin/env bash
# Rerun every simulation and check the output against the committed JSON.
# Takes ~15 min on 4 cores. The committed files are restored afterwards.
set -euo pipefail
cd "$(dirname "$0")/.."

ref=$(mktemp -d)
cp sim/results/*.json level1/results.json "$ref"/

(cd sim && python sim2.py >/dev/null && python sim3.py >/dev/null \
        && python sim3b.py >/dev/null && python exp4.py >/dev/null)
(cd level1 && python xlayer_sim.py . >/dev/null)

status=0
for f in results_v2 results_v3 results_v3_poison_q results_v4; do
    if cmp -s "$ref/$f.json" "sim/results/$f.json"; then echo "ok    $f.json"
    else echo "DIFF  $f.json"; status=1; fi
done
if python scripts/compare_json.py "$ref/results.json" level1/results.json; then echo "ok    level1/results.json (to 1e-12)"
else echo "DIFF  level1/results.json"; status=1; fi

# Put the committed files back either way, so the tree stays clean.
cp "$ref"/results_v*.json sim/results/; cp "$ref/results.json" level1/
# sim2.py also drops two exploratory PNGs into results/; they are not tracked.
rm -f sim/results/*.png
(cd sim && python figs.py)
echo "figures written to sim/figs/"
exit $status
