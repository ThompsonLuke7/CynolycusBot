#!/usr/bin/env bash
# context-block@3 adoption (user OK 2026-12-15): block -> 1h matrix -> checks -> kit in staging -> swap -> coverage.
#
#   setsid nohup bash research/sector_identity_2026-12-15/04_adopt_v3.sh >> research/sector_identity_2026-12-15/logs/04_adopt.log 2>&1 &
#
# Resumable: a stage whose output exists is skipped. Heavy stages wait for free memory (19 GB box; other sessions'
# research jobs can hold 11 GB) and none starts after 07:00 ET (no swapping into the open). The kit is exported to a
# staging folder and swapped in only when no process has a file open in the live kit and no swing research job runs
# (they read its bundles and check its config hashes). Old matrix and kit are moved to archive folders, never deleted.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=.
PY=.venv/bin/python
R=research/sector_identity_2026-12-15
L=$R/logs
O=$R/out
CB=Data/research/context_block
M=strategies/momentum_expansion/data
MX=$M/training_export_1h_clock
KIT=Data/retrain_kit/cynolycus_retrain
STAGE=Data/retrain_kit/cynolycus_retrain_ctx3_staging
ARCH_KIT=Data/retrain_kit/_archive/cynolycus_retrain_ctx2_20261215
ARCH_MX=$M/training_export_1h_clock_v2_ctx2_20261214
mkdir -p "$L" "$O"

step() { echo "$(date '+%F %T') $*"; }
deadline=$(date -d "07:00" +%s)
[ "$(date +%s)" -ge "$deadline" ] && deadline=$(date -d "tomorrow 07:00" +%s)
wait_mem() {   # $1 GB of MemAvailable before a heavy stage
  while :; do
    avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
    [ "$avail" -ge "$1" ] && return 0
    if [ "$(date +%s)" -ge "$deadline" ]; then step "STOP: ${avail} GB free < $1 GB at the 07:00 deadline"; exit 3; fi
    sleep 60
  done
}
mx_version() { $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['version'])" "$1/manifest.json" 2>/dev/null || echo none; }

# 1. block @3 (new files beside @2)
if [ ! -f "$CB/context_block_v3_manifest.json" ]; then
  wait_mem 5
  step "block: building context-block@3"
  nice /usr/bin/time -v $PY -m signals.group_state.feature_block > "$L/04_block_v3.log" 2>&1
fi
# 2. @3 block == the reviewed candidate (same code path, margin column dropped): no column may change at all
step "block: compare with the candidate"
$PY $R/04_compare_parts.py "$CB/candidate_identity_sectors/context_block_v2_stock.parquet" "$CB/context_block_v3_stock.parquet" \
  --key sec_id session --allowed __none__ --out "$O/compare_block_stock.json"
$PY $R/04_compare_parts.py "$CB/candidate_identity_sectors/context_block_v2_market.parquet" "$CB/context_block_v3_market.parquet" \
  --key session --allowed __none__ --out "$O/compare_block_market.json"

# 3-5. 1h matrix @3 -> compare with @2 -> swap (the @2 folder is archived)
if [ "$(mx_version "$MX")" != "momentum-htf-1h@3" ]; then
  if [ "$(mx_version "${MX}_v3")" != "momentum-htf-1h@3" ]; then
    wait_mem 13
    step "matrix: building momentum-htf-1h@3"
    nice /usr/bin/time -v $PY -m strategies.momentum_expansion.ablation.build_1h_clock --stage matrix \
      --export-dir "${MX}_v3" > "$L/04_matrix_v3.log" 2>&1
  fi
  step "matrix: compare with @2"
  $PY $R/04_compare_parts.py "$MX" "${MX}_v3" --glob 'matrix_*.parquet' --key timestamp entity --out "$O/compare_matrix.json"
  $PY $R/04_compare_parts.py "$MX/closes.parquet" "${MX}_v3/closes.parquet" --key entity session --allowed __none__ \
    --out "$O/compare_matrix_closes.json"
  [ -e "$ARCH_MX" ] && { step "STOP: $ARCH_MX exists"; exit 4; }
  mv "$MX" "$ARCH_MX"
  mv "${MX}_v3" "$MX"
  step "matrix: swapped (@2 kept at $ARCH_MX)"
fi

# 6. kit: every unit re-exported into staging (the live kit's manifest history is carried over)
if [ ! -f "$O/kit_staged.json" ]; then
  wait_mem 8
  rm -rf "$STAGE"
  mkdir -p "$STAGE"
  cp "$KIT/kit_manifest.json" "$STAGE/kit_manifest.json"
  step "kit: exporting all units to staging"
  nice $PY -m strategies.model_training.retrain.kit --out "$STAGE" --reexport --note \
    "context-block@3 (user 2026-12-15, checklist #51): identity sectors (SEC SIC as of each filing) replace the monthly correlation pick in every arm X; ctx_sector_margin dropped. spy@8, swing30@4, momentum-htf-1h-retrain@3 (matrix @3), meta@7, spy-levels@2 (prereg amendment). Base features unchanged." \
    > "$L/04_kit_v3.log" 2>&1
  cp "$STAGE/kit_manifest.json" "$O/kit_staged.json"
fi
# 7. bundles vs the ones they replace: only ctx_* may change, only ctx_sector_margin may go
OLDB=$KIT/bundles; [ -f "$O/kit_swapped.txt" ] && OLDB=$ARCH_KIT/bundles
NEWB=$STAGE/bundles; [ -f "$O/kit_swapped.txt" ] && NEWB=$KIT/bundles
step "bundles: compare"
$PY $R/04_compare_parts.py "$OLDB/meta_ranker" "$NEWB/meta_ranker" --glob 'meta_*.parquet' --key timestamp entity \
  --out "$O/compare_bundle_meta.json"
$PY $R/04_compare_parts.py "$OLDB/swing_30m" "$NEWB/swing_30m" --glob 'swing_*.parquet' --key ticker timestamp \
  --out "$O/compare_bundle_swing.json"
$PY $R/04_compare_parts.py "$OLDB/spy_daytrader" "$NEWB/spy_daytrader" --glob 'spy_grid_phase*.parquet' --key timestamp \
  --out "$O/compare_bundle_spy.json"
$PY $R/04_compare_parts.py "$OLDB/spy_levels" "$NEWB/spy_levels" --glob 'events.parquet' --key day timestamp real copy \
  --out "$O/compare_bundle_levels.json"

# 8. swap the kit when nothing reads it (waits up to 24 h; the staging folder stays ready either way)
if [ ! -f "$O/kit_swapped.txt" ]; then
  give_up=$(( $(date +%s) + 86400 ))
  while :; do
    busy=$(pgrep -fa "[r]esearch/swing_(trees|alignment|capture)" || true)
    open=$(lsof +D "$KIT/bundles" 2>/dev/null | tail -n +2 || true)
    [ -z "$busy" ] && [ -z "$open" ] && break
    if [ "$(date +%s)" -ge "$give_up" ]; then step "STOP: kit still in use after 24 h; staging left at $STAGE"; exit 5; fi
    sleep 120
  done
  [ -e "$ARCH_KIT" ] && { step "STOP: $ARCH_KIT exists"; exit 4; }
  mv "$KIT" "$ARCH_KIT"
  mv "$STAGE" "$KIT"
  echo "swapped $(date '+%F %T'); @2 kit at $ARCH_KIT" > "$O/kit_swapped.txt"
  step "kit: swapped (@2 kit kept at $ARCH_KIT)"
fi

# 9. era markers in the live kit (per-year coverage spread of every model and arm-X feature)
step "coverage"
$PY research/history_backfill_2026-12-14/check_coverage.py --out "$O" > "$L/04_coverage.log" 2>&1
step "DONE"
