#!/bin/bash
#
# Supervised launcher for the combined live-trading server.
#
# WHY: on 2026-06-26 the server was OOM-killed at 09:36 ET (hit the 16GB WSL
# cap) and, because nothing restarts it, it stayed dead all day — the afternoon
# Meta/HTF/Momentum loops never fired and 13 paper positions went unmanaged.
# This wrapper makes the server self-heal:
#
#   1) Memory-friendly glibc allocator env (must be set BEFORE Python starts):
#        MALLOC_ARENA_MAX  — stop glibc spawning one arena per core (RSS bloat).
#        MALLOC_TRIM_THRESHOLD_ — return freed memory to the OS sooner.
#      (combined_server also runs an in-process gc+malloc_trim keeper every 5m.)
#   2) Restart loop with crash-loop backoff — an OOM-kill (exit 137) or any other
#      exit relaunches the server; --start-all re-arms every dashboard on boot.
#   3) A heartbeat watchdog runs alongside and alerts if no live audit file is
#      written during RTH (catches a hung-but-alive process the restart can't).
#
# Usage:
#   scripts/run_live_server.sh                 # paper, trading sessions auto-start
#   LIVE=1 scripts/run_live_server.sh          # route swing/meta/htf/mom to LIVE
#   scripts/run_live_server.sh --no-start-all  # serve pages but don't auto-run
#   scripts/run_live_server.sh --readiness-on-start  # explicitly run guarded cache readiness
#   DATA_READINESS_TIME=22:15 scripts/run_live_server.sh  # evening full shared-data refresh
#   NIGHTLY_TIME=16:45 scripts/run_live_server.sh  # post-refresher collection/enrichment
#   DEALER_RANKER_TIME=15:40 scripts/run_live_server.sh  # override the dealer run time
#   VERBOSE=1 scripts/run_live_server.sh       # unfiltered console mirror
#   QUIET=1 scripts/run_live_server.sh         # no console mirror at all
#   ACE_CANDIDATE_TAPE=0 scripts/run_live_server.sh  # opt out of research-only IEX candidate recorder
#   (any extra args are passed straight through to combined_server)
#
# Stop: Ctrl-C (stops the watchdog and the server together), or kill this script.
# Logs: logs/live_server/server_YYYYMMDD.log  and  .../watchdog_YYYYMMDD.log
#       The log file is always complete; only the terminal mirror is filtered.
#
# PREFERRED START: `systemctl --user start cynolycus-live` — see
# scripts/systemd/README.md. Started from a terminal, this whole supervisor dies
# with the terminal (and with the WSL VM), which is exactly what happened on
# 2026-07-29 and twice on 2026-07-30.
#
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
LOG_DIR="$REPO_ROOT/logs/live_server"
mkdir -p "$LOG_DIR"
DATESTAMP="$(date +%Y%m%d)"
SERVER_LOG="$LOG_DIR/server_${DATESTAMP}.log"
WATCHDOG_LOG="$LOG_DIR/watchdog_${DATESTAMP}.log"
ACE_TAPE_LOG="$LOG_DIR/ace_candidate_tape_${DATESTAMP}.log"
ACE_TAPE_PID_FILE="/tmp/cynolycus_ace_candidate_tape.pid"
BOOK_RECORDER_LOG="$LOG_DIR/schwab_book_recorder_${DATESTAMP}.log"
BOOK_RECORDER_PID_FILE="/tmp/cynolycus_schwab_book_recorder.pid"

# --- glibc allocator tuning (read once at process start; must be exported here) ---
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
export PYTHONUNBUFFERED=1

# --- build the combined_server arg list ---------------------------------------
# `--no-start-all` is OUR sentinel (combined_server has no such flag): consume it
# here and keep everything else as passthrough.
START_ALL=1
PASSTHRU=()
for arg in "$@"; do
  if [ "$arg" = "--no-start-all" ]; then START_ALL=0; else PASSTHRU+=("$arg"); fi
done

SERVER_ARGS=()
# Auto-arm continuous dashboards on boot so a restart resumes trading sessions,
# not just serving. The hub intentionally skips one-shot Meta/Momentum manual
# loops; their scheduled 4H passes fire later from combined_server.
if [ "$START_ALL" = "1" ]; then SERVER_ARGS+=("--start-all"); fi
# The structure engine is paper-only and part of the normal supervised live
# stack. Keep the explicit flag here as a belt-and-suspenders guard even though
# combined_server also defaults it on; a caller can still pass
# --no-intraday-structure to opt out.
SERVER_ARGS+=("--intraday-structure")
# Run the dealer-ranked ATM options experiment automatically near the close.
# Defaults stay paper; caller passthrough args later in SERVER_ARGS can override.
SERVER_ARGS+=(
  # Readiness runs in the EVENING, after nightly_market_data.sh has released the
  # shared heavy-job lock (nightly starts 16:45 ET and has been finishing ~21:45).
  # It was at 05:30 ET, which put the one job that authorizes every 4H entry into
  # the few hours where a crash cannot be recovered from: on 2026-07-24 a WSL2
  # crash at 06:07 killed it mid-run, the server came back at 08:18 with the
  # 05:30 slot already past, and the stale stamp blocked all nine planned entries
  # for the whole session. An evening stamp is generated after the session it
  # needs to cover, and the startup catch-up below is the second line of defence.
  # The workflow itself is still guarded and only stamps after every required
  # bars/context/features/matrix stage succeeds, so stale data stays fail-closed.
  "--data-readiness-time" "${DATA_READINESS_TIME:-22:15}"
  "--nightly-time" "${NIGHTLY_TIME:-16:45}"
  # 15:15, not 15:45. The batch takes ~16-17 min (2,790 chain snapshots across 8
  # workers), so a 15:45 start finished at 16:01-16:02 on every measured day —
  # after the close. Every entry it planned was therefore deferred to the NEXT
  # open, ~18 hours after the signal, and on 2026-08-31 the same post-close pass
  # also submitted two option orders that sat unfilled overnight. 15:15 lands the
  # order submission around 15:32 with ~28 min of margin, so the signal trades on
  # the session that produced it. NOTE this is a signal-timing change as well as
  # an operational one: dealer positioning at 15:15 is not the same reading as at
  # 15:45, and entries now fill same-day instead of at the next open.
  "--dealer-ranker-time" "${DEALER_RANKER_TIME:-15:15}"
  "--dealer-ranker-workers" "${DEALER_RANKER_WORKERS:-8}"
  "--dealer-ranker-top-k" "${DEALER_RANKER_TOP_K:-10}"
  "--dealer-ranker-target-notional" "${DEALER_RANKER_TARGET_NOTIONAL:-5000}"
)
# LIVE=1 flips the scheduled loops onto the real-money account.
if [ "${LIVE:-0}" = "1" ]; then
  SERVER_ARGS+=("--meta-ranker-live" "--htf-live" "--momentum-live")
  if [ -n "${LIVE_ENV:-}" ]; then SERVER_ARGS+=("--live-env" "$LIVE_ENV"); fi
fi
# Dealer Ranker live routing is intentionally separate because it is a new
# experiment with option orders. Set only after an explicit live-trading decision.
if [ "${DEALER_RANKER_LIVE:-0}" = "1" ]; then
  SERVER_ARGS+=("--dealer-ranker-live")
fi
# Pass through anything else the caller added (e.g. --env, ports).
SERVER_ARGS+=("${PASSTHRU[@]}")

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') [supervisor] $*" | tee -a "$SERVER_LOG"; }

# --- heartbeat watchdog (best-effort; never blocks the server) ----------------
WATCHDOG_PID=""
if [ -f "$REPO_ROOT/scripts/heartbeat_watchdog.py" ]; then
  nohup "$PYTHON" -u scripts/heartbeat_watchdog.py >> "$WATCHDOG_LOG" 2>&1 &
  WATCHDOG_PID=$!
  log "heartbeat watchdog started (PID $WATCHDOG_PID, log $WATCHDOG_LOG)"
fi

# --- WSL crash forensics logger (streams guest dmesg + memory to NTFS) ---------
# The recurring death is a WSL2 *VM* crash that leaves no host-side trace and
# wipes the guest dmesg on restart. This persists the kernel log to /mnt/c so the
# NEXT crash's cause (OOM? panic?) survives. Best-effort; never blocks the server.
CRASHLOG_PID=""
if [ -f "$REPO_ROOT/scripts/wsl_crash_logger.sh" ]; then
  nohup bash scripts/wsl_crash_logger.sh >/dev/null 2>&1 &
  CRASHLOG_PID=$!
  log "WSL crash logger started (PID $CRASHLOG_PID -> C:\\Users\\<you>\\wsl_crashlog)"
fi

# --- ACE research candidate tape (on by default; never affects orders) --------
# This writes immutable research evidence only. Set ACE_CANDIDATE_TAPE=0 to opt
# out for a specific server launch.
ACE_TAPE_PID=""
ACE_TAPE_OWNED=0
if [ "${ACE_CANDIDATE_TAPE:-1}" = "1" ]; then
  if [ -f "$ACE_TAPE_PID_FILE" ] && kill -0 "$(cat "$ACE_TAPE_PID_FILE")" 2>/dev/null; then
    ACE_TAPE_PID="$(cat "$ACE_TAPE_PID_FILE")"
    log "ACE candidate tape already running (PID $ACE_TAPE_PID, log $ACE_TAPE_LOG)"
  else
    rm -f "$ACE_TAPE_PID_FILE"
    nohup "$PYTHON" -u -m scripts.discord_ledger.capture_ace_candidate_tape >> "$ACE_TAPE_LOG" 2>&1 &
    ACE_TAPE_PID=$!
    ACE_TAPE_OWNED=1
    echo "$ACE_TAPE_PID" > "$ACE_TAPE_PID_FILE"
    log "ACE candidate tape started (PID $ACE_TAPE_PID, log $ACE_TAPE_LOG)"
  fi
fi

# --- Schwab order-book recorder (on by default; read-only market data) ---------
# Records Schwab's multi-venue book montage, Level-1 equities, index internals ($TICK $ADD $VIX ...),
# Level-1 futures (27 roots + /ES /NQ front and next; scripts/stream_recorder/futures.py) and options
# to Data/stream_recordings/schwab (scripts/stream_recorder/schwab_book_recorder.py).
# It is deliberately NOT stopped with the server: a server restart must not leave a
# gap in the only depth history we have. Stop it with
#   kill "$(cat /tmp/cynolycus_schwab_book_recorder.pid)"
# Set SCHWAB_BOOK_RECORDER=0 to skip starting it for a launch.
if [ "${SCHWAB_BOOK_RECORDER:-1}" = "1" ]; then
  if [ -f "$BOOK_RECORDER_PID_FILE" ] && kill -0 "$(cat "$BOOK_RECORDER_PID_FILE")" 2>/dev/null; then
    log "Schwab book recorder already running (PID $(cat "$BOOK_RECORDER_PID_FILE"))"
  else
    rm -f "$BOOK_RECORDER_PID_FILE"
    # setsid: its own session, so Ctrl-C at this terminal does not stop recording. setsid may fork,
    # so $! is not the recorder; the recorder writes its own PID file.
    setsid nohup "$PYTHON" -u -m scripts.stream_recorder.schwab_book_recorder \
      --pid-file "$BOOK_RECORDER_PID_FILE" >> "$BOOK_RECORDER_LOG" 2>&1 < /dev/null &
    log "Schwab book recorder started (log $BOOK_RECORDER_LOG; PID in $BOOK_RECORDER_PID_FILE)"
  fi
fi

# Stop the server and do not return until it is actually gone.
#
# WHY: on 2026-08-24 Ctrl-C sent SIGTERM and this function exited immediately.
# The server ran its graceful shutdown, logged "Combined server stopped.", and
# then never reached interpreter exit -- it still had a backlog of dashboard
# scans to chew through. The supervisor was already gone, so the server was
# reparented to init and sat there holding all five dashboard sockets. Every
# subsequent `run_live_server.sh` refused to start against its own orphan.
#
# So: SIGTERM, give it $STOP_GRACE seconds to exit on its own, then SIGKILL.
# A trading process that has been asked to stop and will not stop is not worth
# waiting on -- the broker state is durable, the in-memory state is not.
STOP_GRACE="${STOP_GRACE:-20}"

stop_server() {
  local pid="${1:-}"
  [ -n "$pid" ] || return 0
  kill -0 "$pid" 2>/dev/null || return 0

  kill -TERM "$pid" 2>/dev/null
  local waited=0
  while kill -0 "$pid" 2>/dev/null && [ "$waited" -lt "$STOP_GRACE" ]; do
    sleep 1
    waited=$((waited + 1))
  done

  if kill -0 "$pid" 2>/dev/null; then
    log "combined_server (PID $pid) ignored SIGTERM for ${STOP_GRACE}s — SIGKILL"
    kill -KILL "$pid" 2>/dev/null
    # Reap it so the ports are released before we return; the kernel frees the
    # sockets on process teardown, not on the kill() call.
    local killwait=0
    while kill -0 "$pid" 2>/dev/null && [ "$killwait" -lt 10 ]; do
      sleep 1
      killwait=$((killwait + 1))
    done
    kill -0 "$pid" 2>/dev/null && log "WARNING: PID $pid survived SIGKILL (uninterruptible?)"
  fi
}

cleanup() {
  log "shutdown requested — stopping server and companions"
  stop_server "${SERVER_PID:-}"
  [ -n "${TAIL_PID:-}" ] && kill "$TAIL_PID" 2>/dev/null
  [ -n "$WATCHDOG_PID" ] && kill "$WATCHDOG_PID" 2>/dev/null
  [ -n "$CRASHLOG_PID" ] && kill "$CRASHLOG_PID" 2>/dev/null
  if [ "$ACE_TAPE_OWNED" = "1" ] && [ -n "$ACE_TAPE_PID" ]; then
    kill "$ACE_TAPE_PID" 2>/dev/null
    rm -f "$ACE_TAPE_PID_FILE"
  fi
  pkill -f 'dmesg.*--follow' 2>/dev/null
  log "shutdown complete"
  exit 0
}
trap cleanup INT TERM
# A closed VS Code terminal, a window reload or a dropped remote-WSL session sends
# SIGHUP to this script's session; bash and the server (no HUP handler) died at
# once, with no supervisor line and no restart: 2026-12-07 23:23 (16.5 GB free,
# no kernel message; the nohup'd watchdog survived and reported it). Ignored here,
# the disposition is inherited by the server, so only Ctrl-C/kill stop the stack.
# The real fix is the systemd unit (scripts/systemd/README.md); this covers
# terminal launches until that is installed.
trap '' HUP

log "supervised launch: MALLOC_ARENA_MAX=$MALLOC_ARENA_MAX MALLOC_TRIM_THRESHOLD_=$MALLOC_TRIM_THRESHOLD_"
log "combined_server args: ${SERVER_ARGS[*]:-(none)}"

# --- state-store preflight (non-fatal) -----------------------------------------
# On 2026-11-23 the Docker daemon was not running after the 02:19 restart, so
# the nervous-system Postgres (127.0.0.1:55432, restart: unless-stopped) stayed
# down until 21:56 ET. Meta lost 13 actions at 09:35 and nothing said why until
# the daily review. Try to bring it up; if that fails, say so loudly and launch
# anyway (the server degrades rather than refusing to trade).
#
# Since 2026-11-30 nothing trades through the state store (Meta is back on the
# direct path) and .env sets CYNOLYCUS_NERVOUS_SYSTEM_MODE=off, so the check is
# skipped. Setting the mode back to shadow/enforce re-enables it. An exported
# value wins over .env, as it does for the Python side.
ns_mode="${CYNOLYCUS_NERVOUS_SYSTEM_MODE:-$(sed -n 's/^CYNOLYCUS_NERVOUS_SYSTEM_MODE=//p' "$REPO_ROOT/.env" 2>/dev/null | tail -n 1)}"
ns_mode="$(printf '%s' "$ns_mode" | tr -d '[:space:]"' | tr '[:upper:]' '[:lower:]')"
state_store_up() { (exec 3<>/dev/tcp/127.0.0.1/55432) 2>/dev/null; }
if [ -z "$ns_mode" ] || [ "$ns_mode" = "off" ]; then
  log "state store: nervous system off (CYNOLYCUS_NERVOUS_SYSTEM_MODE=${ns_mode:-unset}) — not checked"
elif ! state_store_up; then
  log "WARNING: state store 127.0.0.1:55432 is down — trying: docker compose -f compose.nervous-system.yaml up -d postgres"
  if docker compose -f "$REPO_ROOT/compose.nervous-system.yaml" up -d postgres >> "$SERVER_LOG" 2>&1; then
    for _ in $(seq 1 30); do state_store_up && break; sleep 2; done
  fi
  if state_store_up; then
    log "state store is up"
  else
    log "ERROR: state store still DOWN (is the Docker daemon running?). Nervous-system state publication"
    log "  fails until it is back: docker compose -f compose.nervous-system.yaml up -d postgres"
  fi
fi

# --- restart loop with crash-loop backoff -------------------------------------
# combined_server exits with this code when another instance already holds the
# dashboard ports. Kept in sync with EX_PORT_CONFLICT in UI/combined_server.py.
_EX_PORT_CONFLICT=78
fast_fails=0
while true; do
  start_ts=$(date +%s)
  log "starting combined_server (fast_fails=$fast_fails)"
  "$PYTHON" -u -m UI.combined_server "${SERVER_ARGS[@]}" >> "$SERVER_LOG" 2>&1 &
  SERVER_PID=$!
  # Mirror the server log to this terminal while it runs (set QUIET=1 to skip).
  # `tail --pid` self-exits the moment the server process ends, so the loop
  # never hangs on it.
  # The console mirror is filtered (see scripts/live_console_filter.py): the log
  # file keeps every byte, the terminal keeps the parts a human can act on. A
  # 2026-07-30 session mirrored 535 identical dealer-poll warnings, 535 httpx
  # lines and a 939-symbol subscription dump to the terminal, which is how an
  # expired Schwab token went unnoticed for an entire session.
  #   QUIET=1    no console mirror at all
  #   VERBOSE=1  mirror everything, unfiltered (the old behaviour)
  TAIL_PID=""
  if [ "${QUIET:-0}" != "1" ]; then
    if [ "${VERBOSE:-0}" != "1" ] && [ -f "$REPO_ROOT/scripts/live_console_filter.py" ]; then
      # `$!` is the last element of the pipeline (the filter); `tail --pid` exits
      # on its own when the server dies, closing the pipe and ending the filter.
      tail -n 0 -F --pid="$SERVER_PID" "$SERVER_LOG" \
        | "$PYTHON" -u "$REPO_ROOT/scripts/live_console_filter.py" &
      TAIL_PID=$!
    else
      tail -n 0 -F --pid="$SERVER_PID" "$SERVER_LOG" &
      TAIL_PID=$!
    fi
  fi
  wait "$SERVER_PID"
  rc=$?
  [ -n "$TAIL_PID" ] && kill "$TAIL_PID" 2>/dev/null
  ran=$(( $(date +%s) - start_ts ))

  if [ "$rc" -eq 0 ]; then
    log "combined_server exited cleanly (rc=0) — not restarting"
    break
  fi
  if [ "$rc" -eq "$_EX_PORT_CONFLICT" ]; then
    # Retrying cannot win this: the ports belong to a live (or stopped-but-still
    # listening) combined_server, and backing off only makes the loop quieter.
    # On 2026-08-24 a manual restart left the old instance holding the sockets
    # and this loop fast-failed nine times over 28 minutes before a human
    # noticed. Stop, and say what to do about it.
    log "combined_server refused to start: another instance owns the dashboard ports."
    log "  Not restarting — a retry cannot free them. Find the owner with:"
    log "    ss -ltnp | grep -E ':(876[4-9]|877[0-4])'"
    log "  Then stop it (or this supervisor) and relaunch."
    break
  fi
  if [ "$rc" -eq 137 ]; then
    log "combined_server KILLED (rc=137, likely OOM after ${ran}s) — restarting"
  else
    log "combined_server exited rc=$rc after ${ran}s — restarting"
  fi

  # Backoff: if it died within 60s it's crash-looping; otherwise reset.
  if [ "$ran" -lt 60 ]; then
    fast_fails=$((fast_fails + 1))
  else
    fast_fails=0
  fi
  if   [ "$fast_fails" -ge 5 ]; then delay=300
  elif [ "$fast_fails" -ge 3 ]; then delay=60
  elif [ "$fast_fails" -ge 1 ]; then delay=15
  else delay=5
  fi
  log "restarting in ${delay}s"
  sleep "$delay"
done

cleanup
