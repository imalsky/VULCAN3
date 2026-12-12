#!/usr/bin/env bash
# Table 1 benchmark: VULCAN 2.0 vs VULCAN-JAX 3.0, free convergence, one host.
#
# VULCAN 2.0 is single-threaded: a speedup is printed only when its cpu/wall
# is near 1 (contention or throttling inflates wall time). Step counts are
# load-independent and always reported.
#
# Usage:  tools/bench_table1.sh
#
# HD189 only: the VULCAN 2.0 side runs the pinned clone's own vulcan_cfg.py, which
# is HD189's (atmosphere, stellar flux, radius, 120 layers), swapping only the
# network, so HD209 or W39b would time VULCAN 2.0 on HD189's inputs against
# VULCAN-JAX on the planet's own and report the two as one case. The copy carries
# the declared code and data deltas (tests/oracle.py), so both codes read the same
# network and thermo, and VULCAN 2.0 runs at PYTHONHASHSEED=0: its trajectory
# depends on set order.

set -euo pipefail

JAX_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${VULCAN_MASTER_DIR:?set VULCAN_MASTER_DIR to a clean pinned VULCAN 2 clone (revisions in tests/science_sources.yaml)}"
MASTER="$VULCAN_MASTER_DIR"
PY="${BENCH_PYTHON:-python}"
OUT="${BENCH_OUT:-${TMPDIR:-/tmp}/bench_table1_$(date +%Y%m%d_%H%M%S)}"
CPU_WALL_MIN="${CPU_WALL_MIN:-0.85}"   # VULCAN 2.0 is single-threaded: cpu/wall must be ~1
# Load ceiling: half the cores.
_NCPU="$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null \
         || nproc 2>/dev/null || true)"
case "$_NCPU" in ''|*[!0-9]*)
  echo "ABORT: cannot read the core count (getconf, sysctl and nproc all failed)." >&2
  exit 1 ;;
esac
LOAD_MAX="${LOAD_MAX:-$(awk "BEGIN{printf \"%.1f\", $_NCPU/2}")}"

mkdir -p "$OUT"
P=HD189
NETWORK=thermo/NCHO_photo_network.txt  # import-locked in VULCAN-JAX: set before the import
ATOMS=H,O,C,N

# Preflight.
# Advisory only: sysctl/uptime are blocked in some sandboxes, so a missing load
# average must not abort the run. The cpu/wall guard below is the real gate.
load1="$(uptime 2>/dev/null | sed -n 's/.*averages*: *\([0-9.]*\).*/\1/p')"
if [ -z "${load1:-}" ]; then
  load1="$(sysctl -n vm.loadavg 2>/dev/null | awk '{print $2}')"
fi
if [ -z "${load1:-}" ]; then
  echo "load average: unavailable (sysctl/uptime blocked); skipping the"
  echo "  pre-flight load check; the per-run cpu/wall guard still applies."
else
  echo "load average (1 min): $load1   (threshold $LOAD_MAX on $_NCPU cores)"
  if awk "BEGIN{exit !($load1 > $LOAD_MAX)}"; then
    echo "ABORT: machine is busy. Timing measured now would not be reproducible." >&2
    echo "       Close other work and retry, or raise LOAD_MAX to accept the noise." >&2
    exit 1
  fi
fi
command -v caffeinate >/dev/null && CAF="caffeinate -dims" || CAF=""
[ -n "$CAF" ] || echo "WARNING: caffeinate absent; the machine may sleep or downclock mid-run."

# time a command, emitting "real user sys" to stdout
timed() { local log="$1"; shift
  # Python rather than /usr/bin/time: keeps the child's stderr out of the timing line.
  # shellcheck disable=SC2086  # $CAF is an intentional word-split prefix
  "$PY" - "$log" $CAF "$@" <<'TIMEEOF'
import resource, subprocess, sys, time
log, cmd = sys.argv[1], sys.argv[2:]
t0 = time.time()
with open(log, "wb") as fh:
    subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
wall = time.time() - t0
ru = resource.getrusage(resource.RUSAGE_CHILDREN)
print(f"{wall:.2f} {ru.ru_utime:.2f} {ru.ru_stime:.2f}")
TIMEEOF
}

# Refuse anything but a clean clone at the pin, then build upstream's own FastChem once
# (a clean clone ships it as source only; tests/oracle.py).
VULCAN3_REQUIRE_ORACLE=1 VULCAN_MASTER_DIR="$MASTER" PYTHONPATH="$JAX_REPO/tests" "$PY" -c 'import oracle; oracle.require_oracle("vulcan2_ncho")'
FASTCHEM_BIN="$OUT/fastchem"
PYTHONPATH="$JAX_REPO/tests" "$PY" -c 'import sys, shutil, pathlib, oracle; shutil.copy2(oracle._oracle_fastchem_binary("vulcan2_ncho", pathlib.Path(sys.argv[1])), sys.argv[2])' "$MASTER" "$FASTCHEM_BIN"

printf '%-8s %-12s %8s %8s %8s %9s %7s\n' PLANET CODE REAL USER SYS CPU/WALL STEPS | tee "$OUT/summary.txt"

# VULCAN 2.0 in a disposable copy: upstream setup writes into thermo/ and
# fastchem_vulcan/, so nothing is linked back to the pinned clone.
W="$OUT/master_$P"; mkdir -p "$W/output" "$W/plot"
for d in atm thermo fastchem_vulcan; do cp -R "$MASTER/$d" "$W/$d"; done
cp "$MASTER"/*.py "$W/"
[ -e "$W/fastchem_vulcan/fastchem" ] || cp "$FASTCHEM_BIN" "$W/fastchem_vulcan/fastchem"
# declared upstream corrections on this scratch copy only (tests/oracle.py ORACLE_CODE_DELTAS, ORACLE_DATA_DELTAS)
PYTHONPATH="$JAX_REPO/tests" "$PY" -c 'import sys, pathlib, oracle; w = pathlib.Path(sys.argv[1]); print("oracle deltas:", oracle.apply_code_deltas(w), oracle.apply_data_deltas(w), file=sys.stderr)' "$W"
"$PY" - "$W/vulcan_cfg.py" "$NETWORK" <<'PYEOF'
import re, sys, pathlib
p, net = pathlib.Path(sys.argv[1]), sys.argv[2]
t = p.read_text()
t = re.sub(r"^network\s*=.*$", f"network = '{net}'", t, flags=re.M)
for k in ("use_print_prog", "use_live_plot", "use_live_flux", "use_plot_end", "use_plot_evo"):
    t = re.sub(rf"^{k}\s*=.*$", f"{k} = False", t, flags=re.M)
p.write_text(t)
PYEOF
read -r m_real m_user m_sys < <(cd "$W" && PYTHONHASHSEED=0 timed "$W/run.log" "$PY" vulcan.py)
m_steps=$(grep -oE 'successfully run to steady-state with [0-9]+ steps' "$W/run.log" | grep -oE '[0-9]+' | head -1 || true)
m_ratio=$(awk "BEGIN{printf \"%.2f\", ($m_user+$m_sys)/$m_real}")
printf '%-8s %-12s %8s %8s %8s %9s %7s\n' "$P" "VULCAN2.0" "$m_real" "$m_user" "$m_sys" "$m_ratio" "${m_steps:-?}" | tee -a "$OUT/summary.txt"
# A run that crashed or stopped short has no such line, and its wall time is no measurement.
[ -n "$m_steps" ] || { echo "ABORT: VULCAN 2.0 did not run to steady state; see $W/run.log." >&2; exit 1; }

# VULCAN-JAX 3.0, fresh subprocess + empty XLA cache (Table 1's protocol)
J="$OUT/jax_$P"; mkdir -p "$J"
# One chunk: the CLI otherwise syncs and prints every print_prog_num steps,
# and Table 1 times the uninterrupted loop. A config file states every key
# once, so the key is replaced in place.
sed -E 's/^print_prog_num:.*/print_prog_num: 1000000000/' "$JAX_REPO/src/vulcan3/configs/$P.yaml" > "$J/$P.yaml"
grep -q '^print_prog_num: 1000000000$' "$J/$P.yaml" || { echo "ABORT: $P.yaml has no print_prog_num line to replace." >&2; exit 1; }
read -r j_real j_user j_sys < <(cd "$J" && \
  JAX_COMPILATION_CACHE_DIR="$J/xlacache" \
  VULCAN3_NETWORK="$JAX_REPO/src/vulcan3/$NETWORK" \
  VULCAN3_ATOM_LIST="$ATOMS" \
  timed "$J/run.log" "$PY" -m vulcan3.cli --config "$J/$P.yaml")
j_steps=$(grep -oE 'successfully run to steady-state with [0-9]+ steps' "$J/run.log" | grep -oE '[0-9]+' | head -1 || true)
j_ratio=$(awk "BEGIN{printf \"%.2f\", ($j_user+$j_sys)/$j_real}")
printf '%-8s %-12s %8s %8s %8s %9s %7s\n' "$P" "VULCAN-JAX" "$j_real" "$j_user" "$j_sys" "$j_ratio" "${j_steps:-?}" | tee -a "$OUT/summary.txt"
[ -n "$j_steps" ] || { echo "ABORT: VULCAN-JAX did not run to steady state; see $J/run.log." >&2; exit 1; }

# The guard: only report a speedup if master actually got its core
if awk "BEGIN{exit !($m_ratio < $CPU_WALL_MIN)}"; then
  {
    echo "  !! TIMING REJECTED for $P: VULCAN 2.0 cpu/wall = $m_ratio < $CPU_WALL_MIN."
    echo "     It waited instead of computing (throttling, sleep, or contention), so its"
    echo "     $m_real s wall is not a measurement. Steps are still valid:"
    echo "     VULCAN 2.0 ${m_steps:-?} steps vs VULCAN-JAX ${j_steps:-?} steps."
  } | tee -a "$OUT/summary.txt"
else
  awk "BEGIN{printf \"  speedup (wall): %.2fx   steps: %s vs %s\n\", $m_real/$j_real, \"${m_steps:-?}\", \"${j_steps:-?}\"}" \
    | tee -a "$OUT/summary.txt"
fi

echo
echo "logs + summary: $OUT"
echo "Step counts are load-independent and always trustworthy; wall times only when the guard passed."
