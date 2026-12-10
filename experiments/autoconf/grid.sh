#!/usr/bin/env bash
# Run a manifest of ASTRAL-X configurations one at a time on this host and
# record wall time, peak memory and the run log of each.
#
#   grid.sh <manifest.tsv> <outdir>
#
# Manifest: tab-separated, '#' comments allowed:
#   id  genes  ref  S  I  timeout_s  [extra astralx options...]
#   S = S1|S2|S3, I = I1|I2|I3|I4, ref may be '-'.
#
# One run at a time per host (flock on $ASTRALX_BENCH_LOCK), so timings are not
# disturbed by our own jobs.  Before every GPU run the script waits (up to
# GPU_WAIT_MAX seconds) until no other process holds the GPU and records whether
# it had to run while another process was present.
#
# Adaptive time limit: once some intersection method has finished a given
# (id, S), the others get min(timeout_s, max(MIN_CAP, CAP_FACTOR x best)).
# A method that needs more than CAP_FACTOR x the best time is clearly not the
# right choice; its censored time is still recorded.
#
# Environment: ASTRALX_ROOT (repo with build/ and native/), JAVA (default java),
# XMX (default 85% of RAM), THREADS (default nproc), CPU_ONLY=1 for --cpu.
set -uo pipefail

MANIFEST="$1"
OUT="$2"
ASTRALX_ROOT="${ASTRALX_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
JAVA="${JAVA:-java}"
THREADS="${THREADS:-$(nproc)}"
MEM_KB=$(awk '/MemTotal/{print $2}' /proc/meminfo)
XMX="${XMX:-$(( MEM_KB * 85 / 100 / 1024 / 1024 ))g}"
CAP_FACTOR="${CAP_FACTOR:-5}"
MIN_CAP="${MIN_CAP:-600}"
GPU_WAIT_MAX="${GPU_WAIT_MAX:-1800}"
LOCK="${ASTRALX_BENCH_LOCK:-$HOME/.astralx-bench.lock}"
HOST_TAG="${HOST_TAG:-$(hostname -s)}"
mkdir -p "$OUT/runs"
RES="$OUT/results.tsv"
[[ -f "$RES" ]] || printf 'host\tid\tS\tI\texit\ttimeout\twall_s\tmaxrss_mb\tsummary_s\tsummary_cpu_mib\tsummary_gpu_mib\tqscore\tgpu_other\tload1\tthreads\tstart_utc\n' > "$RES"

has_gpu=0
if [[ "${CPU_ONLY:-0}" != 1 ]] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then has_gpu=1; fi

other_gpu_procs() {
  # compute processes on the GPU that are not ours (pid not in our session)
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', ' -v me="$$" '$1!=""{print $1" "$2}' | while read -r pid mem; do
        if ! ps -o user= -p "$pid" 2>/dev/null | grep -qx "$(id -un)"; then echo "$pid:$mem"; fi
      done
}

best_time() {  # best finished wall time for (id, S) so far
  awk -F'\t' -v id="$1" -v s="$2" 'NR>1 && $2==id && $3==s && $5==0 {print $7}' "$RES" | sort -g | head -1
}

while IFS=$'\t' read -r id genes ref S I tmo extra; do
  [[ -z "${id:-}" || "${id:0:1}" == "#" ]] && continue
  dir="$OUT/runs/$id/$S-$I"
  [[ -f "$dir/DONE" ]] && continue
  mkdir -p "$dir"
  T="$tmo"
  b="$(best_time "$id" "$S")"
  if [[ -n "$b" ]]; then
    cap=$(awk -v b="$b" -v f="$CAP_FACTOR" -v m="$MIN_CAP" 'BEGIN{c=b*f; if(c<m)c=m; printf "%d", c}')
    (( cap < T )) && T=$cap
  fi
  (
    flock 9
    gpu_other=""
    if (( has_gpu )); then
      waited=0
      while :; do
        gpu_other="$(other_gpu_procs | tr '\n' ' ')"
        [[ -z "$gpu_other" ]] && break
        (( waited >= GPU_WAIT_MAX )) && break
        sleep 60; waited=$((waited + 60))
      done
    fi
    load1=$(cut -d' ' -f1 /proc/loadavg)
    start=$(date -u +%FT%TZ)
    compute=()
    [[ "${CPU_ONLY:-0}" == 1 ]] && compute=(--cpu)
    # shellcheck disable=SC2086
    /usr/bin/time -v -o "$dir/time.txt" timeout --signal=TERM --kill-after=60 "$T" \
      "$JAVA" -Xms2g -Xmx"$XMX" -Djava.library.path="$ASTRALX_ROOT/native" -cp "$ASTRALX_ROOT/build" \
      astralx.Main -i "$genes" -o "$dir/out.tre" --search-space "$S" --intersection-method "$I" \
      -t "$THREADS" "${compute[@]}" $extra < /dev/null > "$dir/log.txt" 2>&1
    rc=$?
    wall=$(awk -F': ' '/Elapsed \(wall clock\)/{n=split($2,a,":"); s=0; for(i=1;i<=n;i++) s=s*60+a[i]; print s}' "$dir/time.txt" 2>/dev/null)
    rss=$(awk -F': ' '/Maximum resident set size/{printf "%.1f", $2/1024}' "$dir/time.txt" 2>/dev/null)
    sumt=$(grep -a "Running time" "$dir/log.txt" | tail -1 | awk '{print $3}')
    sumc=$(grep -a "Max CPU RAM" "$dir/log.txt" | tail -1 | awk '{print $4}')
    sumg=$(grep -a "Max GPU VRAM" "$dir/log.txt" | tail -1 | awk '{print $4}')
    qs=$(grep -a "Quartet score" "$dir/log.txt" | tail -1 | awk '{print $3}')
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$HOST_TAG" "$id" "$S" "$I" "$rc" "$T" "${wall:-NA}" "${rss:-NA}" "${sumt:-NA}" "${sumc:-NA}" \
      "${sumg:-NA}" "${qs:-NA}" "${gpu_other:-}" "$load1" "$THREADS" "$start" >> "$RES"
    touch "$dir/DONE"
  ) 9>"$LOCK"
done < "$MANIFEST"
echo "grid done: $MANIFEST"
