#!/usr/bin/env bash
# Does the predicted host memory suffice?  For each (set, search space), ask
# --recommend --json for the predicted peak of that search space, then run the
# inference with the JVM heap capped at exactly that prediction.  On an
# OutOfMemoryError, retry at 1.5x and 2.25x.  Records the smallest factor that
# completed, the measured peak RSS and the wall time.
#
#   memcheck.sh <manifest> <outdir>
#   manifest lines:  id <TAB> genes.tre <TAB> S1|S2|S3 [<TAB> timeout_s]
#
# Environment: ASTRALX_ROOT (build with --recommend), JAVA, XMX (heap for the
# prediction step), THREADS; the per-host lock of grid.sh, so runs never overlap
# with benchmark runs.
set -uo pipefail
MANIFEST="$1"; OUT="$2"
ASTRALX_ROOT="${ASTRALX_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
JAVA="${JAVA:-java}"
THREADS="${THREADS:-$(nproc)}"
MEM_KB=$(awk '/MemTotal/{print $2}' /proc/meminfo)
XMX="${XMX:-$(( MEM_KB * 85 / 100 / 1024 / 1024 ))g}"
LOCK="${ASTRALX_BENCH_LOCK:-$HOME/.astralx-bench.lock}"
HOST_TAG="${HOST_TAG:-$(hostname -s)}"
mkdir -p "$OUT/runs"
RES="$OUT/memcheck.tsv"
[[ -f "$RES" ]] || printf 'host\tid\tS\tpred_bytes\tfactor\txmx_mb\texit\toom\twall_s\tmaxrss_mb\tchosen_I\n' > "$RES"
JV=("$JAVA" -Djava.library.path="$ASTRALX_ROOT/native" -cp "$ASTRALX_ROOT/build" astralx.Main)

while IFS=$'\t' read -r id genes S tmo; do
  [[ -z "${id:-}" || "${id:0:1}" == "#" ]] && continue
  tmo="${tmo:-7200}"
  d="$OUT/runs/$id"; mkdir -p "$d"
  if [[ ! -s "$d/recommend.json" ]]; then
    ( flock 9; "${JV[0]}" -Xmx"$XMX" "${JV[@]:1}" -i "$genes" --recommend --json -t "$THREADS" \
        < /dev/null > "$d/recommend.json" 2> "$d/recommend.err" ) 9>"$LOCK"
  fi
  pred=$(python3 -c 'import json,sys
j=json.load(open(sys.argv[1]))
print(next(o["peak_host_bytes"] for o in j["search_space"]["options"] if o["mode"]==sys.argv[2]))' \
        "$d/recommend.json" "$S" 2>/dev/null)
  [[ -z "$pred" ]] && { echo "no prediction for $id $S" >&2; continue; }
  for f in 1.0 1.5 2.25; do
    rd="$d/$S-x$f"
    [[ -f "$rd/DONE" ]] && { grep -q "^0$" "$rd/exit" 2>/dev/null && break || continue; }
    mkdir -p "$rd"
    mb=$(awk -v p="$pred" -v f="$f" 'BEGIN{printf "%d", p*f/1048576}')
    (
      flock 9
      /usr/bin/time -v -o "$rd/time.txt" timeout --signal=TERM --kill-after=60 "$tmo" \
        "${JV[0]}" -Xms256m -Xmx"${mb}m" "${JV[@]:1}" -i "$genes" -o "$rd/out.tre" \
        --search-space "$S" -t "$THREADS" < /dev/null > "$rd/log.txt" 2>&1
      echo $? > "$rd/exit"
    ) 9>"$LOCK"
    rc=$(cat "$rd/exit")
    oom=0; grep -q "OutOfMemoryError" "$rd/log.txt" && oom=1
    wall=$(awk -F': ' '/Elapsed \(wall clock\)/{n=split($2,a,":"); s=0; for(i=1;i<=n;i++) s=s*60+a[i]; print s}' "$rd/time.txt" 2>/dev/null)
    rss=$(awk -F': ' '/Maximum resident set size/{printf "%.1f", $2/1024}' "$rd/time.txt" 2>/dev/null)
    ci=$(grep -a -o "Intersection method (auto): I[0-9]" "$rd/log.txt" | head -1 | awk '{print $NF}')
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$HOST_TAG" "$id" "$S" "$pred" "$f" "$mb" "$rc" "$oom" \
      "${wall:-NA}" "${rss:-NA}" "${ci:-NA}" >> "$RES"
    touch "$rd/DONE"
    (( rc == 0 )) && break
    (( oom == 1 )) || break   # a failure other than memory: do not retry
  done
done < "$MANIFEST"
echo "MEMCHECK DONE"
