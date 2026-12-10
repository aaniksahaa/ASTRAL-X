#!/usr/bin/env bash
# Scale family of the configuration study: one SimPhy replicate per taxon number,
# Yule species trees with the paper's moderate-ILS parameters (as "l4" in
# gen_simphy.sh), k = 200 genes, n = 3000 ... 20000.  Used to measure how the
# intersection methods' throughput changes with gene-tree size: prefix sums
# keeps two prefix arrays of the largest gene tree in shared memory, so fewer
# thread blocks fit per multiprocessor as trees grow, and above ~12k leaves (on
# 100 KB-per-SM GPUs) it switches to global memory.
#
#   SIMPHY=/path/to/simphy gen_scale.sh <outdir> [n ...]
#
# Output: <outdir>/sets/simphy-l4__n<n>-k200__r1/{genes.tre,ref.tre}.
set -uo pipefail
OUT="$(mkdir -p "$1" && cd "$1" && pwd)"; shift
SIMPHY="${SIMPHY:-simphy}"
LOG="$OUT/gen.log"
mkdir -p "$OUT/sets" "$OUT/work"
NS=("$@"); (( ${#NS[@]} )) || NS=(3000 5000 7500 10000 15000 20000)
K=200
for n in "${NS[@]}"; do
  id="simphy-l4__n${n}-k${K}__r1"
  [[ -s "$OUT/sets/$id/genes.tre" ]] && continue
  w="$OUT/work/$id"; rm -rf "$w"; mkdir -p "$w"
  (cd "$w" && "$SIMPHY" -sb f:0.000001 -ld f:0 -lb f:0 -lt f:0 -rs 1 -rl f:"$K" -rg 1 -o sim \
     -sp u:100000,300000 -su ln:-17.27461,0.6931472 -sg f:1 -sl f:"$n" -st ln:16.2,1 \
     -v 0 -od 0 -op 0 -oc 0 -on 0 -cs $((42 + n)) > simphy.log 2>&1)
  d="$w/sim/1"
  first="$(ls "$d"/g_trees*.trees 2>/dev/null | head -1)"
  if [[ -z "$first" || ! -s "$first" ]]; then
    echo "FAILED $id: SimPhy wrote no gene trees ($(tail -n 1 "$w/simphy.log"))" | tee -a "$LOG"; continue
  fi
  mkdir -p "$OUT/sets/$id"
  ls "$d"/g_trees*.trees | sort -V | xargs cat | sed -E 's/_0_0([:,);])/\1/g' > "$OUT/sets/$id/genes.tre"
  cp "$d/s_tree.trees" "$OUT/sets/$id/ref.tre"
  echo "$id $(wc -l < "$OUT/sets/$id/genes.tre") gene trees" | tee -a "$LOG"
  rm -rf "$w"
done
echo "GEN DONE" | tee -a "$LOG"
