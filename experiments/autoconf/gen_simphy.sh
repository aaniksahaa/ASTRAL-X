#!/usr/bin/env bash
# Generate the extra simulated sets of the configuration study with SimPhy,
# into <outdir>/sets/<id>/{genes.tre,ref.tre}  (gene-tree leaves renamed from
# SimPhy's <species>_0_0 to <species>, so they match the species tree).
#
#   SIMPHY=/path/to/simphy gen_simphy.sh <outdir>
#
# 1) Shape family: fixed ultrametric species trees from shape_tree.py,
#    p = 0.5 (balanced), 0.25, 0.1, 0 (caterpillar); n = 500 and 1000 (SimPhy
#    1.0.2 aborts with "Infinite loop" on fixed species trees of >= 2000 taxa);
#    1 or 0.3 coalescent units per internal branch; k = 1000; 2 replicates.
# 2) Yule species trees with the SimPhy parameters of the paper's simulations,
#    at further ILS levels, taxon numbers and gene counts; 3 replicates each.
# 3) Incomplete versions of some sets: a fraction f of the taxa removed from
#    every gene tree uniformly at random (test/gen_incomplete.py).
# Sets that already exist are skipped; a set SimPhy fails on is logged and skipped.
set -uo pipefail
OUT="$(mkdir -p "$1" && cd "$1" && pwd)"
HERE="$(cd "$(dirname "$0")" && pwd)"
SIMPHY="${SIMPHY:-simphy}"
PY="${PY:-python3}"
LOG="$OUT/gen.log"
mkdir -p "$OUT/sets" "$OUT/work"

collect() {  # simphy replicate dir, set id
  local d="$1" id="$2"
  local first
  first="$(ls "$d"/g_trees*.trees 2>/dev/null | head -1)"
  if [[ -z "$first" || ! -s "$first" ]]; then
    echo "FAILED $id: SimPhy wrote no gene trees" | tee -a "$LOG"; return 1
  fi
  mkdir -p "$OUT/sets/$id"
  ls "$d"/g_trees*.trees | sort -V | xargs cat \
    | sed -E 's/_0_0([:,);])/\1/g' > "$OUT/sets/$id/genes.tre"
  cp "$d/s_tree.trees" "$OUT/sets/$id/ref.tre"
  echo "$id $(wc -l < "$OUT/sets/$id/genes.tre") gene trees" | tee -a "$LOG"
}

# 1) shape family
for n in 1000 500; do
  for cu in 1.0 0.3; do
    b=$(awk -v c="$cu" 'BEGIN{printf "%d", c * 100000}')
    for p in 0.5 0.25 0.1 0.0; do
      for r in 1 2; do
        id="shape-p${p}-cu${cu}__n${n}-k1000__r${r}"
        [[ -s "$OUT/sets/$id/genes.tre" ]] && continue
        w="$OUT/work/$id"; rm -rf "$w"; mkdir -p "$w"
        { echo "#NEXUS"; echo "begin trees;"
          echo "tree t1 = $("$PY" "$HERE/shape_tree.py" "$n" "$p" "$b")"; echo "end;"; } > "$w/species.nex"
        (cd "$w" && "$SIMPHY" -SR species.nex -sp f:100000 -sg f:1 -su f:0.00000001 -rl f:1000 -rs 1 \
           -o sim -v 0 -od 0 -op 0 -oc 0 -on 0 -cs $((42 + r)) > simphy.log 2>&1)
        collect "$w/sim/1" "$id" && rm -rf "$w"
      done
    done
  done
done

# 2) Yule species trees, paper parameters (SM: sb 1e-6, Ne ~ U(1e5, SP_MAX), ...)
yule() {  # tag n k spmax
  local tag="$1" n="$2" k="$3" spmax="$4" need=0 r
  for r in 1 2 3; do [[ -s "$OUT/sets/simphy-${tag}__n${n}-k${k}__r${r}/genes.tre" ]] || need=1; done
  (( need )) || return 0
  local w="$OUT/work/${tag}-n${n}-k${k}"; rm -rf "$w"; mkdir -p "$w"
  (cd "$w" && "$SIMPHY" -sb f:0.000001 -ld f:0 -lb f:0 -lt f:0 -rs 3 -rl f:"$k" -rg 1 -o sim \
     -sp u:100000,"$spmax" -su ln:-17.27461,0.6931472 -sg f:1 -sl f:"$n" -st ln:16.2,1 \
     -v 0 -od 0 -op 0 -oc 0 -on 0 -cs 42 > simphy.log 2>&1)
  local ok=1
  for r in 1 2 3; do collect "$w/sim/$r" "simphy-${tag}__n${n}-k${k}__r${r}" || ok=0; done
  (( ok )) && rm -rf "$w"
}
yule l1 1000 1000 150000
yule l4 1000 1000 300000
yule l6 1000 1000 1000000
yule l2 1000 100 200000
yule l2 1000 250 200000
yule l4 2000 200 300000
yule l6 1000 200 1000000
yule l4 5000 1000 300000
yule l6 5000 1000 1000000

# 3) incomplete versions
for base in shape-p0.5-cu1.0__n1000-k1000__r1 shape-p0.0-cu1.0__n1000-k1000__r1 simphy-l4__n1000-k1000__r1; do
  [[ -s "$OUT/sets/$base/genes.tre" ]] || continue
  for f in 0.1 0.3 0.5; do
    id="${base%%__*}-miss${f}__${base#*__}"
    [[ -s "$OUT/sets/$id/genes.tre" ]] && continue
    mkdir -p "$OUT/sets/$id"
    "$PY" "$HERE/make_incomplete.py" "$OUT/sets/$base/genes.tre" "$OUT/sets/$id/genes.tre" \
      --fraction "$f" --seed 42 && cp "$OUT/sets/$base/ref.tre" "$OUT/sets/$id/ref.tre" \
      && echo "$id incomplete f=$f" | tee -a "$LOG"
  done
done
echo "GEN DONE" | tee -a "$LOG"
