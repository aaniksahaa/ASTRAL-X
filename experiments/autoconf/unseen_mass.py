#!/usr/bin/env python3
"""Unseen-cluster mass u of a gene-tree file, offline (no JVM, one core).

usage: unseen_mass.py genes.tre [--budget 16777216] [--compare]

Same statistic as the [autoconf] profile of ASTRAL-X (InputProfile, profile
version >= 2): every non-trivial bipartition A|B of a gene tree contributes its
two sides A and B as taxon subsets; u = N1 / N, the share of side occurrences
whose side is seen in exactly one gene tree (Good-Turing). Sides are identified
by sums of random 64-bit taxon values. Above `budget` side occurrences, only
the sides whose top s bits are zero are kept, as in the Java code, which keeps
the estimate unbiased. Branch lengths and internal labels are ignored.

Gene trees with polytomies other than an unrooted 3-way root are reported:
ASTRAL-X refines them before profiling, and this script does not replicate the
refinement, so its u may differ slightly for them.

--compare keeps every side and reports both the exact u and the estimate from
the sample that the budget would keep, to measure the sampling error.
"""
import argparse
import random
import re
import sys

import numpy as np

MASK = (1 << 64) - 1
TOKEN = re.compile(r"\(|\)|,|;|:[^(),;]*|\[[^\]]*\]|[^(),;:\[\s]+")


def tree_sides(line, taxon_val):
    """Return (leaf count, list of side values, has_polytomy) for one Newick tree."""
    stack = [[]]            # children (value, size) of the open nodes
    internal = []           # (value, size, is_root_child) of closed internal nodes
    prev = None
    poly = False
    for tok in TOKEN.findall(line):
        c = tok[0]
        if c == "(":
            stack.append([])
        elif c == ")":
            kids = stack.pop()
            if len(kids) > 2 and len(stack) > 1:
                poly = True
            v = 0
            s = 0
            for kv, ks in kids:
                v += kv
                s += ks
            v &= MASK
            node = (v, s)
            internal.append((v, s, len(stack) == 2, len(kids)))
            stack[-1].append(node)
        elif c in ",;:[":
            pass
        else:
            if prev is not None and prev == ")":
                pass                         # internal node label / support
            else:
                val = taxon_val.get(tok)
                if val is None:
                    val = taxon_val[tok] = random.getrandbits(64) | 1
                stack[-1].append((val, 1))
        if c not in ":[":
            prev = c if c in "(),;" else "x"
    top = stack[0]
    if len(top) != 1:
        raise ValueError("unbalanced Newick")
    whole, L = top[0]
    root = internal[-1]
    if root[3] > 3:
        poly = True
    root_two = root[3] == 2
    out = []
    seen_root_child = False
    for v, s, is_root_child, _ in internal[:-1]:
        if not (2 <= s <= L - 2):
            continue
        if is_root_child and root_two:
            # the two root edges of a rooted binary tree are one bipartition
            if seen_root_child:
                continue
            seen_root_child = True
        out.append(v)
        out.append((whole - v) & MASK)
    return L, out, poly


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("genes")
    ap.add_argument("--budget", type=int, default=1 << 24)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    random.seed(a.seed)
    taxon_val = {}
    # pass 1 (cheap): total side occurrences to choose the sampling shift
    total = 0
    k = 0
    with open(a.genes) as f:
        for line in f:
            if "(" not in line:
                continue
            k += 1
            leaves = line.count(",") + 1
            total += 2 * max(0, leaves - 3)
    shift = 0
    while (total >> shift) > a.budget:
        shift += 1
    keep_mask = ((MASK >> (64 - shift)) << (64 - shift)) if shift else 0
    chunks = []
    n_occ = 0
    poly_trees = 0
    leaves_total = 0
    with open(a.genes) as f:
        for line in f:
            if "(" not in line:
                continue
            L, sides, poly = tree_sides(line, taxon_val)
            leaves_total += L
            poly_trees += poly
            arr = np.fromiter(sides, dtype=np.uint64, count=len(sides))
            if shift and not a.compare:
                arr = arr[(arr & np.uint64(keep_mask)) == 0]
            chunks.append(arr)
            n_occ += len(sides)
    allv = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint64)
    del chunks
    vals, counts = np.unique(allv, return_counts=True)
    del allv
    extra = ""
    if a.compare:
        exact = (int((counts == 1).sum()) / int(counts.sum())) if len(counts) else 0.0
        heavy = int((counts >= 0.5 * k).sum())
        extra = f" exactUnseenMass={exact:.6f} distinctSides={len(vals)} sidesInHalfTheTrees={heavy}"
        if shift:
            keep = (vals & np.uint64(keep_mask)) == 0
            vals, counts = vals[keep], counts[keep]
    N = int(counts.sum())
    N1 = int((counts == 1).sum())
    n = len(taxon_val)
    miss = 1 - leaves_total / (n * k) if n and k else 0.0
    u = N1 / N if N else 0.0
    print(f"genes={a.genes} n={n} k={k} M={leaves_total} missingFraction={miss:.6f} "
          f"sideOccurrences={n_occ} sampleShift={shift} sampledN={N} sampledN1={N1} "
          f"unseenMass={u:.6f} polytomousTrees={poly_trees}{extra}")


if __name__ == "__main__":
    sys.exit(main())
