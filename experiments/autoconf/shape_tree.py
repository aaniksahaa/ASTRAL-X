#!/usr/bin/env python3
"""Ultrametric species tree with a controlled shape (input for SimPhy -SR).

Each internal node with m leaves splits them into max(1, round(p*m)) and the
rest: p = 0.5 gives the most balanced tree, p = 0 a caterpillar.  A node's
height is b generations times the number of splits on the longest path from
it to a leaf, so with haploid effective population size Ne every internal
branch is at least b/Ne coalescent units long.

usage: shape_tree.py n p b > tree.nwk
"""
import sys

sys.setrecursionlimit(100000)
n, p, b = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])


def build(lo, hi):
    """Leaves lo..hi-1 -> (subtree, height in splits); a leaf is its name."""
    m = hi - lo
    if m == 1:
        return f"s{lo}", 0
    a = max(1, min(m - 1, round(p * m)))
    left = build(lo, lo + a)
    right = build(lo + a, hi)
    return (left, right), max(left[1], right[1]) + 1


def newick(node, parent_h):
    sub, h = node
    if isinstance(sub, str):
        s = sub
    else:
        s = f"({newick(sub[0], h)},{newick(sub[1], h)})"
    return s if parent_h is None else f"{s}:{(parent_h - h) * b:.1f}"


print(newick(build(0, n), None) + ";")
