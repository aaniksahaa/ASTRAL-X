#!/usr/bin/env python3
"""Write a grid.sh manifest for every <setsdir>/<id>/genes.tre (ref.tre optional).

Sets are ordered by gene-tree file size (small first), then by search space,
then by intersection method, so every (set, S) starts with the method listed
first and the adaptive time cap of grid.sh can bound the others.

usage: make_manifest.py <setsdir> [--match REGEX] [--skip REGEX]
                        [--S S1,S2,S3] [--I I2,I1,I4,I3] [--timeout 14400]
                        [--max-bytes N] [--extra "astralx options"] > manifest.tsv
"""
import argparse
import os
import re
import sys

ap = argparse.ArgumentParser()
ap.add_argument("setsdir")
ap.add_argument("--match", default="")
ap.add_argument("--skip", default="")
ap.add_argument("--S", default="S1,S2,S3")
ap.add_argument("--I", default="I2,I1,I4,I3")
ap.add_argument("--timeout", type=int, default=14400)
ap.add_argument("--max-bytes", type=int, default=0)
ap.add_argument("--extra", default="")
a = ap.parse_args()

sets = []
for sid in sorted(os.listdir(a.setsdir)):
    g = os.path.join(a.setsdir, sid, "genes.tre")
    if not os.path.isfile(g) or os.path.getsize(g) == 0:
        continue
    if a.match and not re.search(a.match, sid):
        continue
    if a.skip and re.search(a.skip, sid):
        continue
    size = os.path.getsize(g)
    if a.max_bytes and size > a.max_bytes:
        continue
    r = os.path.join(a.setsdir, sid, "ref.tre")
    sets.append((size, sid, os.path.abspath(g), os.path.abspath(r) if os.path.isfile(r) else "-"))

sets.sort()
out = sys.stdout
out.write("# id\tgenes\tref\tS\tI\ttimeout_s\textra\n")
for _, sid, g, r in sets:
    for s in a.S.split(","):
        for i in a.I.split(","):
            out.write(f"{sid}\t{g}\t{r}\t{s}\t{i}\t{a.timeout}\t{a.extra}\n")
