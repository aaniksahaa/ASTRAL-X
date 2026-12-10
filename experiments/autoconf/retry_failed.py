#!/usr/bin/env python3
"""Re-queue failed grid runs whose log matches a pattern.

usage: retry_failed.py <grid-outdir> <manifest> --match REGEX [--dry-run] > retry.tsv

For every results.tsv row with a non-zero exit whose log.txt matches REGEX:
the run directory is renamed to <S-I>.failed-<timestamp> (kept for reference),
the row is removed from results.tsv (a backup is written first), and the
manifest line for that (id, S, I) is printed, ready for grid.sh.  The rewrite
of results.tsv happens under the benchmark lock that grid.sh holds while it
runs and records a job, so a running grid never appends concurrently.
"""
import argparse
import fcntl
import os
import re
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("manifest")
ap.add_argument("--match", required=True)
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--lock", default=os.environ.get("ASTRALX_BENCH_LOCK",
                                                 os.path.expanduser("~/.astralx-bench.lock")))
a = ap.parse_args()

pat = re.compile(a.match)
man = {}
with open(a.manifest) as f:
    for line in f:
        if line.startswith("#") or not line.strip():
            continue
        p = line.rstrip("\n").split("\t")
        man[(p[0], p[3], p[4])] = line.rstrip("\n")

res = os.path.join(a.outdir, "results.tsv")
with open(a.lock, "a") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    with open(res) as f:
        lines = f.read().splitlines()
    header, rows = lines[0], lines[1:]
    cols = header.split("\t")
    ix = {c: i for i, c in enumerate(cols)}
    keep, redo = [], []
    for line in rows:
        p = line.split("\t")
        key = (p[ix["id"]], p[ix["S"]], p[ix["I"]])
        run = os.path.join(a.outdir, "runs", key[0], f"{key[1]}-{key[2]}")
        log = os.path.join(run, "log.txt")
        hit = False
        if p[ix["exit"]] != "0" and os.path.isfile(log):
            with open(log, errors="replace") as lf:
                hit = bool(pat.search(lf.read()))
        if hit and key in man:
            redo.append((key, run))
        else:
            keep.append(line)
    if not a.dry_run and redo:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        with open(res + ".bak-" + stamp, "w") as f:
            f.write("\n".join(lines) + "\n")
        for _, run in redo:
            os.rename(run, run + ".failed-" + stamp)
        tmp = res + ".tmp"
        with open(tmp, "w") as f:
            f.write("\n".join([header] + keep) + "\n")
        os.replace(tmp, res)
    fcntl.flock(lk, fcntl.LOCK_UN)

for key, _ in redo:
    print(man[key])
print(f"{len(redo)} run(s) re-queued{' (dry run)' if a.dry_run else ''}", file=sys.stderr)
