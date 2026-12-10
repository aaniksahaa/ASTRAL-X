#!/usr/bin/env python3
"""Flatten a grid.sh output directory into one table (one row per run).

usage: collect.py <grid-outdir> [--manifest M ...] [--sets DIR ...] > runs.tsv

Per run: the grid.sh results.tsv columns, every [autoconf] profile field
(prefixed in_, work_, hw_), per-phase time and peak RAM/VRAM (pN_ms, pN_ram,
pN_vram), weight-table and kernel times, search-space sizes, the failure
reason, a canonical hash of the output topology (identical across
intersection methods if they agree) and its RF distance to the reference tree
(ref.tre of the set, taken from the manifests or <sets>/<id>/ref.tre).
RF is computed on the taxa the two trees share, both treated as unrooted:
fn = |ref - est| / |ref|, fp = |est - ref| / |est|.
"""
import argparse
import csv
import hashlib
import os
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
KV = re.compile(r'(\w+)=("[^"]*"|\S+)')


def read_newick(path):
    with open(path) as f:
        s = f.read()
    s = s.strip()
    if not s:
        return None
    s = s.split(";")[0]
    return s


TOK = re.compile(r"\(|\)|,|'[^']*'|[^(),:;\[\]]+|:[^(),;\[\]]*|\[[^\]]*\]")


def tokens(nwk):
    """Structure tokens and leaf names; branch lengths, comments and internal
    node labels (support values) are dropped.  Leaves are ('L', name)."""
    out = []
    after_close = False
    for t in TOK.findall(nwk):
        if t in "(),":
            out.append(t)
            after_close = t == ")"
        elif t[0] in ":[":
            continue
        else:
            name = t.strip().strip("'")
            if name and not after_close:
                out.append(("L", name))
            after_close = False
    return out


def leaf_names(toks):
    return [t[1] for t in toks if isinstance(t, tuple)]


def bipartitions(toks, idx):
    """Non-trivial bipartitions over the taxa in idx (name -> bit), each as an
    int bitmask of the side without taxon bit 0; trees read as unrooted."""
    n = len(idx)
    full = (1 << n) - 1
    stack = [0]
    clusters = []
    for t in toks:
        if t == "(":
            stack.append(0)
        elif t == ")":
            c = stack.pop()
            clusters.append(c)
            stack[-1] |= c
        elif isinstance(t, tuple):
            b = idx.get(t[1])
            if b is not None:
                stack[-1] |= 1 << b
    out = set()
    if n < 4:
        return out
    for c in clusters:
        k = bin(c).count("1")
        if k < 2 or k > n - 2:
            continue
        out.add(full ^ c if c & 1 else c)
    return out


def rf(est_path, ref_path):
    est = read_newick(est_path)
    ref = read_newick(ref_path)
    if not est or not ref:
        return None
    te, tr = tokens(est), tokens(ref)
    common = sorted(set(leaf_names(te)) & set(leaf_names(tr)))
    idx = {name: i for i, name in enumerate(common)}
    be, br = bipartitions(te, idx), bipartitions(tr, idx)
    if not br or not be:
        return None
    return len(br - be) / len(br), len(be - br) / len(be), len(common)


def topo_hash(path):
    nwk = read_newick(path)
    if not nwk:
        return ""
    t = tokens(nwk)
    idx = {name: i for i, name in enumerate(sorted(set(leaf_names(t))))}
    h = hashlib.sha1()
    for side in sorted(bipartitions(t, idx)):
        h.update(format(side, "x").encode())
        h.update(b"|")
    return h.hexdigest()[:16]


def parse_log(path):
    r = {}
    if not os.path.isfile(path):
        return r
    phase = None
    kernel = {"": 0, "fs_": 0}
    nkernel = {"": 0, "fs_": 0}
    with open(path, errors="replace") as f:
        for raw in f:
            line = ANSI.sub("", raw).rstrip("\n")
            # Phase 8 (final scoring) runs a second, much smaller weight
            # computation; its fields get the fs_ prefix so they never
            # overwrite the Phase-6 ones the models are fitted on.
            fs = "fs_" if phase == "p8" else ""
            if "[autoconf]" in line:
                m = re.search(r"\[autoconf\] (\w+) (.*)", line)
                if m:
                    pre = {"input": "in_", "work": "work_", "hardware": "hw_",
                           "consensus": "cons_"}.get(m.group(1))
                    if pre:
                        if pre == "work_":
                            pre = fs + pre
                        for k, v in KV.findall(m.group(2)):
                            r[pre + k] = v.strip('"')
                    elif m.group(1).startswith("method"):
                        for k, v in KV.findall(line.split("[autoconf]")[1]):
                            r[fs + "sel_" + k] = v
                continue
            m = re.search(r"Search space \(auto\): (S\d)", line)
            if m:
                r["auto_S"] = m.group(1)
            m = re.search(r"Intersection method \(auto\): (I\d)", line)
            if m:
                r[fs + "auto_I"] = m.group(1)
            m = re.search(r"prefix mode : (\w+).*maxLeafCount=(\d+), shared/block=([\d.]+) KB", line)
            if m and not fs:
                r["ps_mode"] = m.group(1); r["ps_shared_kb"] = float(m.group(3))
            m = re.search(r"▶\s+Phase ([\w.]+)", line)
            if m:
                # "Phase 3.5" -> p3_5 (it used to be folded into p3)
                phase = "p" + m.group(1).lower().replace(".", "_")
                continue
            m = re.search(r"✓\s+(\d+) ms", line)
            if m and phase:
                r[phase + "_ms"] = int(m.group(1))
                continue
            m = re.search(r"peak RAM \(this step\): (\d+) MiB", line)
            if m and phase:
                r[phase + "_ram"] = int(m.group(1))
            m = re.search(r"peak VRAM \(this step\): (\d+) MiB", line)
            if m and phase:
                r[phase + "_vram"] = int(m.group(1))
            m = re.search(r"kernel returned in (\d+) ms", line)
            if m:
                kernel[fs] += int(m.group(1)); nkernel[fs] += 1
            m = re.search(r"Weight table: (\d+) splits scored \[(\w+)\].* in (\d+) ms", line)
            if m:
                r[fs + "wt_splits"] = int(m.group(1)); r[fs + "wt_acc"] = m.group(2)
                r[fs + "wt_ms"] = int(m.group(3))
            m = re.search(r"Weight table: (GPU|CPU) path \(([^)]*)\)", line)
            if m:
                r[fs + "wt_path"] = m.group(1) + ":" + m.group(2)
            m = re.search(r"Cluster extraction: (\d+) candidates -> (\d+) unique clusters", line)
            if m:
                r["clusters"] = int(m.group(2))
            m = re.search(r"Partition extraction: (\d+) candidates -> (\d+) unique tripartitions", line)
            if m:
                r["tripartitions"] = int(m.group(2))
            m = re.search(r"DP table: (\d+) clusters with splits, (\d+) unique splits", line)
            if m:
                r["local_splits"] = int(m.group(2))
            m = re.search(r"Cross-tree transitions.*\+(\d+) splits \((\d+) total\)", line)
            if m:
                r["cross_splits"] = int(m.group(1))
            m = re.search(r"Greedy consensus polytomy phase: .*= (\d+) unique \((\d+) ms\)", line)
            if m:
                r["cons_emissions"] = int(m.group(1)); r["cons_resolve_ms"] = int(m.group(2))
            m = re.search(r"Consensus emission → X: (\d+) already in X \(tier-1\), (\d+) synthesized", line)
            if m:
                r["cons_tier1"] = int(m.group(1)); r["cons_tier2"] = int(m.group(2))
            m = re.search(r"\] Total time: (\d+) ms", line)
            if m:
                r["total_ms"] = int(m.group(1))
            m = re.search(r"^Failure: (.*)", line)
            if m:
                r["failure"] = m.group(1).strip()
            if "OutOfMemoryError" in line and "failure" not in r:
                r["failure"] = "OutOfMemoryError"
            if re.search(r"CUDA error|cudaError|out of memory", line, re.I) and "failure" not in r:
                r["failure"] = line.strip()[:120]
    for fs in ("", "fs_"):
        if nkernel[fs]:
            r[fs + "kernel_ms"] = kernel[fs]; r[fs + "kernel_calls"] = nkernel[fs]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--manifest", action="append", default=[])
    ap.add_argument("--sets", action="append", default=[])
    ap.add_argument("--no-rf", action="store_true")
    a = ap.parse_args()

    refs = {}
    for mf in a.manifest:
        with open(mf) as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                p = line.rstrip("\n").split("\t")
                if len(p) >= 3 and p[2] != "-":
                    refs[p[0]] = p[2]

    def ref_of(sid):
        if sid in refs:
            return refs[sid]
        for d in a.sets:
            p = os.path.join(d, sid, "ref.tre")
            if os.path.isfile(p):
                return p
        return None

    res = os.path.join(a.outdir, "results.tsv")
    rows = []
    with open(res) as f:
        rd = csv.DictReader(f, delimiter="\t")
        for row in rd:
            d = os.path.join(a.outdir, "runs", row["id"], f'{row["S"]}-{row["I"]}')
            row.update(parse_log(os.path.join(d, "log.txt")))
            out = os.path.join(d, "out.tre")
            ok = row["exit"] == "0" and os.path.isfile(out) and os.path.getsize(out) > 0
            row["topo"] = topo_hash(out) if ok else ""
            ref = ref_of(row["id"])
            if ok and ref and not a.no_rf:
                try:
                    v = rf(out, ref)
                except Exception as e:  # noqa: BLE001
                    v = None
                    row["rf_error"] = str(e)[:80]
                if v:
                    row["rf_fn"], row["rf_fp"], row["rf_taxa"] = f"{v[0]:.6f}", f"{v[1]:.6f}", v[2]
            rows.append(row)

    base = ["host", "id", "S", "I", "exit", "timeout", "wall_s", "maxrss_mb", "summary_s",
            "summary_cpu_mib", "summary_gpu_mib", "qscore", "gpu_other", "load1", "threads",
            "start_utc", "topo", "rf_fn", "rf_fp", "rf_taxa", "failure"]
    extra = sorted({k for r in rows for k in r} - set(base))
    w = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    w.writerow(base + extra)
    for r in rows:
        w.writerow([r.get(k, "") for k in base + extra])


if __name__ == "__main__":
    sys.setrecursionlimit(100000)
    main()
