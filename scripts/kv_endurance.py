#!/usr/bin/env python3
"""How long does an SSD last as a KV cache for LLM serving?

Replays an LLM request trace through a DRAM + SSD KV cache (tools/kv_trace.py),
feeds the SSD writes to ftlsim, and turns the measured WAF into a lifetime.

  python3 scripts/kv_endurance.py qwen qwen_traceA_blksz_16.jsonl
  python3 scripts/kv_endurance.py cc traces.jsonl

The flash budget comes from the Micron 7450 spec (Table 3, Total Bytes Written),
which rates the same drive for two workloads:
                      4K random   128K sequential   ratio
  PRO 960 GB (1 DWPD)   1700 TB           6400 TB    3.76
  MAX 800 GB (3 DWPD)   4300 TB           7800 TB    1.81
Sequential writes have a WAF of about 1, so the sequential figure is what the
flash itself can take, and the ratio is the WAF behind the 4K random rating.
Each drive's spare space (op) is set so that ftlsim gives that same WAF for
4K random writes (0.17 -> 3.74, 0.46 -> 1.81).

  life_waf1    4K random rating / host writes, i.e. WAF taken as 1
  life         sequential rating / (host writes x simulated WAF)

The "ratio" group drops the Micron numbers: it sweeps the sequential / random
ratio itself, so any drive whose spec lists both can be looked up. Its days are
for a drive rated at 1 drive write per day for 5 years.
Output: results/kv/<name>.csv; converted traces are kept in results/kv/traces.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "results", "kv")
TOOL = os.path.join(ROOT, "tools", "kv_trace.py")
MODELS = ["dense", "qwen3.5-27b", "kimi-k3"]
# op, then rated and sequential endurance in drive writes
DRIVES = {
    "1dwpd": (0.17, 1700 / 0.96, 6400 / 0.96),
    "3dwpd": (0.46, 4300 / 0.8, 7800 / 0.8),
    # The label's 7% taken literally: less spare space than the spec implies.
    "1dwpd-7%": (0.07, 1700 / 0.96, 6400 / 0.96),
}
WARMUP, MEASURE = 2, 8  # drive writes; a trace is repeated until it has 6
GROUPS = ("main", "ru", "space", "gc", "size", "ratio")
RATIOS = (1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7)


def cases(group):
    """(cache settings, drive settings) pairs of one experiment."""
    base = dict(policy="writeback", evict="lru", util=1.0, trim=False, ssd_gb=1000)
    out = []
    for m in MODELS:
        def add(cache=None, m=m, drives=("1dwpd", "3dwpd"), **d):
            for name in drives:
                out.append(({**base, "model": m, **(cache or {})},
                            {"drive": name, "ru_gb": 3, "gc": "greedy", "placement": "none", **d}))
        if group == "main":
            for policy in ("writeback", "by-type"):
                add(dict(policy=policy), drives=tuple(DRIVES))
                add(dict(policy=policy, evict="ring"))
        elif group == "ru":  # superblock size
            for ru in (1, 6):
                add(ru_gb=ru)
        elif group == "space":
            add(dict(trim=True))
            for trim in (False, True):
                add(dict(util=0.9, trim=trim))
        elif group == "gc":
            add(gc="cost-benefit")
            add(placement="sepbit")
            add(gc="cost-benefit", placement="sepbit")
        elif group == "ratio":
            add(drives=[f"ratio-{r}" for r in RATIOS])
        elif group == "size":
            for gb in (2000, 4000):
                add(dict(ssd_gb=gb))
    return out


def trace_name(prefix, c):
    return "-".join(str(x) for x in (prefix, c["model"], c["policy"], c["evict"], f"u{c['util']}",
                                     "trim" if c["trim"] else "notrim", f"{c['ssd_gb']}gb"))


def convert(compact, prefix, c):
    path = os.path.join(OUT, "traces", trace_name(prefix, c) + ".csv")
    meta = path + ".json"
    if not os.path.exists(meta):
        cmd = [sys.executable, TOOL, "run", compact, "-o", path, "--drive-writes", str(WARMUP + 4),
               "--emit-drive-writes", str(WARMUP + MEASURE)]
        for k in ("model", "policy", "evict", "util", "ssd_gb"):
            cmd += ["--" + k.replace("_", "-"), str(c[k])]
        if c["trim"]:
            cmd.append("--trim")
        info = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True).stdout
        with open(meta, "w") as f:
            f.write(info)
    with open(meta) as f:
        return path, json.load(f)


def sim(*args):
    r = subprocess.run([os.path.join(ROOT, "build", "ftlsim"), *map(str, args)],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{' '.join(map(str, args))}: {r.stderr.strip()}")
    return json.loads(r.stdout)


def rating_waf(job):
    """WAF of the workloads behind endurance ratings, 1 TB drive, 3 GB superblocks."""
    workload, op = job
    return sim(f"--workload={workload}", "--ppb=512", f"--blocks={round(1000 * (1 + op) / 3) + 1}",
               f"--op={op}", "--warmup=3", "--writes=3")["waf"]


def ratio_drive(ratio):
    """Drive whose 4K random WAF is `ratio`: bisects the spare space."""
    lo, hi = 0.06, 1.2
    for _ in range(9):
        mid = (lo * hi) ** 0.5
        if rating_waf(("uniform", mid)) > ratio:
            lo = mid
        else:
            hi = mid
    return round((lo * hi) ** 0.5, 4), 5 * 365, 5 * 365 * ratio


def kv_run(path, info, d):
    op = DRIVES[d["drive"]][0]
    ppb = round(d["ru_gb"] * 1e9 / info["page_size"])
    # Size the drive from the pages the cache uses, so user capacity is never short.
    blocks = int(info["ssd_pages"] * (1 + op) / ppb) + 2
    return sim(f"--trace={path}", f"--page-size={info['page_size']}", f"--ppb={ppb}",
               f"--blocks={blocks}", f"--op={op}", f"--gc={d['gc']}",
               f"--placement={d['placement']}", f"--trace-warmup={WARMUP}", "--wear-aware")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("format", choices=["qwen", "cc"])
    ap.add_argument("trace")
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--models", help="comma-separated subset")
    ap.add_argument("--jobs", type=int, default=6, help="parallel runs, up to ~2 GB each")
    a = ap.parse_args()
    if a.models:
        MODELS[:] = a.models.split(",")
    os.makedirs(os.path.join(OUT, "traces"), exist_ok=True)
    compact = os.path.join(OUT, "traces", a.format + ".compact")
    if not os.path.exists(compact):
        subprocess.run([sys.executable, TOOL, "prep", a.format, a.trace, compact + ".tmp"], check=True)
        os.replace(compact + ".tmp", compact)
    groups = a.groups.split(",")
    todo = [(g, c, d) for g in groups for c, d in cases(g)]

    with ThreadPoolExecutor(a.jobs) as pool:
        uniq = {trace_name(a.format, c): c for _, c, _ in todo}
        traces = dict(zip(uniq, pool.map(lambda c: convert(compact, a.format, c), uniq.values())))
        if "ratio" in groups:
            for r, drive in zip(RATIOS, pool.map(ratio_drive, RATIOS)):
                DRIVES[f"ratio-{r}"] = drive
        if "main" in groups:
            jobs = [(w, d) for w in ("uniform", "jesd219") for d in DRIVES if not d.startswith("ratio")]
            wafs = pool.map(rating_waf, [(w, DRIVES[d][0]) for w, d in jobs])
            print("WAF of the rating workloads:",
                  ", ".join(f"{w} {d} {x:.2f}" for (w, d), x in zip(jobs, wafs)))

        def row(job):
            g, c, d = job
            path, info = traces[trace_name(a.format, c)]
            r = kv_run(path, info, d)
            op, rated, flash = DRIVES[d["drive"]]
            per_day = info["drive_writes_per_day"]
            return dict(group=g, **c, **d, op=op, miss=info["miss_ratio"], loops=info["loops"],
                        kv_tb=info["kv_tb"], state_tb=info["state_tb"], dwpd=per_day,
                        waf=round(r["waf"], 3), erase_max=r["erase_max"], erase_mean=r["erase_mean"],
                        life_waf1_days=round(rated / per_day, 1),
                        life_days=round(flash / (per_day * r["waf"]), 1),
                        ratio=round(flash / rated / r["waf"], 2))

        rows = list(pool.map(row, todo))
    out = os.path.join(OUT, a.format + ".csv")
    old = []
    if os.path.exists(out):  # keep what was not rerun
        with open(out) as f:
            old = [r for r in csv.DictReader(f) if r["group"] not in groups or r["model"] not in MODELS]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(old + rows)
    cols = [k for k in rows[0] if k not in ("erase_max", "erase_mean")]
    print(*cols, sep=",")
    for r in rows:
        print(*(r[k] for k in cols), sep=",")


if __name__ == "__main__":
    main()
