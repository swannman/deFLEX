#!/usr/bin/env python3
"""Compare a production decode log with a shadow decode log of the same carrier.

    python3 tools/shadow_compare.py PROD_DIR SHADOW_DIR [--since ISO8601] [--show N]

Both directories hold <carrier>.flexdec.log / <carrier>.pocsag.log files written
by two decoders fed the same samples (start_receiver.py --shadow-core). For each
carrier present in both this reports how many pages each decoder logged, how
many they share, which pages only one of them logged, and how much earlier the
shadow decoder logged the shared ones.

Pages are matched on (capcode, text) -- for FLEX also the frame slot -- and, for
POCSAG, on being logged within MATCH_S seconds of each other, so a keep-alive
repeated every minute is not matched to its neighbour. Only lines logged after
both logs' first line (or --since) are compared, so a decoder that started later
is not penalised.
"""
import os
import sys
import glob
import gzip
import datetime
import collections

MATCH_S = 90


def read(path, since):
    out = []
    files = sorted(glob.glob(path + ".*.gz")) + sorted(p for p in glob.glob(path + ".[0-9]*") if not p.endswith(".gz")) + [path]
    for f in files:
        if not os.path.exists(f):
            continue
        op = gzip.open if f.endswith(".gz") else open
        with op(f, "rt", errors="replace") as fh:
            for line in fh:
                try:
                    ts, rest = line.rstrip("\n").split(" ", 1)
                    t = datetime.datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(
                        tzinfo=datetime.timezone.utc).timestamp()
                    p = rest.split("|", 6)
                    out.append(dict(t=t, slot=int(p[2]), tier=p[3], cap=int(p[4]), body=p[6]))
                except (ValueError, IndexError):
                    continue
    out.sort(key=lambda r: r["t"])
    return [r for r in out if r["t"] >= since]


def compare(name, prod, shad, flex, show):
    if not prod and not shad:
        return
    start = max(prod[0]["t"] if prod else 0, shad[0]["t"] if shad else 0)
    # the shadow decoder logs earlier, so give production time to log the newest pages
    end = min(prod[-1]["t"] if prod else 0, shad[-1]["t"] if shad else 0) - (90 if flex else 45)
    key = (lambda r: (r["slot"], r["cap"], r["body"])) if flex else (lambda r: (r["cap"], r["body"]))
    P = [r for r in prod if start <= r["t"] <= end + 120]
    S = [r for r in shad if start - 120 <= r["t"] <= end]
    by = collections.defaultdict(list)
    for r in S:
        by[key(r)].append(r)
    both = 0
    lead = []
    only_p = []
    used = set()
    for r in P:
        c = [x for x in by.get(key(r), []) if id(x) not in used and (flex or abs(x["t"] - r["t"]) <= MATCH_S)]
        if c:
            x = min(c, key=lambda x: abs(x["t"] - r["t"]))
            used.add(id(x))
            both += 1
            lead.append(r["t"] - x["t"])
        elif r["t"] <= end:
            only_p.append(r)
    only_s = [x for x in S if id(x) not in used and x["t"] >= start]
    hours = max(1e-9, (end - start) / 3600)
    print(f"\n== {name}  ({hours:.1f} h compared)")
    print(f"   production {both + len(only_p)} pages, shadow {both + len(only_s)} pages, shared {both}")
    print(f"   only production: {len(only_p)}    only shadow: {len(only_s)}")
    if lead:
        lead.sort()
        print(f"   shadow logs shared pages earlier by: median {lead[len(lead)//2]:.0f} s, "
              f"10th-90th pct {lead[len(lead)//10]:.0f}-{lead[(len(lead)*9)//10]:.0f} s")
    for tag, rows in (("only production", only_p), ("only shadow", only_s)):
        for r in rows[:show]:
            ts = datetime.datetime.fromtimestamp(r["t"], datetime.timezone.utc).strftime("%m-%d %H:%M:%S")
            print(f"     {tag}: {ts} cap {r['cap']} tier {r['tier']} {r['body'][:100]!r}")


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        print(__doc__)
        return 2
    since, show = 0.0, 5
    for i, a in enumerate(argv):
        if a == "--since":
            since = datetime.datetime.fromisoformat(argv[i + 1].replace("Z", "+00:00")).timestamp()
        if a == "--show":
            show = int(argv[i + 1])
    args = [a for a in argv[1:] if not a.startswith("--") and a not in (argv[argv.index("--since") + 1] if "--since" in argv else None, argv[argv.index("--show") + 1] if "--show" in argv else None)]
    prod_dir, shad_dir = args
    for sp in sorted(glob.glob(os.path.join(shad_dir, "*.log"))):
        base = os.path.basename(sp)
        pp = os.path.join(prod_dir, base)
        if os.path.exists(pp):
            compare(base, read(pp, since), read(sp, since), "flexdec" in base, show)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
