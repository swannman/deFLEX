#!/usr/bin/env python3
"""Compare a production decode log with a shadow decode log of the same carrier.

    python3 tools/shadow_compare.py PROD_DIR SHADOW_DIR [--since ISO8601] [--show N]

Both directories hold <carrier>.flexdec.log / <carrier>.pocsag.log files written
by two decoders fed the same samples (start_receiver.py --shadow-core). For each
carrier present in both this reports how many pages each decoder logged, how
many they share, which pages only one of them logged, and how much earlier the
shadow decoder logged the shared ones.

Pages are matched on capcode and on being logged within MATCH_S seconds of each
other (for FLEX also on the frame slot), so a keep-alive repeated every minute
is not matched to its neighbour. A matched pair either has identical text or is
reported as "text differs", with which side is longer and which is less garbled. Only lines logged after
both logs' first line (or --since) are compared, so a decoder that started later
is not penalised.
"""
import os
import sys
import glob
import gzip
import datetime
import difflib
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


def noise(body):
    """Fraction of characters that are not letters, digits, spaces or common
    punctuation -- a rough garble indicator for comparing two decodes."""
    if not body:
        return 0.0
    ok = sum(1 for c in body if c.isalnum() or c in " .,:;/-()#@=*'&+_")
    return 1.0 - ok / len(body)


def compare(name, prod, shad, flex, show):
    if not prod and not shad:
        return
    start = max(prod[0]["t"] if prod else 0, shad[0]["t"] if shad else 0)
    # the shadow decoder may log earlier, so give production time to log the newest pages
    end = min(prod[-1]["t"] if prod else 0, shad[-1]["t"] if shad else 0) - (90 if flex else 45)
    P = [r for r in prod if start <= r["t"] <= end + 120]
    S = [r for r in shad if start - 120 <= r["t"] <= end]
    by = collections.defaultdict(list)
    for r in S:
        by[r["cap"]].append(r)
    same, differ, lead, only_p = [], [], [], []
    used = set()
    for r in P:
        c = [x for x in by.get(r["cap"], []) if id(x) not in used and abs(x["t"] - r["t"]) <= MATCH_S
             and (not flex or x["slot"] == r["slot"])]
        exact = [x for x in c if x["body"] == r["body"]]
        if exact:
            x = min(exact, key=lambda x: abs(x["t"] - r["t"]))
            same.append((r, x))
        else:
            # compare over the shorter text's length, so a truncated decode still pairs up
            n = lambda x: max(8, min(len(x["body"]), len(r["body"])))
            c = [(difflib.SequenceMatcher(None, x["body"][:n(x)], r["body"][:n(x)]).ratio(), x) for x in c]
            c = [k for k in c if k[0] >= 0.5]
            if not c:
                if r["t"] <= end:
                    only_p.append(r)
                continue
            x = max(c, key=lambda k: k[0])[1]
            differ.append((r, x))
        used.add(id(x))
        lead.append(r["t"] - x["t"])
    only_s = [x for x in S if id(x) not in used and x["t"] >= start]
    hours = max(1e-9, (end - start) / 3600)
    np_, ns_ = len(same) + len(differ) + len(only_p), len(same) + len(differ) + len(only_s)
    print(f"\n== {name}  ({hours:.1f} h compared)")
    print(f"   production {np_} pages, shadow {ns_} pages")
    print(f"   same text: {len(same)}   same page, text differs: {len(differ)}   "
          f"only production: {len(only_p)}   only shadow: {len(only_s)}")
    if differ:
        longer = sum(len(x["body"]) > len(r["body"]) for r, x in differ)
        shorter = sum(len(x["body"]) < len(r["body"]) for r, x in differ)
        cleaner = sum(noise(x["body"]) < noise(r["body"]) for r, x in differ)
        dirtier = sum(noise(x["body"]) > noise(r["body"]) for r, x in differ)
        print(f"   where text differs, shadow is longer in {longer} / shorter in {shorter}; "
              f"cleaner in {cleaner} / more garbled in {dirtier}")
    if lead:
        lead.sort()
        print(f"   shadow logs matched pages earlier by: median {lead[len(lead)//2]:.0f} s, "
              f"10th-90th pct {lead[len(lead)//10]:.0f} to {lead[(len(lead)*9)//10]:.0f} s")
    stamp = lambda r: datetime.datetime.fromtimestamp(r["t"], datetime.timezone.utc).strftime("%m-%d %H:%M:%S")
    for r, x in differ[:show]:
        print(f"     differs  {stamp(r)} cap {r['cap']}\n        prod   {r['body'][:110]!r}\n        shadow {x['body'][:110]!r}")
    for tag, rows in (("only production", only_p), ("only shadow", only_s)):
        for r in rows[:show]:
            print(f"     {tag}: {stamp(r)} cap {r['cap']} tier {r['tier']} {r['body'][:100]!r}")


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prod_dir")
    ap.add_argument("shadow_dir")
    ap.add_argument("--since", help="only compare lines logged at or after this UTC time (ISO 8601)")
    ap.add_argument("--show", type=int, default=5, help="examples to print per category")
    a = ap.parse_args(argv[1:])
    since = (datetime.datetime.fromisoformat(a.since.replace("Z", "+00:00")).timestamp() if a.since else 0.0)
    for sp in sorted(glob.glob(os.path.join(a.shadow_dir, "*.log"))):
        base = os.path.basename(sp)
        pp = os.path.join(a.prod_dir, base)
        if os.path.exists(pp):
            compare(base, read(pp, since), read(sp, since), "flexdec" in base, a.show)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
