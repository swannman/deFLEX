#!/usr/bin/env python3
# Build a radio-ID -> apparatus/unit map for PSERN fire, AGENCY-SCOPED to kill cross-agency noise.
#
# The earlier version correlated Seattle FD pages against ALL fire TGs, so NORCOM/ValleyCom radios got
# matched to Seattle units by mere temporal coincidence (dense pages + sparse grants). Fix: each agency
# only correlates ITS OWN pages against ITS OWN talkgroups.
#
# Two signals per agency:
#  (1) VOICE SELF-ID  - a transcript on src=R (whose TG belongs to the agency) saying "Engine 105"
#      -> R is probably E105. Direct, but starved when fire transcripts come back empty.
#  (2) PAGE CO-OCCURRENCE - the agency's CAD pages name units; the RIDs transmitting on the agency's
#      fire TGs in the incident window are candidates -> lift over many incidents.
#
# Agencies (PSERN King-County fire that we actually receive):
#  - Seattle Fire     : 453.900 pages ('='-delimited), TGs 103/105/109/111/113
#  - NORCOM/Eastside  : 152.0075 pages ('*FTAC - N*' semicolon format: type;FTAC;loc;addr;UNIT;lat;lon),
#                       TGs 1387(FTAC2)/1389(FTAC1)/1393/1399.  (Snohomish '<<FIRE TAC' pages on the same
#                       pager are a DIFFERENT radio system, not on PSERN -> excluded.)
#
# Inputs (p340): ~/p25_live_grants.jsonl, ~/p25_live_results.jsonl, /var/log/flex/*.pocsag.log[.gz].
# Output: ~/p25_rid_unit_map.json + readable per-agency tables.
import os, re, json, bisect, glob, gzip
from collections import defaultdict, Counter
from datetime import datetime, timezone

GRANTS  = os.path.expanduser("~/p25_live_grants.jsonl")
RESULTS = os.path.expanduser("~/p25_live_results.jsonl")
OUT     = os.path.expanduser("~/p25_rid_unit_map.json")
WIN_PRE, WIN_POST = 60.0, 600.0

# apparatus tokens, both Seattle (E41,M1) and NORCOM zoned (E105,A164,MSO21,KCE144,AIR15,TR21)
UNIT_TOK = re.compile(r"\b(?:KC[A-Z]|MSO|AIR|TR|CH|BR|[EMABLRTD])\d{1,3}\b")
WORD2L = {"engine":"E","medic":"M","ladder":"L","truck":"T","aid":"A","battalion":"B","rescue":"R"}
SELF_RE = re.compile(r"\b(engine|medic|ladder|truck|aid|battalion|rescue)\s+(\d{1,3})\b", re.I)

def page_lines(base):
    """current log + rotated .gz siblings (logrotate runs at midnight)."""
    for p in sorted(glob.glob(base + "*")):
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt", errors="replace") as fh:
            for line in fh:
                yield line

def page_epoch(iso):
    return datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()

def _split(line):
    p = line.rstrip("\n").split("|", 6)
    if len(p) < 7: return None
    try: return page_epoch(p[0].split(" ")[0]), p[6]
    except ValueError: return None

def parse_seattle(base):
    for r in (_split(l) for l in page_lines(base)):
        if not r: continue
        ep, body = r
        if body.startswith("Notification Only"): continue
        units = {u for f in body.split("=") for u in UNIT_TOK.findall(f)}
        if units: yield {"epoch": ep, "units": sorted(units)}

def parse_norcom(base):
    for r in (_split(l) for l in page_lines(base)):
        if not r: continue
        ep, body = r
        if "*FTAC" not in body: continue          # Eastside-King FTAC only (skip Snohomish/keep-alive)
        f = [x.strip() for x in body.split(";")]
        if len(f) < 5: continue
        units = set(UNIT_TOK.findall(f[4]))        # 5th field = paged unit(s)
        if units: yield {"epoch": ep, "units": sorted(units)}

AGENCIES = [
    {"name": "Seattle Fire",    "pagelog": "/var/log/flex/453900000.pocsag.log",
     "tgs": {103, 105, 109, 111, 113},           "parser": parse_seattle},
    {"name": "NORCOM/Eastside", "pagelog": "/var/log/flex/152007500.pocsag.log",
     "tgs": {1387, 1389, 1393, 1399},             "parser": parse_norcom},
]

def loadl(path):
    if not os.path.exists(path): return []
    out = []
    for l in open(path, errors="replace"):
        try: out.append(json.loads(l))
        except json.JSONDecodeError: pass
    return out

def units_in_text(t):
    return {WORD2L[w.lower()] + n for w, n in SELF_RE.findall(t or "")}

def build_agency(ag, grants, voice):
    tgs = ag["tgs"]
    # signal 1: voice self-ID on this agency's TGs
    self_id = defaultdict(Counter)
    for o in voice:
        if o.get("kind") != "voice" or not o.get("src") or o.get("tg") not in tgs: continue
        for u in units_in_text(o.get("transcript")):
            self_id[o["src"]][u] += 1
    # signal 2: page co-occurrence, this agency's pages x this agency's grants
    agr = sorted((g for g in grants if g.get("src") and g.get("tg") in tgs), key=lambda g: g["te"])
    times = [g["te"] for g in agr]
    pages = list(ag["parser"](ag["pagelog"]))
    cooc = defaultdict(Counter); rid_tot = Counter(); unit_tot = Counter(); npair = 0
    for pg in pages:
        lo = bisect.bisect_left(times, pg["epoch"] - WIN_PRE)
        hi = bisect.bisect_right(times, pg["epoch"] + WIN_POST)
        rids = {agr[i]["src"] for i in range(lo, hi)}
        for rid in rids:
            for u in pg["units"]:
                cooc[rid][u] += 1; rid_tot[rid] += 1; unit_tot[u] += 1; npair += 1
    def lift(rid, u):
        exp = rid_tot[rid] * unit_tot[u] / npair if npair else 0
        return cooc[rid][u] / exp if exp else 0.0
    rid_tgs = defaultdict(set)
    for g in agr: rid_tgs[g["src"]].add(g["tg"])
    out = {}
    for rid in set(self_id) | set(cooc):
        cand = Counter()
        for u, c in self_id[rid].items(): cand[u] += 3 * c
        for u in cooc[rid]:               cand[u] += lift(rid, u)
        if not cand: continue
        u, score = cand.most_common(1)[0]
        out[str(rid)] = {"agency": ag["name"], "unit": u, "score": round(score, 2),
                         "self_id": self_id[rid][u], "cooc": cooc[rid][u],
                         "lift": round(lift(rid, u), 2), "tgs": sorted(rid_tgs[rid])}
    nsid = sum(sum(c.values()) for c in self_id.values())
    return out, len(pages), len(agr), nsid

def main():
    grants = loadl(GRANTS)
    voice  = loadl(RESULTS)
    full = {}
    for ag in AGENCIES:
        out, npages, ngrants, nsid = build_agency(ag, grants, voice)
        full.update(out)
        print("== %-16s ==  %d RIDs proposed  (%d pages, %d agency grants, %d self-IDs)"
              % (ag["name"], len(out), npages, ngrants, nsid))
        for rid, d in sorted(out.items(), key=lambda kv: -kv[1]["score"])[:20]:
            print("   %-9s %-7s score %6.2f  self_id %d  lift %4.1f  tgs %s"
                  % (rid, d["unit"], d["score"], d["self_id"], d["lift"], d["tgs"]))
        print()
    json.dump(full, open(OUT, "w"), indent=0)
    print("total %d RIDs -> %s" % (len(full), OUT))

if __name__ == "__main__":
    main()
