#!/usr/bin/env python3
# Correlate PSERN P25 voice (Whisper transcripts) with Seattle FD POCSAG pager dispatches.
#
# Both feeds are written by p340 on the SAME clock, so time-alignment is free:
#   - pages  : /var/log/flex/453900000.pocsag.log  (Seattle FD, '='-delimited: type, F-incident#,
#              address, units) -- UTC ISO timestamps
#   - voice  : ~/p25_live_results.jsonl            (PSERN Whisper transcripts w/ capture_epoch unix)
#
# A page is the INITIATING dispatch; the radio traffic FOLLOWS it. So for each Seattle-Fire page we
# look for Seattle-Fire-talkgroup voice in [t_page - WIN_PRE, t_page + WIN_POST] and score each
# candidate by time proximity + street-name overlap + unit-ID overlap. Output = CAD-anchored incident
# (typed, addressed, F-numbered) WITH its live radio narrative stitched in.
#
#   python3 p25_pager_correlate.py [hours_back]      (run on p340)
import sys, os, re, json, glob, gzip
from datetime import datetime, timezone

PAGE_LOG   = "/var/log/flex/453900000.pocsag.log"
P25_RESULTS= os.path.expanduser("~/p25_live_results.jsonl")
AGENCY_TAG = "Seattle Fire"     # P25 label suffix for SFD talkgroups (TG103-113)
WIN_PRE    = 60.0               # voice may slightly precede the page's log time
WIN_POST   = 600.0             # ...and run ~10 min into the incident
STOP = set("ave avenue st street way blvd boulevard dr drive rd road pl place ln lane ct court "
           "n s e w ne nw se sw north south east west apt suite ste".split())

def page_epoch(iso):           # "2026-06-21T04:26:21Z" -> unix seconds
    return datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()

def street_tokens(s):
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP and len(w) > 2}

def page_lines(base):
    """Current log + rotated .gz siblings (logrotate runs at midnight)."""
    for p in sorted(glob.glob(base + "*")):
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt", errors="replace") as fh:
            for line in fh:
                yield line

def parse_pages(path):
    out = []
    for line in page_lines(path):
        parts = line.rstrip("\n").split("|", 6)
        if len(parts) < 7: continue
        iso = parts[0].split(" ")[0]; body = parts[6]
        if body.startswith("Notification Only"): continue   # redundant dupe of the structured page
        fields = [f.strip() for f in body.split("=")]
        itype = re.sub(r"[-\s]+$", "", fields[1])[:24] if len(fields) > 1 else ""
        fnum = ""
        for f in fields:
            m = re.search(r"\bF(\d{6,})\b", f)
            if m: fnum = m.group(1); break
        addr = ""
        for f in fields[2:]:
            if re.match(r"^\d+\s+\S", f) and not re.match(r"^\d+[A-Z]?$", f):
                addr = re.sub(r"\s{2,}.*$", "", f).strip().rstrip(","); break
        units = sorted({u for f in fields
                        for u in re.findall(r"\b(?:E|M|A|L|B|R|H|TAC|MED|AID|LAD)\d{1,3}\b", f)})
        try: ep = page_epoch(iso)
        except ValueError: continue
        out.append({"epoch": ep, "iso": iso, "itype": itype, "fnum": fnum,
                    "addr": addr, "units": units, "stoks": street_tokens(addr), "body": body})
    return out

def load_voice(path, tag):
    out = []
    for line in open(path, errors="replace"):
        try: o = json.loads(line)
        except json.JSONDecodeError: continue
        if o.get("kind") != "voice" or not (o.get("transcript") or "").strip(): continue
        if tag not in (o.get("label") or ""): continue
        o["stoks"] = street_tokens(o["transcript"])
        o["utoks"] = set(re.findall(r"\b(?:engine|medic|ladder|aid|battalion)\s*\d+", o["transcript"].lower()))
        out.append(o)
    return out

def score(page, v):
    dt = v["capture_epoch"] - page["epoch"]
    if dt < -WIN_PRE or dt > WIN_POST: return None
    s = 1.0 - (abs(dt) / WIN_POST) * 0.5          # time proximity (0.5..1.0 in window)
    addr_hit = page["stoks"] & v["stoks"]
    if addr_hit: s += 2.0 * len(addr_hit)          # street-name overlap is the strong signal
    # unit overlap: page "E41" vs voice "engine 41"
    pnum = {re.sub(r"\D", "", u) for u in page["units"]}
    vnum = {re.sub(r"\D", "", u) for u in v["utoks"]}
    unit_hit = {n for n in pnum & vnum if n}
    if unit_hit: s += 1.5 * len(unit_hit)
    return {"dt": dt, "score": s, "addr_hit": sorted(addr_hit), "unit_hit": sorted(unit_hit), "v": v}

def dedup_incidents(pages):
    """Seattle FD re-pages the same F-number repeatedly (retransmits, escalations). Collapse to one
    incident per F-number: earliest dispatch time, union of units, the fullest address/type."""
    inc = {}
    for p in pages:
        key = p["fnum"] or ("h:" + str(int(p["epoch"] // 300)) + ":" + p["addr"])  # fallback: 5-min+addr
        g = inc.get(key)
        if not g:
            inc[key] = dict(p, units=set(p["units"])); continue
        g["epoch"] = min(g["epoch"], p["epoch"])
        g["units"] |= set(p["units"])
        if len(p["addr"]) > len(g["addr"]): g["addr"] = p["addr"]; g["stoks"] = p["stoks"]
        if len(p["itype"]) > len(g["itype"]): g["itype"] = p["itype"]
    for g in inc.values(): g["units"] = sorted(g["units"])
    return list(inc.values())

def main():
    pages = dedup_incidents(parse_pages(PAGE_LOG))
    voice = load_voice(P25_RESULTS, AGENCY_TAG)
    if voice:
        tmin = min(v["capture_epoch"] for v in voice) - WIN_PRE
        tmax = max(v["capture_epoch"] for v in voice) + WIN_POST
        pages = [p for p in pages if tmin <= p["epoch"] <= tmax]   # overlapping window only
    print("Seattle Fire correlation:  %d incidents (deduped, in voice window)   %d SFD voice transcripts\n"
          % (len(pages), len(voice)))
    linked = matched_voice = 0
    for p in sorted(pages, key=lambda x: x["epoch"]):
        cands = [c for c in (score(p, v) for v in voice) if c]
        cands = [c for c in cands if c["addr_hit"] or c["unit_hit"]]   # require a content hit, not just time
        seen = {}                                                      # dedup voice by (time, text)
        for c in sorted(cands, key=lambda x: -x["score"]):
            k = (round(c["v"]["capture_epoch"]), c["v"]["transcript"])
            if k not in seen: seen[k] = c
        cands = list(seen.values())
        if not cands: continue
        linked += 1; matched_voice += len(cands)
        when = datetime.fromtimestamp(p["epoch"], timezone.utc).astimezone().strftime("%H:%M:%S")
        u = (" units=" + ",".join(p["units"])) if p["units"] else ""
        f = (" F%s" % p["fnum"]) if p["fnum"] else ""
        print("[%s] %-22s %s%s%s" % (when, p["itype"], p["addr"] or "(no addr)", f, u))
        for c in sorted(cands, key=lambda x: x["dt"]):
            v = c["v"]; why = []
            if c["addr_hit"]: why.append("street:" + "/".join(c["addr_hit"]))
            if c["unit_hit"]: why.append("unit:" + "/".join(c["unit_hit"]))
            print("    +%4ds  %-26s %s   [%s]" % (
                int(c["dt"]), v["label"], v["transcript"][:80], ", ".join(why)))
        print()
    print("== %d incidents linked to voice (%d transcripts) of %d incidents, %d SFD voice =="
          % (linked, matched_voice, len(pages), len(voice)))

if __name__ == "__main__":
    main()
