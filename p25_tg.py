#!/usr/bin/env python3
# Talkgroup alias DB + monitoring filter for the live decoder. Labels each call with its
# RadioReference-derived alias/department/service and decides whether to capture it. RR is
# incomplete, so the filter KEEPS unknown TGs (they get auto-logged to ~/p25_discovered_tgs.json
# for you to identify) -- we'd rather discover a mislabeled public-safety call than silently drop it.
import os, json
_HERE=os.path.dirname(os.path.abspath(__file__))
_DB=None
def db():
    global _DB
    if _DB is None:
        try: _DB={int(k):v for k,v in json.load(open(os.path.join(_HERE,"p25_talkgroups.json")))["talkgroups"].items()}
        except Exception: _DB={}
    return _DB
def lookup(tg): return db().get(int(tg))
def label(tg):
    e=lookup(tg)
    return "%s / %s"%(e["alias"],e["dept"]) if e else "unknown TG%d"%int(tg)
def svc(tg):
    e=lookup(tg); return e.get("svc") if e else None

PUBSAFETY={"fire","fire_tac","ems","law","law_tac"}
def want(tg, mode="pubsafety"):
    """mode: 'all' = every TG; 'pubsafety' = fire/ems/law + UNKNOWN (skip known transit/publicworks/
    corrections); 'known' = only DB-labeled TGs. Unknowns kept under 'pubsafety' so RR gaps aren't
    silently dropped -- review them in ~/p25_discovered_tgs.json and relabel/exclude as needed."""
    e=lookup(tg)
    if mode=="all": return True
    if mode=="known": return e is not None
    if mode=="pubsafety": return (e is None) or (e.get("svc") in PUBSAFETY)
    return True

if __name__=="__main__":
    import sys
    for a in sys.argv[1:]:
        tg=int(a); print("TG %-6d  %-28s  svc=%-12s  monitor(pubsafety)=%s"%(tg,label(tg),svc(tg),want(tg,"pubsafety")))
