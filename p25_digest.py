#!/usr/bin/env python3
# Summarize a p25_live run -- "what did we learn": call volume by talkgroup/department/service,
# transcripts, emergencies, activity by hour, discovered (unlabeled) talkgroups, and backlog/latency.
# Run anytime against the live output files.  python3 p25_digest.py
import os, json, collections, time
R=os.path.expanduser("~/p25_live_results.jsonl"); E=os.path.expanduser("~/p25_live_events.jsonl")
D=os.path.expanduser("~/p25_discovered_tgs.json")
def jl(p):
    o=[]
    try:
        for l in open(p):
            try: o.append(json.loads(l))
            except Exception: pass
    except FileNotFoundError: pass
    return o

res=jl(R); ev=jl(E)
voice=[r for r in res if r.get("kind")=="voice"]; data=[r for r in res if r.get("kind")=="data"]
trans=[r for r in voice if r.get("transcript")]
print("================ P25 LIVE DIGEST  (%s) ================"%time.strftime("%Y-%m-%d %H:%M"))
print("processed %d calls: %d voice (%d with transcript, %.0f%%), %d data"%(
    len(res),len(voice),len(trans),100*len(trans)/max(1,len(voice)),len(data)))

print("\n-- call volume by department --")
for (dept),c in collections.Counter(r.get("label","?").split(" / ")[-1] for r in voice).most_common(15):
    print("  %4d  %s"%(c,dept))
print("\n-- call volume by service --")
for s,c in collections.Counter(r.get("svc") or "unknown" for r in voice).most_common():
    print("  %4d  %s"%(c,s))

print("\n-- top talkgroups --")
bt=collections.Counter((r["tg"],r.get("label","")) for r in voice)
for (tg,lab),c in bt.most_common(15): print("  %4d  TG%-6d %s"%(c,tg,lab))

emg=[e for e in ev if e.get("EMERGENCY")]
print("\n-- EMERGENCIES: %d --"%len(emg))
for e in emg[-12:]: print("  %s  TG%s %s  unit %s"%(e.get("t"),e.get("tg"),e.get("label"),e.get("unit")))

print("\n-- activity by hour (calls) --")
byhr=collections.Counter(time.strftime("%m-%d %Hh",time.localtime(r["capture_epoch"])) for r in res if r.get("capture_epoch"))
for h in sorted(byhr): print("  %s  %s"%(h,"#"*min(80,byhr[h])+" %d"%byhr[h]))

print("\n-- recent transcripts --")
for r in trans[-20:]:
    print("  [%s %s] %s: %s"%(r.get("t"),"%.0fs"%r.get("dur_s",0),r.get("label"),r.get("transcript")[:140]))

try: dd=json.load(open(D))
except Exception: dd={}
unk={k:v for k,v in dd.items() if not v.get("known")}
print("\n-- discovered UNLABELED talkgroups (fill RR gaps): %d --"%len(unk))
for k,v in sorted(unk.items(),key=lambda kv:-kv[1]["count"])[:20]:
    print("  TG%-6s x%-4d first %s  monitored=%s"%(k,v["count"],v["first_seen"],v["monitored"]))

dpdu=[p for r in data for p in r.get("pdus",[]) if p]
print("\n-- data PDUs decoded: %d (LRRP/IP if any below) --"%len(dpdu))
for p in dpdu[:10]:
    if p.get("lrrp") or p.get("ip_src"): print("  ",json.dumps(p))

lats=[r["latency_s"] for r in res if "latency_s" in r]
if lats:
    lats.sort(); print("\n-- backlog latency: median %.0fs, p90 %.0fs, max %.0fs (n=%d) --"%(
        lats[len(lats)//2],lats[int(len(lats)*0.9)],lats[-1],len(lats)))
