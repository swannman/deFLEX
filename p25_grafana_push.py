#!/usr/bin/env python3
# Push P25 pipeline metrics to Grafana Cloud (Graphite plaintext-over-HTTP). Computes objective
# decode quality (no Whisper) + system health from the live result/grant streams, POSTs every run.
# Set GRAFANA_GRAPHITE_URL (e.g. https://graphite-prod-XX-prod-us-XX.grafana.net/graphite/metrics)
# and GRAFANA_API_KEY (instance:token  OR  a Cloud API token; used as HTTP basic auth user:pass).
#   while true; do python3 p25_grafana_push.py; sleep 30; done
import os,sys,json,time,base64,urllib.request,numpy as np
RES=os.path.expanduser("~/p25_live_results.jsonl"); GR=os.path.expanduser("~/p25_live_grants.jsonl")
ARCH=os.path.expanduser("~/p25_realaudio"); CAP=os.path.expanduser("~/p25_24h/capture.log")
PFX="p25.psern"
def tail(path,n=4000):
    try:
        with open(path,errors="replace") as f: return f.readlines()[-n:]
    except FileNotFoundError: return []
def metrics():
    now=time.time(); m={}
    rows=[json.loads(l) for l in tail(RES) if l.strip()]
    v=[r for r in rows if r.get("kind")=="voice" and now-r.get("capture_epoch",0)<600]
    dq=[r["dq"] for r in v if isinstance(r.get("dq"),dict) and r["dq"].get("nframe",0)>=5 and r["dq"].get("recov") is not None]
    if dq:
        m["decode.burst_recovery_pct"]=100*float(np.median([d["recov"] for d in dq]))
        ge=[d["gerr"] for d in dq if d.get("gerr") is not None]; gz=[d["gzero"] for d in dq if d.get("gzero") is not None]
        if ge: m["decode.golay_err_per_frame"]=float(np.median(ge))
        if gz: m["decode.bit_perfect_pct"]=100*float(np.median(gz))
        m["decode.clips_full_recovery_pct"]=100*float(np.mean([d["recov"]>=0.99 for d in dq]))
    tr=[r for r in v if (r.get("transcript") or "").strip()]
    if v: m["voice.transcript_rate_pct"]=100*len(tr)/len(v)
    m["voice.clips_10min"]=len([r for r in rows if r.get("kind")=="voice" and now-r.get("capture_epoch",0)<600])
    g=[json.loads(l) for l in tail(GR) if l.strip()]
    m["control.grants_5min"]=len([x for x in g if now-x.get("te",0)<300])
    m["control.distinct_rids"]=len(set(x["src"] for x in g if x.get("src")))
    try: m["audio.archive_clips"]=len([f for f in os.listdir(ARCH) if f.endswith(".wav")])
    except OSError: pass
    for l in reversed(tail(CAP,40)):
        if "AGC gain" in l:
            try: m["rf.agc_gain"]=float(l.split("-> ")[1].split(" ")[0]); break
            except Exception: pass
    return m
def push(m):
    # OTLP HTTP/JSON to Grafana Cloud Prometheus (same path as the lora-sensor project).
    URL=os.environ.get("GRAFANA_OTLP_URL"); IID=os.environ.get("GRAFANA_INSTANCE_ID"); TOK=os.environ.get("GRAFANA_API_TOKEN")
    if not (URL and IID and TOK):
        print("(dry-run; set GRAFANA_OTLP_URL/GRAFANA_INSTANCE_ID/GRAFANA_API_TOKEN to push)")
        for k,v in sorted(m.items()): print("  p25_%s = %.3f"%(k.replace(".","_"),v))
        return
    ns=str(int(time.time())*1000000000)
    mets=[{"name":"p25_"+k.replace(".","_"),"gauge":{"dataPoints":[{"asDouble":float(v),"timeUnixNano":ns}]}} for k,v in m.items()]
    doc={"resourceMetrics":[{"resource":{"attributes":[{"key":"service.name","value":{"stringValue":"p25-psern"}}]},
         "scopeMetrics":[{"scope":{"name":PFX},"metrics":mets}]}]}
    auth=base64.b64encode(("%s:%s"%(IID,TOK)).encode()).decode()
    req=urllib.request.Request(URL,data=json.dumps(doc).encode(),
        headers={"Content-Type":"application/json","Authorization":"Basic "+auth})
    with urllib.request.urlopen(req,timeout=20) as r: print("pushed %d metrics OTLP -> %s"%(len(m),r.status))
if __name__=="__main__":
    m=metrics()
    with open(os.path.expanduser("~/p25_metrics.jsonl"),"a") as f:   # local time-series (Grafana-independent)
        f.write(json.dumps(dict(ts=int(time.time()),**{k:round(v,3) for k,v in m.items()}))+"\n")
    push(m)
