#!/usr/bin/env python3
# p25_live_proc.py -- backlogged processing pool for the p25_live spool. N worker processes drain
# the spool (oldest-first = FIFO) at their own pace: VOICE -> 2-antenna MRC -> Phase-2 decode ->
# AMBE (op25 vocoder) -> PCM -> faster-whisper transcript; DATA -> PDU -> SNDCP/IP/LRRP. The queue
# is unbounded (disk), so nothing is ever dropped -- we trade latency for completeness. Each result
# carries latency = now - capture_time, and metrics report queue depth + oldest-capture age so you
# can see exactly how far behind real time we are. Results -> ~/p25_live_results.jsonl.
import os, sys, time, json, glob, subprocess, numpy as np
import multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.signal import resample_poly
import p25p2_voice as V, p25p2_track as T, p25p2_audio as A, p25p2_mrc as MR
import p25_data as D, p25_pdu as PDU, p25_tg as TG
import p25_vocoder_abc as ABC

SPOOL=os.path.expanduser("~/p25spool"); RESULTS=os.path.expanduser("~/p25_live_results.jsonl")
ARCH=os.path.expanduser(os.environ.get("P25_ARCHIVE","~/p25_realaudio"))
from scipy.io import wavfile as _wav
VOCODE="/tmp/p25vocode"; MD380="/tmp/p25_md380_native"; HERE=os.path.dirname(os.path.abspath(__file__))
# Vocoder: "md380" = genuine DVSI firmware via native libunicorn host (A/B/C winner 2026-06-21);
# "mbelib" = open-source fallback. md380 needs /tmp/p25_md380_native (built by p25_startup.sh).
VOCODER=os.environ.get("P25_VOCODER","md380")

def transcribe(model, pcm_i16):
    if pcm_i16.size<8000: return ""                       # <1s -> skip
    x=pcm_i16.astype(np.float32)/32768.0
    x16=resample_poly(x,2,1).astype(np.float32)           # 8k -> 16k for Whisper
    segs,_=model.transcribe(x16, language="en", beam_size=2, vad_filter=True,
                            condition_on_previous_text=False,   # stop runaway "Second part. Second part." repetition
                            no_speech_threshold=0.6, compression_ratio_threshold=2.2)
    return " ".join(s.text.strip() for s in segs).strip()

def worker(wid):
    V.SCR=V.load_scramble(os.path.join(HERE,"p25_scramble_3A5.txt"))
    from faster_whisper import WhisperModel
    mdl=os.environ.get("P25_WHISPER_MODEL","medium.en")   # base.en->medium.en: clear quality win, backlog absorbs the cost
    model=WhisperModel(mdl, device="cpu", compute_type="int8", cpu_threads=4)
    sf="/tmp/sf%d.bin"%wid; raw="/tmp/pcm%d.raw"%wid; amb="/tmp/amb%d.amb"%wid
    while True:
        files=glob.glob(SPOOL+"/*.npz")
        if not files: time.sleep(0.5); continue
        try: f=min(files, key=lambda p: os.path.getmtime(p))   # oldest-first (FIFO)
        except (OSError, ValueError): continue                 # file vanished mid-scan -> retry
        fp=f+".p%d"%wid
        try: os.rename(f, fp)
        except OSError: continue                           # another worker grabbed it
        try:
            d=np.load(fp, allow_pickle=True); meta=json.loads(str(d["meta"]))
            lat=time.time()-meta["capture_time"]; ch0=d["ch0"]; ch1=d["ch1"]
            res={"t":time.strftime("%H:%M:%S"),"capture_epoch":meta["capture_time"],"kind":meta["kind"],
                 "tg":meta["tg"],"src":meta.get("src"),"label":TG.label(meta["tg"]),"svc":TG.svc(meta["tg"]),
                 "freq_mhz":round(meta["freq_hz"]/1e6,4),"dur_s":round(meta["dur_s"],1),"latency_s":round(lat,1)}
            if meta["kind"]=="voice":
                nsub,dq=A.emit_baseband_div(ch0, ch1, sf)   # 2-antenna per-burst diversity + silence-fill
                res["dq"]=dq                                 # objective digital decode quality (no Whisper)
                if nsub>=5:
                    if VOCODER=="md380" and os.path.exists(MD380):
                        sil=ABC.subframes_to_amb(sf,amb)          # 36-dibit -> 49-bit .amb + silence indices
                        subprocess.run([MD380,amb,raw],stderr=subprocess.DEVNULL,timeout=120)
                        pcm=np.fromfile(raw,np.int16)
                        for fi in sil: pcm[fi*160:(fi+1)*160]=0   # md380 has no ER-gate: mute faded-burst fills
                    else:
                        subprocess.run([VOCODE,sf,raw,"0.096"],stderr=subprocess.DEVNULL,timeout=120)
                        pcm=np.fromfile(raw,np.int16)
                    res["frames"]=nsub; res["transcript"]=transcribe(model,pcm)
                    if ARCH and pcm.size>=8000:
                        try:
                            os.makedirs(ARCH,exist_ok=True)
                            x16=resample_poly(pcm.astype(np.float32)/32768.0,2,1)
                            wp="%s/clip_%d_tg%d.wav"%(ARCH,int(meta["capture_time"]),meta["tg"])
                            _wav.write(wp,16000,(np.clip(x16,-1,1)*32767).astype(np.int16))
                            with open(ARCH+"/manifest.jsonl","a") as _mf:
                                _mf.write(json.dumps({"audio":wp,"tg":meta["tg"],"src":meta.get("src"),
                                    "label":res["label"],"svc":res["svc"],"dur_s":res["dur_s"],
                                    "capture_epoch":meta["capture_time"],"stock":res["transcript"]})+"\n")
                        except Exception: pass
                else: res["transcript"]=""; res["note"]="no_voice"
            else:  # data
                pdus=[]
                for src in (ch0, ch1):
                    r=D.decode_pdus(src,48000.0)
                    for p in r["pdus"]: pdus.append(PDU.parse_pdu(p["header"],p.get("payload")))
                    if pdus: break
                res["pdus"]=pdus; res["n_pdu"]=len(pdus)
            with open(RESULTS,"a") as fh: fh.write(json.dumps(res)+"\n")
            tag=res.get("transcript") if meta["kind"]=="voice" else ("%d PDUs"%res.get("n_pdu",0))
            print("[w%d +%.0fs lat] %s TG%s %s: %s"%(wid,lat,meta["kind"],meta["tg"],TG.label(meta["tg"]),tag or "(silent)"),flush=True)
        except Exception as e:
            print("[w%d] ERROR %s: %s"%(wid,os.path.basename(f),repr(e)[:120]),flush=True)
        finally:
            try: os.remove(fp)
            except OSError: pass

def metrics():
    while True:
        time.sleep(10)
        files=glob.glob(SPOOL+"/*.npz"); ages=[time.time()-os.path.getmtime(f) for f in files]
        m={"t":time.strftime("%H:%M:%S"),"backlog":len(files),"oldest_unprocessed_s":round(max(ages),1) if ages else 0}
        json.dump(m, open(os.path.expanduser("~/p25_live_proc_metrics.json"),"w"))
        print("PROC-METRICS backlog=%d oldest_unprocessed=%ss"%(m["backlog"],m["oldest_unprocessed_s"]),flush=True)

def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument("--workers",type=int,default=4); a=ap.parse_args()
    print("# p25_live_proc: %d workers draining %s -> %s"%(a.workers,SPOOL,RESULTS),flush=True)
    procs=[mp.Process(target=worker,args=(i,),daemon=True) for i in range(a.workers)]
    for p in procs: p.start()
    mp.Process(target=metrics,daemon=True).start()
    for p in procs: p.join()

if __name__=="__main__": main()
