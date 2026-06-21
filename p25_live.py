#!/usr/bin/env python3
# p25_live.py -- REAL-TIME streaming P25 capture. A dedicated reader PROCESS streams the 2-channel
# wideband off the B210 into a shared-memory ring buffer (its own interpreter => the SDR is never
# starved by decode work). In the main process, a control-decode thread tracks every active
# voice/data call from the control channel (using the service-option ENCRYPTION bit to skip ciphered
# voice for free) and, when a call ends, grabber threads DDC that call's channel (both antennas) out
# of the ring and write a spool file tagged with its capture timestamp. Heavy decode/transcription
# is done by p25_live_proc.py draining the spool -- decoupled so this layer never drops anything and
# an unbounded backlog absorbs bursts. Emits capture metrics (ring fill, active calls, spool depth).
import os, sys, time, json, threading, queue, glob, numpy as np
import multiprocessing as mp
from multiprocessing import shared_memory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.signal import firwin, upfirdn
import p25_core as P, p25_tsbk as TB, p25_tg as TG
import uhd

RATE=4.8e6; CEN=852.7e6; CTRL=854.28750e6; GAIN=float(os.environ.get("P25_GAIN","44"))
RING_S=60.0; SPOOL=os.path.expanduser("~/p25spool"); CALL_END_S=2.5; FS=48000.0
TG_MODE=os.environ.get("P25_TG_MODE","pubsafety")   # all | pubsafety | known (see p25_tg.want)
DISC_PATH=os.path.expanduser("~/p25_discovered_tgs.json")
os.makedirs(SPOOL, exist_ok=True)

def reader_proc(shm_name, N, wpos, stop_val, gain_val):
    shm=shared_memory.SharedMemory(name=shm_name); buf=np.ndarray((2,N),np.complex64,buffer=shm.buf)
    u=uhd.usrp.MultiUSRP("type=b200")
    for c in (0,1): u.set_rx_antenna("RX2",c); u.set_rx_rate(RATE,c); u.set_rx_gain(GAIN,c)
    last_g=GAIN
    try: tr=uhd.types.TuneRequest(CEN)
    except AttributeError: tr=uhd.libpyuhd.types.tune_request(CEN)
    for c in (0,1): u.set_rx_freq(tr,c)
    sa=uhd.usrp.StreamArgs("fc32","sc16"); sa.channels=[0,1]; sa.args="num_recv_frames=8000"
    rx=u.get_rx_stream(sa); md=uhd.types.RXMetadata(); nb=int(RATE*0.1); bb=np.zeros((2,nb),np.complex64)
    cmd=uhd.types.StreamCMD(uhd.types.StreamMode.start_cont); cmd.stream_now=False
    cmd.time_spec=u.get_time_now()+uhd.types.TimeSpec(0.1); rx.issue_stream_cmd(cmd)
    while not stop_val.value:
        n=rx.recv(bb,md,1.0)
        if md.error_code!=uhd.types.RXMetadataErrorCode.none or n==0: continue
        if gain_val.value!=last_g:
            last_g=gain_val.value
            for c in (0,1): u.set_rx_gain(last_g,c)
        i=wpos.value % N
        if i+n<=N: buf[:,i:i+n]=bb[:,:n]
        else: k=N-i; buf[:,i:]=bb[:,:k]; buf[:,:n-k]=bb[:,k:n]
        wpos.value+=n
    rx.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))

class SharedRing:
    def __init__(self, buf, N, wpos): self.b=buf; self.N=N; self.wpos=wpos
    def pos(self): return self.wpos.value
    def read(self, a, b):
        w=self.wpos.value
        if a<w-self.N or b>w or a>=b: return None
        ia=a%self.N; ib=b%self.N
        return self.b[:,ia:ib].copy() if ia<ib else np.concatenate([self.b[:,ia:],self.b[:,:ib]],axis=1)

def log_event(d):
    with open(os.path.expanduser("~/p25_live_events.jsonl"),"a") as fh: fh.write(json.dumps(d)+"\n")
    print("EVENT",json.dumps(d),flush=True)
def log_grant(tg,src,enc):
    with open(os.path.expanduser("~/p25_live_grants.jsonl"),"a") as fh: fh.write(json.dumps({"te":time.time(),"tg":tg,"src":src,"enc":bool(enc)})+"\n")

def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument("--minutes",type=float,default=0); a=ap.parse_args()
    N=int(RING_S*RATE); shm=shared_memory.SharedMemory(create=True,size=2*N*8)
    buf=np.ndarray((2,N),np.complex64,buffer=shm.buf)
    wpos=mp.Value('Q',0); stop_val=mp.Value('b',0); gain_val=mp.Value('d',GAIN)
    rp=mp.Process(target=reader_proc,args=(shm.name,N,wpos,stop_val,gain_val),daemon=True); rp.start()
    ring=SharedRing(buf,N,wpos); stop=threading.Event(); drop=[0]
    try: iden={int(k):tuple(v) for k,v in json.load(open(os.path.expanduser("~/p25_iden.json"))).items()}
    except Exception: iden={}

    grabq=queue.Queue()
    def grabber():
        ctaps=firwin(1201,12000.0/(RATE/2)).astype(np.float32); dec=int(round(RATE/FS))
        while not stop.is_set():
            try: job=grabq.get(timeout=0.5)
            except queue.Empty: continue
            kind,tg,freq,enc,a0,b0,t_cap,src=job; iq=ring.read(a0,b0)
            if iq is None: drop[0]+=1; continue
            n=np.arange(iq.shape[1]); sh=np.exp(-2j*np.pi*(freq-CEN)*n/RATE).astype(np.complex64)
            ys=[upfirdn(ctaps,(iq[c]*sh),1,dec).astype(np.complex64) for c in range(2)]
            M=min(len(y) for y in ys)
            fn="%s/%s_TG%d_%.4f_%d.npz"%(SPOOL,kind,tg,freq/1e6,int(t_cap))
            np.savez(fn,ch0=ys[0][:M],ch1=ys[1][:M],meta=json.dumps(
                {"kind":kind,"tg":tg,"freq_hz":freq,"enc":enc,"capture_time":t_cap,"fs":FS,"dur_s":M/FS,"src":src}))
    for _ in range(4): threading.Thread(target=grabber,daemon=True).start()

    active={}; disc={}   # disc: tg -> [count, first_seen_epoch]
    def control():
        ctaps=firwin(1201,12000.0/(RATE/2)).astype(np.float32); win=int(2.0*RATE); dec=int(round(RATE/FS))
        last_proc=0; sp=[None]; prim=[0]; chk=[0]
        while not stop.is_set():
            w=ring.pos()
            if w-last_proc<int(1.0*RATE): time.sleep(0.2); continue
            a=max(0,w-win); iq=ring.read(a,w)
            if iq is None: time.sleep(0.2); continue
            last_proc=w
            nn=np.arange(iq.shape[1]); sh=np.exp(-2j*np.pi*(CTRL-CEN)*nn/RATE)
            def _decch(ci): return P.process(upfirdn(ctaps,(iq[ci]*sh),1,dec).astype(np.complex64),FS,fc=CTRL,status_phase=sp[0])
            res=_decch(prim[0]); chk[0]+=1
            if chk[0]>=20 or (not res.get("tsbk_blocks") and res.get("n_bch_valid",0)<10):
                chk[0]=0; alt=_decch(1-prim[0])
                if len(alt.get("tsbk_blocks",[]))>len(res.get("tsbk_blocks",[])):
                    prim[0]=1-prim[0]; res=alt; sp[0]=None; print("# CC decode -> ch%d (RX2%s)"%(prim[0],"AB"[prim[0]]),flush=True)
            iden.update(res.get("iden",{}))
            if sp[0] is None and res.get("nac")==0x3A5 and res.get("n_bch_valid",0)>=2: sp[0]=res.get("status_phase")
            for blk in res.get("tsbk_blocks",[]):
                e=TB.parse(blk); k=e.get("kind")
                if k in ("grant","grant_upd") and e.get("tg") and e.get("ch"):
                    tg=e["tg"]
                    if tg not in disc: disc[tg]=[0,time.time()]
                    disc[tg][0]+=1
                    if e.get("unit"): log_grant(tg,e["unit"],bool(e.get("encrypted")))
                    if e.get("emergency"): log_event({"t":time.strftime("%H:%M:%S"),"EMERGENCY":True,"tg":tg,"label":TG.label(tg),"unit":e.get("unit")})
                    if not TG.want(tg, TG_MODE): continue          # talkgroup filter (unknowns kept)
                    fr=P.chan_freq(iden,(e["ch"]>>12)&0xF,e["ch"]&0xFFF)
                    if not fr or not 850.0<fr<856.0: continue
                    fhz=round(fr*1e6); enc=bool(e.get("encrypted"))
                    if fhz not in active: active[fhz]={"start_idx":a,"last_idx":w,"tg":tg,"enc":enc,"kind":"voice","t_start":time.time(),"src":e.get("unit")}
                    else:
                        active[fhz]["last_idx"]=w; active[fhz]["enc"]|=enc
                        if active[fhz].get("src") is None and e.get("unit"): active[fhz]["src"]=e["unit"]
                elif k in ("data_ch","data_grant") and e.get("ch"):
                    fr=P.chan_freq(iden,(e["ch"]>>12)&0xF,e["ch"]&0xFFF)
                    if fr and 850.0<fr<856.0:
                        fhz=round(fr*1e6)
                        if fhz not in active: active[fhz]={"start_idx":a,"last_idx":w,"tg":0,"enc":False,"kind":"data","t_start":time.time()}
                        else: active[fhz]["last_idx"]=w
            end=int(CALL_END_S*RATE)
            for fhz in list(active):
                c=active[fhz]
                if w-c["last_idx"]>end:
                    if not (c["kind"]=="voice" and c["enc"]):
                        grabq.put((c["kind"],c["tg"],fhz,c["enc"],max(c["start_idx"]-int(0.3*RATE),0),
                                   min(c["last_idx"]+int(0.5*RATE),ring.pos()),c["t_start"],c.get("src")))
                    del active[fhz]
    threading.Thread(target=control,daemon=True).start()
    def agc():
        time.sleep(20)
        while not stop.is_set():
            w=ring.pos(); iq=ring.read(max(0,w-int(0.05*RATE)),w)
            if iq is not None and iq.shape[1]>2000:
                pk=float(np.percentile(np.abs(iq),99.99)); g=gain_val.value; ng=g
                if pk<0.02 and g<50.0: ng=min(50.0,g+2.0)
                elif pk>0.15 and g>30.0: ng=max(30.0,g-2.0)
                if ng!=g: gain_val.value=ng; print("# AGC gain %.0f -> %.0f (ADC peak %.2f%% FS)"%(g,ng,100*pk),flush=True)
            time.sleep(20)
    threading.Thread(target=agc,daemon=True).start()

    t0=time.time(); print("# p25_live: 2-ch %.1f MHz @ %.4f, ring %.0fs, spool %s"%(RATE/1e6,CEN/1e6,RING_S,SPOOL),flush=True)
    try:
        while a.minutes==0 or time.time()-t0<a.minutes*60:
            time.sleep(5)
            sp=glob.glob(SPOOL+"/*.npz"); ages=[time.time()-os.path.getmtime(f) for f in sp]
            unknown=sum(1 for tg in disc if TG.lookup(tg) is None)
            m={"t":time.strftime("%H:%M:%S"),"ring_fill":round(min(1.0,ring.pos()/N),2),"active_calls":len(active),
               "spool_depth":len(sp),"spool_oldest_s":round(max(ages),1) if ages else 0,"drops":drop[0],"grab_q":grabq.qsize(),
               "tg_mode":TG_MODE,"tgs_seen":len(disc),"tgs_unknown":unknown}
            json.dump(m,open(os.path.expanduser("~/p25_live_metrics.json"),"w"))
            # flush the discovered-TG table (sorted by activity) so RR gaps can be identified
            dd={str(tg):{"count":c,"first_seen":time.strftime("%Y-%m-%d %H:%M",time.localtime(t0_)),
                         "label":TG.label(tg),"known":TG.lookup(tg) is not None,"monitored":TG.want(tg,TG_MODE)}
                for tg,(c,t0_) in sorted(disc.items(),key=lambda kv:-kv[1][0])}
            json.dump(dd,open(DISC_PATH,"w"),indent=1)
            print("%s METRICS active=%d spool=%d oldest=%ss grabq=%d drops=%d ringfill=%.2f | TGs seen=%d (%d unknown) mode=%s"%(
                m["t"],m["active_calls"],m["spool_depth"],m["spool_oldest_s"],m["grab_q"],m["drops"],m["ring_fill"],
                len(disc),unknown,TG_MODE),flush=True)
    except KeyboardInterrupt: pass
    stop.set(); stop_val.value=1; time.sleep(1); rp.terminate(); shm.close(); shm.unlink()

if __name__=="__main__": main()
