#!/usr/bin/env python3
# Sustained soak test: one persistent B210, repeated dual-antenna capture -> MRC decode, logging
# per-call stats (SNR, antenna coherence, MAC PDUs, encryption gate, usable-frame yield ant0/ant1/
# MRC). Exercises stability over a long run and gathers diversity statistics across many calls.
# Keeps the best (most usable frames) capture + its MRC AMBE subframes for later vocoding/Whisper.
#   python3 p25_soak.py <minutes>
import os, sys, time, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.signal import firwin, upfirdn
import p25_core as P, p25_p2_offline as O, p25p2_voice as V, p25p2_mrc as MR, p25p2_audio as A
import p25p2_track as T
import uhd
HERE=os.path.dirname(os.path.abspath(__file__))
V.SCR=V.load_scramble(os.path.join(HERE,"p25_scramble_3A5.txt"))
_SY=[(0x575D57F7FF>>(2*(19-i)))&3 for i in range(20)]; _E=np.exp(1j*O.DPHI[_SY])

def main():
    DUR=float(sys.argv[1]) if len(sys.argv)>1 else 60.0
    rate=4.8e6; gain=float(os.environ.get("P25_GAIN","32")); cen=852.7e6; CTRL=854.28750e6; SECS=15.0
    usrp=uhd.usrp.MultiUSRP("type=b200")
    for ch in (0,1): usrp.set_rx_antenna("RX2",ch)
    LOG=open("/tmp/p25_soak.log","a",buffering=1)
    def log(s):
        line="%s %s"%(time.strftime("%H:%M:%S"),s); print(line,flush=True); LOG.write(line+"\n")

    end=time.time()+DUR*60; it=0; ncalls=0; nclear=0; cohs=[]; best={"usable":-1}
    log("SOAK start: %.0f min, 2-ch @ %.1f MHz, %ds/capture"%(DUR,rate/1e6,SECS))
    while time.time()<end:
        it+=1
        try:
            raw=np.asarray(usrp.recv_num_samps(int(rate*SECS),cen,rate,[0,1],gain)).astype(np.complex64)
            if raw.ndim==1: raw=raw.reshape(1,-1)
            n=np.arange(raw.shape[1]); nch=raw.shape[0]
            def ddc(x,freq,bw):
                dec=int(round(rate/48000.0)); taps=firwin(1201,bw/(rate/2)).astype(np.float32)
                return upfirdn(taps,(x*np.exp(-2j*np.pi*(freq-cen)*n/rate)).astype(np.complex64),1,dec)
            yc=ddc(raw[0],CTRL,12000.0); res=P.process(yc,48000.0,fc=CTRL); iden=dict(res["iden"])
            try: iden.update({int(k):tuple(v) for k,v in json.load(open(os.path.expanduser("~/p25_iden.json"))).items()})
            except Exception: pass
            vf=[]
            for ig,cg,tg,src in res["grants"]:
                fr=P.chan_freq(iden,ig,cg)
                if fr and 850.0<fr<856.0: vf.append((tg,fr*1e6))
            vf=list({round(v[1]/1e3):v for v in vf}.values())
            band=[v for v in vf if 851.0e6<=v[1]<=852.2e6] or vf
            nac=res["nac"] or 0
            if not band:
                log("it%03d acq %.2f NAC 0x%03X: no in-band voice grant"%(it,res["max_corr"],nac)); del raw; continue
            def nsync(f):
                yv=ddc(raw[0],f,14000.0); bb=0
                for fo in range(2000,4000,600):
                    z=yv*np.exp(-2j*np.pi*fo*np.arange(len(yv))/48000.0)
                    for ph in range(8):
                        s=z[ph::8]; d=s[1:]*np.conj(s[:-1]); u=d/(np.abs(d)+1e-12)
                        c=np.abs(np.convolve(u,np.conj(_E[::-1]),"valid"))/len(_E); bb=max(bb,int((c>0.85).sum()))
                return bb
            tg,f=max(band,key=lambda v:nsync(v[1])); ncalls+=1
            ys=[ddc(raw[c],f,14000.0) for c in range(nch)]; N=min(len(y) for y in ys); ys=[y[:N] for y in ys]
            coh=(abs(np.vdot(ys[0],ys[1]))/(np.sqrt(abs(np.vdot(ys[0],ys[0])*np.vdot(ys[1],ys[1])))+1e-12)) if nch>1 else 0.0
            snr=[10*np.log10(max(MR.vsnr(y),1e-3)) for y in ys]; cohs.append(coh)
            comb,w=MR.mrc(ys)
            y={}
            for lbl,yy in [("a0",ys[0])]+([("a1",ys[1])] if nch>1 else [])+[("mrc",comb)]:
                y[lbl]=MR.frame_yield(yy)["usable"]
            dphi,cc,pk,mag,th,foff=T.demod_call(comb); pd=T.find_mac_pdus(dphi,cc,pk,th)
            gate="?"
            if pd:
                q0,p0,ag,tot=T.lock_grid(pd)
                alg,rows=T.ess_gate(T.voice_groups(dphi,th,q0,p0))
                if alg: gate="CLEAR" if set(alg)=={0x80} else ("ENC" if 0x80 not in alg else "MIX")
            if gate=="CLEAR": nclear+=1
            log("it%03d TG%-5d @%.4f NAC0x%03X snr[%s]dB coh%.2f MAC%d %s usable a0=%d a1=%d MRC=%d"%(
                it,tg,f/1e6,nac," ".join("%.0f"%s for s in snr),coh,len(pd),gate,y.get("a0",0),y.get("a1",0),y["mrc"]))
            if y["mrc"]>best["usable"] and gate in ("CLEAR","?"):
                np.stack(ys).astype(np.complex64).tofile("/tmp/soak_best.c2file")
                json.dump({"tg":tg,"freq_hz":f,"fs":48000.0,"nch":nch,"shape":[nch,N],"usable_mrc":int(y["mrc"]),
                           "coh":float(coh),"snr":snr,"gate":gate,"it":it},open("/tmp/soak_best.json","w"))
                A.emit_baseband(comb,"/tmp/soak_best_sf.bin")
                best={"usable":int(y["mrc"]),"tg":tg,"it":it,"gate":gate}
                log("  -> NEW BEST usable %d (TG%d, %s) saved /tmp/soak_best.*"%(y["mrc"],tg,gate))
            del raw
        except Exception as e:
            log("it%03d ERROR %s"%(it,repr(e)[:140]))
    mc=float(np.mean(cohs)) if cohs else 0.0
    log("SOAK done: %d iters, %d voice calls (%d clear), mean antenna coherence %.2f, best usable %d (TG%s it%s)"%(
        it,ncalls,nclear,mc,best["usable"],best.get("tg"),best.get("it")))

if __name__=="__main__":
    main()
