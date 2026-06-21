#!/usr/bin/env python3
# 2-antenna diversity check for the B210. Captures both RX ports and reports the two things that
# decide whether MRC helps: (1) per-antenna SNR BALANCE on the always-present control channel
# (diversity needs the legs within a few dB), and (2) inter-antenna COHERENCE (want < ~0.5 -- if the
# antennas see the same fades, MRC can't fill them). Plus, if a voice call is up, MRC-vs-single frame
# yield -- the actual payoff. ch0 = RX2A, ch1 = RX2B.
import os, sys, numpy as np
from scipy.signal import firwin, upfirdn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p25_core as P, p25_tsbk as TB, p25p2_mrc as MR, p25p2_voice as V
import uhd
V.SCR=V.load_scramble(os.path.join(os.path.dirname(os.path.abspath(__file__)),"p25_scramble_3A5.txt"))
rate=4.8e6; cen=852.7e6; CTRL=854.28750e6; gain=float(os.environ.get("P25_GAIN","32"))

def main():
    SECS=float(sys.argv[1]) if len(sys.argv)>1 else 20.0
    u=uhd.usrp.MultiUSRP("type=b200")
    for c in (0,1): u.set_rx_antenna("RX2",c)
    raw=np.asarray(u.recv_num_samps(int(rate*SECS),cen,rate,[0,1],gain)).astype(np.complex64)
    n=np.arange(raw.shape[1])
    def ddc(x,f,bw=12000.0):
        taps=firwin(1201,bw/(rate/2)).astype(np.float32)
        return upfirdn(taps,(x*np.exp(-2j*np.pi*(f-cen)*n/rate)).astype(np.complex64),1,100)
    # --- control channel: SNR balance + coherence (always present) ---
    c0=ddc(raw[0],CTRL); c1=ddc(raw[1],CTRL)
    s0=10*np.log10(max(MR.vsnr(c0),1e-3)); s1=10*np.log10(max(MR.vsnr(c1),1e-3))
    m=min(len(c0),len(c1)); coh=abs(np.vdot(c0[:m],c1[:m]))/(np.sqrt(abs(np.vdot(c0[:m],c0[:m])*np.vdot(c1[:m],c1[:m])))+1e-12)
    print("=== CONTROL CHANNEL 854.2875 ===")
    print("  SNR   RX2A(ch0)=%.1f dB   RX2B(ch1)=%.1f dB   imbalance %.1f dB  %s"%(
        s0,s1,abs(s0-s1),"(balanced -> good for MRC)" if abs(s0-s1)<4 else "(>4dB -> weak leg limits MRC)"))
    print("  inter-antenna coherence %.2f  %s"%(coh,"(decorrelated -> MRC will gain)" if coh<0.5 else "(correlated -> little diversity gain)"))
    for lbl,c in (("RX2A",c0),("RX2B",c1)):
        r=P.process(c,48000.0,fc=CTRL); print("  %s decode: acq %.2f  NID-valid %d  NAC %s"%(
            lbl,r["max_corr"],r.get("n_bch_valid",0),("0x%03X"%r["nac"]) if r["nac"] else "--"))
    # --- voice MRC-vs-single yield, if a call is active ---
    res=P.process(c0,48000.0,fc=CTRL); iden=dict(res["iden"])
    try:
        import json; iden.update({int(k):tuple(v) for k,v in json.load(open(os.path.expanduser("~/p25_iden.json"))).items()})
    except Exception: pass
    vf=[]
    for blk in res.get("tsbk_blocks",[]):
        e=TB.parse(blk)
        if e.get("kind") in ("grant","grant_upd") and e.get("ch"):
            fr=P.chan_freq(iden,(e["ch"]>>12)&0xF,e["ch"]&0xFFF)
            if fr and 851.0<fr<852.2: vf.append(fr*1e6)
    if vf:
        f=vf[0]; ys=[ddc(raw[0],f,14000.0),ds:=ddc(raw[1],f,14000.0)]
        ys=[ddc(raw[0],f,14000.0),ddc(raw[1],f,14000.0)]; N=min(len(y) for y in ys); ys=[y[:N] for y in ys]
        comb,_=MR.mrc(ys)
        print("=== VOICE %.4f MHz (usable frames) ==="%(f/1e6))
        for lbl,y in (("RX2A",ys[0]),("RX2B",ys[1]),("MRC ",comb)):
            print("  %s: %d usable"%(lbl,MR.frame_yield(y)["usable"]))
    else:
        print("(no in-band voice call active this window -- SNR balance + coherence above are the key read)")

if __name__=="__main__": main()
