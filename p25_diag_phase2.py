#!/usr/bin/env python3
# Phase-4 step 1: prove we can find + demodulate a LIVE Phase-2 TDMA voice channel.
# Capture wideband covering BOTH the control channel (854.2875) and the voice band (851-854),
# decode the control channel to learn which voice frequency is granted (=active) right now, then
# DDC that channel, H-DQPSK demod (6000 sym/s) and search for the 40-bit P25P2 frame sync
# 0x575D57F7FF. Finding the sync = Phase-2 acquisition.
import os, sys, numpy as np
from scipy.signal import firwin, upfirdn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p25_core as P
import uhd
usrp=uhd.usrp.MultiUSRP("type=b200"); ch=0; usrp.set_rx_antenna("RX2",ch)
rate=6.0e6; gain=float(os.environ.get("P25_GAIN","32")); SECS=float(sys.argv[1]) if len(sys.argv)>1 else 30.0
cen=852.5e6; CTRL=854.28750e6
print("capturing %.0fs of %.1f MHz @ %.3f MHz (control+voice), gain %g ..."%(SECS,rate/1e6,cen/1e6,gain))
x=np.asarray(usrp.recv_num_samps(int(rate*SECS),cen,rate,[ch],gain)).reshape(-1).astype(np.complex64)
n=np.arange(len(x))
def ddc(freq, outrate, bw):
    dec=int(round(rate/outrate)); taps=firwin(1201, bw/(rate/2)).astype(np.float32)
    sh=np.exp(-2j*np.pi*(freq-cen)*n/rate).astype(np.complex64)
    return upfirdn(taps, x*sh, 1, dec), rate/dec

# ---- decode the control channel from the wideband capture -> grants (active voice freqs) ----
yc,fsc=ddc(CTRL, 48000.0, 12000.0)            # control to 48 kHz baseband (at DC)
res=P.process(yc, fsc, fc=CTRL)
grants=res["grants"]; vfreqs=[]
print("control: acq %.2f, %d frames, NID✓ %d, NAC 0x%s; %d grants"%(
    res["max_corr"],res["n_frames"],res["n_bch_valid"], ("%03X"%res["nac"]) if res["nac"] else "---", len(grants)))
seed=P.load_iden if hasattr(P,"load_iden") else None
iden=res["iden"]
try:
    import json; iden.update({int(k):tuple(v) for k,v in json.load(open(os.path.expanduser("~/p25_iden.json"))).items()})
except Exception: pass
for ig,cg,tg,src in grants:
    fr=P.chan_freq(iden,ig,cg)
    if fr and 850.0<fr<856.0:
        vfreqs.append((tg,fr*1e6)); print("  grant TG %-6d -> %.5f MHz"%(tg,fr))
if not vfreqs:
    print("no in-band voice grant captured this window (try again / longer capture)"); sys.exit(0)

# ---- demod the most-recently-granted active voice channel ----
TARG=np.array([np.pi/4,3*np.pi/4,-3*np.pi/4,-np.pi/4])     # pi/4-DQPSK phase transitions
SYNC=np.array([(0x575D57F7FF>>(2*(19-i)))&3 for i in range(20)])
def dqpsk_sync(y, fs, thr=17):
    sps=fs/6000.0; spsr=int(round(sps))
    rrc=firwin(int(8*sps)|1, 1.0/sps); yf=np.convolve(y, rrc, "same")
    best=(0,None)
    for ph in range(spsr):
        sym=yf[ph::spsr]
        dph=np.angle(sym[1:]*np.conj(sym[:-1]))
        cls=np.argmin(np.abs(((dph[:,None]-TARG[None,:]+np.pi)%(2*np.pi))-np.pi),axis=1)  # nearest transition
        L=len(cls)-20
        if L<=0: continue
        for rel in range(4):                              # 4-fold labeling ambiguity
            qq=(cls+rel)%4
            match=np.zeros(L,int)
            for j in range(20): match += (qq[j:j+L]==SYNC[j])
            hits=np.where(match>=thr)[0]
            if len(hits)>best[0]: best=(len(hits),(ph,rel,hits))
    return best
print()
for tg,vf in vfreqs[::-1][:4]:                            # scan the most recent granted channels
    yv,fsv=ddc(vf, 48000.0, 14000.0); env=np.abs(yv)
    snr=10*np.log10(np.percentile(env,95)**2/(np.percentile(env,20)**2+1e-20))
    hits,info=dqpsk_sync(yv,fsv)
    msg="%d sync hits"%hits + ("" if not info else " (t%d rel%d)"%info[:2])
    print("TG %-6d @ %.5f MHz: span %.1f dB; %s%s"%(tg,vf/1e6,snr,msg,
          "  ✅ PHASE-2 SYNC ACQUIRED" if hits>=2 else ""))
print("\n(>=2 hits on any channel = Phase-2 acquisition. Else: marginal simulcast SNR / call not active in window.)")
