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
# P25 dibit -> phase-change map (CQPSK/H-DQPSK): 00:+pi/4 01:+3pi/4 10:-pi/4 11:-3pi/4
_DPHI={0:np.pi/4,1:3*np.pi/4,2:-np.pi/4,3:-3*np.pi/4}
SYNC=[(0x575D57F7FF>>(2*(19-i)))&3 for i in range(20)]
_E=np.exp(1j*np.array([_DPHI[d] for d in SYNC]))         # expected sync phasor sequence (len 20)
def _rrc(beta,sps,span):
    n=np.arange(-span*sps/2,span*sps/2+1); x=n/sps; h=np.zeros_like(x)
    for i,v in enumerate(x):
        if abs(v)<1e-8: h[i]=1-beta+4*beta/np.pi
        elif beta>0 and abs(abs(v)-1/(4*beta))<1e-6:
            h[i]=(beta/np.sqrt(2))*((1+2/np.pi)*np.sin(np.pi/(4*beta))+(1-2/np.pi)*np.cos(np.pi/(4*beta)))
        else: h[i]=(np.sin(np.pi*v*(1-beta))+4*beta*v*np.cos(np.pi*v*(1+beta)))/(np.pi*v*(1-(4*beta*v)**2))
    return h/np.sqrt(np.sum(h**2))
def dqpsk_sync(y, fs):                                     # SOFT phasor matched-filter sync correlation
    sps=fs/6000.0; spsr=int(round(sps)); yf=np.convolve(y,_rrc(0.2,sps,8),"same")
    best=(0.0,None)
    for ph in range(spsr):
        sym=yf[ph::spsr]; d=sym[1:]*np.conj(sym[:-1]); u=d/(np.abs(d)+1e-12)
        for inv in (1,-1):                                # spectral-inversion ambiguity
            uu=u if inv>0 else np.conj(u)
            corr=np.abs(np.convolve(uu, np.conj(_E[::-1]), "valid"))/len(_E)
            if len(corr) and np.max(corr)>best[0]:
                pk=np.where(corr>0.75)[0]
                best=(float(np.max(corr)),(ph,inv,pk))
    return best
print()
for tg,vf in vfreqs[::-1][:5]:                            # scan the most recent granted channels
    yv,fsv=ddc(vf, 48000.0, 14000.0); env=np.abs(yv)
    snr=10*np.log10(np.percentile(env,95)**2/(np.percentile(env,20)**2+1e-20))
    peak,info=dqpsk_sync(yv,fsv); pk=info[2] if info else np.array([])
    sp=np.diff(pk); period=int(np.bincount(sp[(sp>50)&(sp<400)]).argmax()) if np.any((sp>50)&(sp<400)) else 0
    print("TG %-6d @ %.5f MHz: span %.1f dB; sync corr peak %.2f, %d peaks, burst period %d dibits%s"%(
        tg,vf/1e6,snr,peak,len(pk),period,
        "  ✅ FRAMED (180-dibit burst)" if abs(period-180)<=2 else ("  ✅ SYNC" if len(pk)>=2 else "")))
print("\n(soft sync corr: 1.0 = perfect match; >=2 peaks>0.75 = Phase-2 acquisition.)")
