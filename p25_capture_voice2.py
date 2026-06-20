#!/usr/bin/env python3
# DUAL-CHANNEL (2-antenna) P25-P2 voice capture for spatial MRC. Captures BOTH B210 RX channels
# wideband (control + voice), decodes the control channel to find an in-band voice grant, DDCs the
# voice channel from EACH antenna, and saves both basebands interleaved to a .c2file (+ JSON) so
# the MRC + decode + vocode can iterate OFFLINE. Spatial diversity is the lever for the fading that
# limits single-antenna voice yield (the channel is flat -> AWGN/fading-bound, not ISI; equalizer
# tested, doesn't help). Run repeatedly until a clear voice call is present.
import os, sys, json, numpy as np
from scipy.signal import firwin, upfirdn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p25_core as P
import uhd

usrp=uhd.usrp.MultiUSRP("type=b200")
CHS=[0,1]
for ch in CHS: usrp.set_rx_antenna("RX2",ch)
rate=float(os.environ.get("P25_RATE","4.8e6")); gain=float(os.environ.get("P25_GAIN","32"))
SECS=float(sys.argv[1]) if len(sys.argv)>1 else 20.0
cen=852.7e6; CTRL=854.28750e6; OUTDIR="/tmp"   # 4.8 MHz (=100*48k, exact decimation) @ 852.7
                                                # -> 850.3..855.1 covers CC + voice; clean 48 kHz DDC
raw=np.asarray(usrp.recv_num_samps(int(rate*SECS),cen,rate,CHS,gain)).astype(np.complex64)
if raw.ndim==1: raw=raw.reshape(1,-1)
nch=raw.shape[0]; n=np.arange(raw.shape[1])
print("captured %d channels x %.1fs"%(nch,raw.shape[1]/rate))

def ddc(x, freq, outrate, bw):
    dec=int(round(rate/outrate)); taps=firwin(1201, bw/(rate/2)).astype(np.float32)
    return upfirdn(taps, (x*np.exp(-2j*np.pi*(freq-cen)*n/rate)).astype(np.complex64), 1, dec), rate/dec

# decode control on the stronger antenna to find a voice grant
yc0,fsc=ddc(raw[0],CTRL,48000.0,12000.0); res=P.process(yc0,fsc,fc=CTRL); iden=dict(res["iden"])
try: iden.update({int(k):tuple(v) for k,v in json.load(open(os.path.expanduser("~/p25_iden.json"))).items()})
except Exception: pass
vf=[]
for ig,cg,tg,src in res["grants"]:
    fr=P.chan_freq(iden,ig,cg)
    if fr and 850.0<fr<856.0: vf.append((tg,fr*1e6))
print("control acq %.2f, NAC 0x%s, %d in-band voice grants"%(res["max_corr"],("%03X"%res["nac"]) if res["nac"] else "--",len(vf)))
if not vf: print("no in-band voice grant this window; retry"); sys.exit(0)

# pick the best voice grant by H-DQPSK sync count (decode quality), preferring the 851-852 TDMA band
vf=list({round(v[1]/1e3):v for v in vf}.values())                 # dedupe by ~kHz
band=[v for v in vf if 851.0e6<=v[1]<=852.2e6] or vf              # prefer the voice band
xslice=raw[0,:8_000_000]; ns=np.arange(xslice.shape[0])
_SY=[(0x575D57F7FF>>(2*(19-i)))&3 for i in range(20)]
_DPH=np.array([np.pi/4,3*np.pi/4,-np.pi/4,-3*np.pi/4]); _E=np.exp(1j*_DPH[_SY])
def nsync(f):
    dec=int(round(rate/48000.0)); taps=firwin(601,14000/(rate/2)).astype(np.float32)
    yv=upfirdn(taps,(xslice*np.exp(-2j*np.pi*(f-cen)*ns/rate)).astype(np.complex64),1,dec)
    yf=np.convolve(yv,np.ones(1)/1,"same"); best=0
    for fo in range(2000,4000,400):  # crude offset removal for sync count
        z=yv*np.exp(-2j*np.pi*fo*np.arange(len(yv))/48000.0); best2=0
        for ph in range(8):
            s=z[ph::8]; d=s[1:]*np.conj(s[:-1]); u=d/(np.abs(d)+1e-12)
            c=np.abs(np.convolve(u,np.conj(_E[::-1]),"valid"))/len(_E); best2=max(best2,int((c>0.85).sum()))
        best=max(best,best2)
    return best
scored=sorted(((nsync(f),tg,f) for tg,f in band), reverse=True)
print("top grants by sync count: "+", ".join("TG%d@%.4f(%dsync)"%(t,f/1e6,s) for s,t,f in scored[:5]))
_,tg,f=scored[0]
# DDC the voice channel from BOTH antennas at 48 kHz
ys=[]; fsv=None
for c in range(nch):
    yv,fsv=ddc(raw[c],f,48000.0,14000.0); ys.append(yv.astype(np.complex64))
N=min(len(y) for y in ys); ys=[y[:N] for y in ys]
base="%s/p25_voice2_TG%d_%.4fMHz"%(OUTDIR,tg,f/1e6)
np.stack(ys).astype(np.complex64).tofile(base+".c2file")   # shape (nch,N) interleaved
sn=[P._snr_est(y,fsv) for y in ys]
json.dump({"tg":tg,"freq_hz":f,"fs":fsv,"nch":nch,"snr_per_ch":sn,"sym_rate":6000,
           "dtype":"complex64","shape":[nch,N],"note":"dual-antenna P25P2 voice for MRC"},
          open(base+".json","w"),indent=1)
print("SAVED %d-ch voice: %s.c2file (%.1f MB), per-ch SNR(dB) %s"%(
    nch,base,os.path.getsize(base+".c2file")/1e6,[round(10*np.log10(s),1) for s in sn]))
print("  -> MRC-combine + decode offline with p25p2_mrc.py")
