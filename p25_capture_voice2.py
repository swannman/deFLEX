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
rate=float(os.environ.get("P25_RATE","5.0e6")); gain=float(os.environ.get("P25_GAIN","32"))
SECS=float(sys.argv[1]) if len(sys.argv)>1 else 20.0
cen=852.7e6; CTRL=854.28750e6; OUTDIR="/tmp"   # 5 MHz @ 852.7 -> 850.2..855.2 covers CC + voice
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

# pick the strongest grant by voice-band burst span on antenna 0
def span_db(x,f):
    yv,_=ddc(x,f,48000.0,14000.0); e=np.abs(yv)
    return 10*np.log10(np.percentile(e,95)**2/(np.percentile(e,20)**2+1e-20))
tg,f=max(vf,key=lambda v:span_db(raw[0],v[1]))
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
