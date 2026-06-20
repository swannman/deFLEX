#!/usr/bin/env python3
# Capture a CLEAN, FRAMED P25 Phase-2 voice call and save its 48 kHz baseband to a .cfile so the
# ISCH -> voice-burst -> AMBE work can iterate OFFLINE (no SDR, instant) -- the --file philosophy.
# Wideband-capture control+voice, decode control to find active voice freqs, demod each, and save
# the best (framed, high-SNR, most syncs) channel's baseband + a JSON sidecar of metadata.
import os, sys, json, numpy as np
from scipy.signal import firwin, upfirdn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p25_core as P
import uhd
usrp=uhd.usrp.MultiUSRP("type=b200"); ch=0; usrp.set_rx_antenna("RX2",ch)
rate=6.0e6; gain=float(os.environ.get("P25_GAIN","32")); SECS=float(sys.argv[1]) if len(sys.argv)>1 else 45.0
cen=852.5e6; CTRL=854.28750e6; OUTDIR="/tmp"
x=np.asarray(usrp.recv_num_samps(int(rate*SECS),cen,rate,[ch],gain)).reshape(-1).astype(np.complex64)
n=np.arange(len(x))
def ddc(freq, outrate, bw):
    dec=int(round(rate/outrate)); taps=firwin(1201, bw/(rate/2)).astype(np.float32)
    return upfirdn(taps, x*np.exp(-2j*np.pi*(freq-cen)*n/rate).astype(np.complex64), 1, dec), rate/dec
yc,fsc=ddc(CTRL,48000.0,12000.0); res=P.process(yc,fsc,fc=CTRL); iden=res["iden"]
try: iden.update({int(k):tuple(v) for k,v in json.load(open(os.path.expanduser("~/p25_iden.json"))).items()})
except Exception: pass
vf=[]
for ig,cg,tg,src in res["grants"]:
    fr=P.chan_freq(iden,ig,cg)
    if fr and 850.0<fr<856.0: vf.append((tg,fr*1e6))
print("control acq %.2f, NAC 0x%s, %d in-band voice grants"%(res["max_corr"],("%03X"%res["nac"]) if res["nac"] else "--",len(vf)))
if not vf: print("no in-band voice grant this window; retry"); sys.exit(0)

_DPHI={0:np.pi/4,1:3*np.pi/4,2:-np.pi/4,3:-3*np.pi/4}; _SY=[(0x575D57F7FF>>(2*(19-i)))&3 for i in range(20)]
_E=np.exp(1j*np.array([_DPHI[d] for d in _SY]))
def _rrc(b,sps,sp):
    nn=np.arange(-sp*sps/2,sp*sps/2+1); xx=nn/sps; h=np.zeros_like(xx)
    for i,v in enumerate(xx):
        if abs(v)<1e-8: h[i]=1-b+4*b/np.pi
        elif b>0 and abs(abs(v)-1/(4*b))<1e-6: h[i]=(b/np.sqrt(2))*((1+2/np.pi)*np.sin(np.pi/(4*b))+(1-2/np.pi)*np.cos(np.pi/(4*b)))
        else: h[i]=(np.sin(np.pi*v*(1-b))+4*b*v*np.cos(np.pi*v*(1+b)))/(np.pi*v*(1-(4*b*v)**2))
    return h/np.sqrt(np.sum(h**2))
def quality(y,fs):
    sps=fs/6000.0; spsr=int(round(sps)); yf=np.convolve(y,_rrc(0.2,sps,8),"same"); best=0.0; npk=0; per=0
    for ph in range(spsr):
        sym=yf[ph::spsr]; d=sym[1:]*np.conj(sym[:-1]); u=d/(np.abs(d)+1e-12)
        c=np.abs(np.convolve(u,np.conj(_E[::-1]),"valid"))/len(_E)
        if len(c) and np.max(c)>best:
            best=float(np.max(c)); pk=np.where(c>0.75)[0]; npk=len(pk)
            sp=np.diff(pk); per=int(np.bincount(sp[(sp>50)&(sp<400)]).argmax()) if np.any((sp>50)&(sp<400)) else 0
    return best,npk,per

cands=[]
for tg,f in vf:
    yv,fsv=ddc(f,48000.0,14000.0); env=np.abs(yv)
    span=10*np.log10(np.percentile(env,95)**2/(np.percentile(env,20)**2+1e-20))
    pk,npk,per=quality(yv,fsv)
    framed=abs(per-180)<=2
    cands.append((framed,span,npk,tg,f,yv,fsv,pk,per))
    print("  TG %-6d @ %.5f MHz: span %.1f dB, corr %.2f, %d syncs, period %d %s"%(tg,f/1e6,span,pk,npk,per,"FRAMED" if framed else ""))
cands.sort(key=lambda c:(c[0],c[2],c[1]), reverse=True)
framed,span,npk,tg,f,yv,fsv,pk,per=cands[0]
if not framed: print("\nbest channel not cleanly framed; retry for a stronger call"); sys.exit(0)
base="%s/p25_voice_TG%d_%.4fMHz"%(OUTDIR,tg,f/1e6)
yv.astype(np.complex64).tofile(base+".cfile")
json.dump({"tg":tg,"freq_hz":f,"fs":fsv,"sync_corr":pk,"n_syncs":npk,"burst_period":per,
           "span_db":span,"sym_rate":6000,"sync_magic":"0x575D57F7FF","dtype":"complex64"},
          open(base+".json","w"),indent=1)
print("\nSAVED clean framed call: %s.cfile (%.1f MB, %.0f Hz, %d syncs, %.1f dB)"%(
    base, os.path.getsize(base+".cfile")/1e6, fsv, npk, span))
print("  -> iterate the ISCH/voice/AMBE decode offline against this file.")
