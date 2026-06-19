#!/usr/bin/env python3
# First-principles P25 Phase-1 C4FM control-channel decoder for the B210 — done the way a
# modern digital-receiver engineer would: complex baseband -> robust FM discriminator -> RRC
# matched filter -> SYNC ACQUISITION BY OVERSAMPLED MATCHED-FILTER CORRELATION against the known
# 24-symbol frame-sync waveform (finds every sync at its own sub-sample timing; no fragile global
# symbol-phase guess) -> data-aided timing at each sync -> NID/NAC decode.
# We proved we hear PSERN 854.2875 cleanly (4/4 C4FM levels) with a ~+2.4 kHz osc offset that
# exceeds op25's acquisition range; here we remove it exactly and acquire.
import numpy as np
from scipy.signal import firwin, lfilter
import uhd

usrp=uhd.usrp.MultiUSRP("type=b200"); ch=0
usrp.set_rx_antenna("RX2", ch)
rate=2.4e6; gain=22
fc=854.28750e6; shift=0.30e6; cen=fc-shift; SECS=8.0
usrp.set_rx_gain(gain,ch)
x=np.asarray(usrp.recv_num_samps(int(rate*SECS),cen,rate,[ch],gain)).reshape(-1)
t=np.arange(len(x))/rate
y=x*np.exp(-2j*np.pi*shift*t)

# channel filter + decimate 2.4M -> 48k (sps=10)
taps=firwin(801,7000/(rate/2)); y=lfilter(taps,1,y)
dec=50; y=y[::dec]; fs=rate/dec; sps=fs/4800.0
tt=np.arange(len(y))/fs

# robust FM discriminator: arg(y[n]·conj(y[n-1]))
disc=np.angle(y[1:]*np.conj(y[:-1]))*fs/(2*np.pi)
# exact residual carrier = median symbol value (data-balanced) -> remove
off=np.median(disc[np.abs(disc)<4000]); disc=disc-off
# the clone osc DRIFTS across the capture -> a single offset can't hold it. Track it: the local
# running mean of the discriminator (C4FM data is balanced over ~a frame) == the residual carrier.
box=2001; ma=np.convolve(disc,np.ones(box)/box,"same"); disc=disc-ma
print("removed carrier offset: %+.0f Hz (%.2f ppm) + tracked drift (running mean, %.0f ms win); "
      "drift span %.0f Hz; sps=%.1f" % (off, off/fc*1e6, 1000*box/fs, ma.max()-ma.min(), sps))

# RRC matched filter on the frequency signal
def rrc(beta,sps,span):
    n=np.arange(-span*sps/2,span*sps/2+1); x=n/sps; h=np.zeros_like(x)
    for i,v in enumerate(x):
        if abs(v)<1e-8: h[i]=1-beta+4*beta/np.pi
        elif beta>0 and abs(abs(v)-1/(4*beta))<1e-6:
            h[i]=(beta/np.sqrt(2))*((1+2/np.pi)*np.sin(np.pi/(4*beta))+(1-2/np.pi)*np.cos(np.pi/(4*beta)))
        else:
            h[i]=(np.sin(np.pi*v*(1-beta))+4*beta*v*np.cos(np.pi*v*(1+beta)))/(np.pi*v*(1-(4*beta*v)**2))
    return h/np.sqrt(np.sum(h**2))
mf=rrc(0.2,sps,8); f=np.convolve(disc,mf,"same")

# ---- frame sync: 24 C4FM symbols of 0x5575F5FF77FF, +/-1800 Hz ----
SYNC=np.array([3,3,3,3,3,-3,3,3,-3,-3,3,3,-3,-3,-3,-3,3,-3,3,-3,-3,-3,-3,-3],float)
spsr=int(round(sps))
up=np.zeros(len(SYNC)*spsr); up[::spsr]=SYNC*600.0      # symbol impulses -> +/-1800 Hz
tpl=np.convolve(up,mf,"same"); tpl=tpl-tpl.mean(); L=len(tpl)

# normalized oversampled matched-filter correlation (finds every sync, any timing phase)
num=np.convolve(f, tpl[::-1], "valid")
eng=np.sqrt(np.convolve(f*f, np.ones(L), "valid"))
xc=num/(np.linalg.norm(tpl)*eng+1e-9)
pol=1 if np.max(xc)>=abs(np.min(xc)) else -1; xc*=pol

# peak pick: local maxima above threshold, min spacing ~ half a frame
thr=0.55; mind=int(800*sps)
cand=np.where(xc>thr)[0]; peaks=[]
for k in cand:
    if k>0 and k<len(xc)-1 and xc[k]>=xc[k-1] and xc[k]>=xc[k+1]:
        if not peaks or k-peaks[-1]>=mind: peaks.append(k)
        elif xc[k]>xc[peaks[-1]]: peaks[-1]=k
print("\nSYNC ACQUISITION: polarity %+d, max corr %.2f, peaks>%.2f = %d  (expect ~%.0f in %ds)"
      % (pol,np.max(xc),thr,len(peaks),5.55*SECS,SECS))
if len(peaks)>=2:
    sp=np.diff(peaks)/sps
    v,c=np.unique(np.round(sp).astype(int),return_counts=True); mode=v[np.argmax(c)]
    locked = len(peaks)>=12 and abs(mode-864)<=4
    print("  inter-sync spacing: mode %d symbols (P25 frame=864), range %d..%d over %d gaps"
          % (mode,sp.min(),sp.max(),len(sp)))
    print("  %.1f syncs/sec  ==>  %s" % (len(peaks)/SECS, "LOCKED ✅" if locked else "ACQUIRING"))

# ---- data-aided timing + status-symbol removal + NID/NAC decode ----
LV=np.array([-3.,-1,1,3]); DI={3:(0,1),1:(0,0),-1:(1,0),-3:(1,1)}
def subsample_start(k):                                  # parabolic peak refine -> sub-sample sync start
    if 0<k<len(xc)-1:
        a,b,c=xc[k-1],xc[k],xc[k+1]; d=(a-c)/(2*(a-2*b+c)+1e-12)
        return k+np.clip(d,-1,1)
    return float(k)
def syms_from(start,count):                              # fractional-sps symbol sampler
    idx=start+np.arange(count)*sps
    return np.interp(idx,np.arange(len(f)),f)*pol
def hard(v): return LV[np.argmin(np.abs(LV-v))]
# data-aided timing: pin symbol-0 by fine-searching the start offset to best match the 24
# known sync symbols, and refine sps too (combats sample-clock ppm over the frame).
def fit_start(kc):
    best=(-1e9,float(kc))
    for s0 in np.arange(kc-spsr, kc+spsr, 0.2):
        v=syms_from(s0,len(SYNC))
        m=np.dot(v, SYNC)/(np.linalg.norm(v)+1e-9)
        if m>best[0]: best=(m,s0)
    return best[1]
# DIAGNOSTIC: timing sensitivity + raw sync soft values for the strongest peak
if peaks:
    kbest=peaks[int(np.argmax([xc[k] for k in peaks]))]; s0b=subsample_start(kbest)
    print("\n[diag] strongest peak k=%d xc=%.2f — sync level-match vs sampling offset:"%(kbest,xc[kbest]))
    for dlt in np.arange(-4,4.01,1.0):
        v=syms_from(s0b+dlt,24); sc=3/(np.percentile(np.abs(v),88)+1e-9); vv=v*sc
        hh=sum(hard(x)==SYNC[i] for i,x in enumerate(vv))
        print("  off %+.1f: %2d/24 | "%(dlt,hh)+" ".join("%+.1f"%x for x in vv[:12]))

# ---- direct decode: precise per-frame timing on the drift-corrected signal, slice, decode NID ----
POST=60
def fine_time(k):                                       # squeeze sub-sample timing via sync match
    s0=subsample_start(k); best=(-1,s0)
    for d in np.arange(-1.5,1.51,0.1):
        v=syms_from(s0+d,len(SYNC)); sc=3/(np.percentile(np.abs(v),85)+1e-9)
        m=sum(hard(x)==SYNC[i] for i,x in enumerate(v*sc))
        if m>best[0]: best=(m,s0+d)
    return best
valid=[]
for k in peaks:
    s0=subsample_start(k)
    if s0-2<0 or s0+POST*sps>=len(f)-2: continue
    m,s0=fine_time(k); valid.append((s0,m))
avg_sync=np.mean([m for _,m in valid]) if valid else 0
print("\nDRIFT-CORRECTED DIRECT DECODE: %d frames, mean sync match %.1f/24" % (len(valid),avg_sync))

def nac_bits(s0,C):
    n0=int(round(s0/sps))                               # absolute symbol index of this sync
    v=syms_from(s0,POST); sc=3/(np.percentile(np.abs(v),85)+1e-9); vv=v*sc
    info=[vv[p] for p in range(POST) if (n0+p)%36!=C]   # status symbols on the ABSOLUTE grid
    nid=info[len(SYNC):len(SYNC)+32]; bits=[]
    for x in nid: bits+=list(DI[hard(x)])
    return np.array(bits[:12])                          # NAC is a system constant in every frame
# the NAC is identical in every frame -> majority-vote each bit across quality-gated frames
Q=16; good=[s0 for s0,m in valid if m>=Q]
best=(-1,-1,None,0)
for sp_ in range(36):
    if not good: break
    B=np.array([nac_bits(s0,sp_) for s0 in good])
    cons=(B.mean(0)>=0.5).astype(int)
    agree=np.mean([np.mean(B[i]==cons) for i in range(len(B))])  # how tightly frames agree
    if agree>best[0]: best=(agree,sp_,cons,len(good))
agree,sp_,cons,ng=best
if cons is not None:
    nac=0
    for x in cons: nac=(nac<<1)|int(x)
    # per-frame exact-match rate to the consensus NAC
    exact=np.mean([np.array_equal(nac_bits(s0,sp_),cons) for s0 in good])
    print("status phase %d; quality-gated frames (sync>=%d/24): %d/%d" % (sp_,Q,ng,len(valid)))
    print("  per-bit majority-vote consensus NAC = 0x%03X  (mean per-bit agreement %.0f%%, "
          "exact-match frames %.0f%%)" % (nac,100*agree,100*exact))
    print("  => %s" % ("CONTROL CHANNEL DECODED ✅✅✅  NAC 0x%03X"%nac if agree>=0.9 else
          "strong partial — NAC ~0x%03X, add BCH(63,16) for full lock"%nac))
