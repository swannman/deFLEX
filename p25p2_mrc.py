#!/usr/bin/env python3
# Spatial MRC for dual-antenna P25-P2 voice. Loads a .c2file (nch x N voice basebands from
# p25_capture_voice2.py), SNR-weighted maximal-ratio-combines the antennas (per-window co-phasing,
# same scheme as p25_core.to_baseband), and reports the voice frame yield for each single antenna
# vs the MRC combine. Diversity is the lever for the fading that limits single-antenna yield (the
# channel is flat -> AWGN/fading-bound; equalizer tested and does not help).
import sys, json, numpy as np
from fractions import Fraction
from scipy.signal import resample_poly
import p25_p2_offline as O
import p25p2_voice as V
import p25p2_track as T

def to_48k(y, fs):
    """Resample to EXACTLY 48000 Hz. Captures at a rate not divisible by 48000 (e.g. 5 MHz/104 =
    48077 Hz) leave a ~1600 ppm symbol-clock error that the integer-sps demod can't track -> garbage
    data even at high SNR. This makes sps land on exactly 8.0."""
    if abs(fs-48000.0)<0.5: return y
    r=Fraction(48000.0/fs).limit_denominator(4000)
    return resample_poly(y, r.numerator, r.denominator).astype(np.complex64)

def vsnr(y, fs=48000.0):
    Y=np.fft.fftshift(np.fft.fft(y[:1<<16] if len(y)>=1<<16 else y)); f=np.fft.fftshift(np.fft.fftfreq(len(Y),1/fs))
    P=np.abs(Y)**2
    return float(P[np.abs(f)<4000].mean()/(P[(np.abs(f)>9000)&(np.abs(f)<20000)].mean()+1e-30))

def _nsync(y, fs=48000.0):
    foff=O.est_foff(y,fs); return len(O.demod(y,fs,foff)[2])

def mrc(ys, fs=48000.0, win=4800):
    """Symbol-quality-weighted, per-window co-phased maximal-ratio combine. Weighting by sync count
    (decode quality) beats spectral SNR here: antennas can have equal spectral SNR but very different
    symbol quality (in-band distortion/RFI the spectrum doesn't show), and the better one should
    dominate. The reference (co-phase target) is the best-quality antenna; weights are sync-count^2."""
    q=[_nsync(y,fs) for y in ys]
    w=[max(qq,1)**2 for qq in q]
    order=np.argsort(w)[::-1]; ys=[ys[i] for i in order]; w=[w[i] for i in order]
    y0=ys[0]; out=np.array(y0,dtype=np.complex64)*w[0]
    for c in range(1,len(ys)):
        b=ys[c]; y=np.empty_like(y0)
        for i in range(0,len(y0),win):
            a=y0[i:i+win]; bb=b[i:i+win]; h=np.vdot(a[:len(bb)],bb)/(np.vdot(a[:len(bb)],a[:len(bb)])+1e-12)
            y[i:i+len(bb)]=(np.conj(h)/(abs(h)+1e-12))*bb
        out=out+w[c]*y
    return out.astype(np.complex64), w

def frame_yield(y, fs=48000.0):
    dphi,cc,pk,mag,th,foff=T.demod_call(y,fs)
    if len(pk)<3: return dict(syncs=len(pk),voice=0,clean=0,usable=0)
    pdus=T.find_mac_pdus(dphi,cc,pk,th); q0,pos0,ag,tot=T.lock_grid(pdus); WS=O.WHICH_SLOT
    vc={0:0,1:0}; e=[]
    nmin=-(q0//180); nmax=(len(dphi)-180-q0)//180
    rows=[]
    for n in range(nmin,nmax+1):
        q=q0+n*180
        if q<0 or q+180>len(dphi): continue
        dib=O.slice_dibits(dphi[q:q+180]-th); bt=O.burst_duid(dib)
        if bt in (0,6): vc[WS[(pos0+n)%12]]+=1
    vslot=0 if vc[0]>=vc[1] else 1
    for n in range(nmin,nmax+1):
        q=q0+n*180
        if q<0 or q+180>len(dphi): continue
        if WS[(pos0+n)%12]!=vslot: continue
        dib=O.slice_dibits(dphi[q:q+180]-th); bt=O.burst_duid(dib)
        if bt not in (0,6): continue
        for sub in V.descramble_burst(dib,V.SCR,(pos0+n)%12)[:(4 if bt==0 else 2)]:
            e.append(V.process_vcw(sub)[1])
    e=np.array(e) if e else np.array([99])
    return dict(syncs=len(pk),voice=len(e),clean=int((e<=2).sum()),usable=int((e<=4).sum()),
                cleanpct=100*float((e<=2).mean()),usablepct=100*float((e<=4).mean()))

def main(path):
    j=json.load(open(path.replace(".c2file",".json")))
    nch,N=j["shape"]; fs=j["fs"]
    data=np.fromfile(path,dtype=np.complex64).reshape(nch,N)
    ys=[to_48k(data[c],fs) for c in range(nch)]; fs=48000.0    # land symbol clock on exactly 8.0 sps
    print("%s: %d ch x %.1fs, per-ch SNR(dB) %s"%(path,nch,len(ys[0])/fs,[round(10*np.log10(vsnr(y,fs)),1) for y in ys]))
    comb,w=mrc(ys,fs)
    for lbl,y in [("ant0",ys[0])]+([("ant1",ys[1])] if nch>1 else [])+[("MRC ",comb)]:
        r=frame_yield(y,fs)
        print("  %s: %d syncs, %d voice subframes, clean<=2 %d (%.0f%%), usable<=4 %d (%.0f%%)"%(
            lbl,r["syncs"],r["voice"],r["clean"],r.get("cleanpct",0),r["usable"],r.get("usablepct",0)))
    return comb

if __name__=="__main__":
    if not hasattr(V,"SCR"): V.SCR=V.load_scramble("p25_scramble_3A5.txt")
    main(sys.argv[1])
