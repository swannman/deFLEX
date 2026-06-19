#!/usr/bin/env python3
# Quantitative test of whether the B210's signal quality (phase noise) is what blocks P25 decode.
# 1) Measure B210 LO phase noise directly from its DC/LO leakage (DC correction off).
# 2) Demodulate the 854.2910 C4FM control channel and measure symbol EVM + eye, vs what SNR predicts.
import sys, numpy as np
from scipy.signal import welch, firwin, lfilter
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; HAVE=True
except Exception: HAVE=False
import uhd

usrp = uhd.usrp.MultiUSRP("type=b200"); ch=0
usrp.set_rx_antenna("RX2", ch)
try: usrp.set_rx_dc_offset(False, ch)   # keep LO leakage so we can measure phase noise off it
except Exception as e: print("dc-offset disable:", e)
rate=2.4e6; gain=6
def cap(center, secs):
    return np.asarray(usrp.recv_num_samps(int(rate*secs), center, rate, [ch], gain)).reshape(-1)

# ---------- 1. LO phase noise from DC leakage ----------
# tune above the public-safety band (862.5) where the band center is quiet -> DC bin == LO leakage
xpn = cap(862.5e6, 2.0)
nps=1<<16; f,P = welch(xpn, fs=rate, nperseg=nps, return_onesided=False, detrend=False)
f=np.fft.fftshift(f); P=np.fft.fftshift(P); binw=rate/nps
ci=int(np.argmin(np.abs(f)))
carrier=10*np.log10(np.max(P[ci-3:ci+4]))           # LO leakage carrier level (dB)
def pn(off):
    band=(np.abs(np.abs(f)-off) < max(off*0.1,500))  # average a window around the offset, both sides
    return 10*np.log10(np.mean(P[band])) - carrier - 10*np.log10(binw)  # dBc/Hz
print("=== B210 LO phase noise (from DC/LO leakage @ 862.5 MHz, gain %d) ===" % gain)
for off in (1e3,5e3,10e3,50e3,100e3,1e6):
    print("  @ %6.0f kHz : %6.1f dBc/Hz" % (off/1e3, pn(off)))
# also: power within +/-2.4 kHz of carrier relative to carrier (the band that matters for C4FM symbol decisions)
close=(np.abs(f)>200)&(np.abs(f)<2400)
print("  integrated phase-noise power in +/-2.4kHz (excl carrier): %.1f dBc" %
      (10*np.log10(np.sum(P[close])) - carrier))

# ---------- 2. C4FM control-channel symbol quality ----------
fc=854.2910e6; cen=fc-0.06e6
y=cap(cen,5.0); t=np.arange(len(y))/rate
y=y*np.exp(-2j*np.pi*(fc-cen)*t)                      # shift CC to baseband
fb,Pb=welch(y,fs=rate,nperseg=1<<14,return_onesided=False); fb=np.fft.fftshift(fb);Pb=np.fft.fftshift(Pb)
snr=10*np.log10(np.mean(Pb[np.abs(fb)<6250]))-np.median(10*np.log10(Pb[(np.abs(fb)>20e3)&(np.abs(fb)<120e3)]))
taps=firwin(401,6500/(rate/2)); yf=lfilter(taps,1,y); dec=50; yd=yf[::dec]; fsd=rate/dec
inst=np.diff(np.unwrap(np.angle(yd)))*fsd/(2*np.pi); sps=fsd/4800.0
lv=np.array([-1800.,-600,600,1800])
def stats(o):
    s=inst[int(o)::int(round(sps))]; s=s[np.isfinite(s)]
    # robust gain-normalize so the outer symbols land near +/-1800
    sc=1800/ (np.percentile(np.abs(s),90)+1e-9); s=s*sc
    idx=np.argmin(np.abs(s[:,None]-lv[None,:]),axis=1); res=s-lv[idx]
    return np.std(res), s
best=min(range(int(round(sps))), key=lambda o: stats(o)[0]); evm,syms=stats(best)
# what EVM does the measured SNR predict (thermal-noise floor only)?
pred = 1800/ (10**(snr/20))   # rough: outer-symbol deviation / voltage-SNR
print("\n=== Control channel 854.2910 (C4FM) ===")
print("  in-channel SNR        : %.1f dB" % snr)
print("  recovered symbols     : %d" % len(syms))
print("  measured symbol EVM   : %.0f Hz   (levels are 1200 Hz apart; clean decode needs << 300 Hz)" % evm)
print("  EVM predicted by SNR  : %.0f Hz   (thermal noise alone)" % pred)
print("  excess over thermal   : %.0f Hz  => %s" % (max(evm-pred,0),
      "EXTRA corruption beyond noise (phase noise / ISI)" if evm> pred*1.6 else "consistent with thermal noise (signal is fine -> decoder issue)"))
for L in lv.astype(int):
    n=syms[np.abs(syms-L)<600]
    if len(n): print("    symbol %+5d Hz: mean %+6.0f std %4.0f  (%d)" % (L,np.mean(n),np.std(n),len(n)))

if HAVE:
    fig,ax=plt.subplots(1,3,figsize=(16,4.2))
    pos=f>0
    ax[0].semilogx(f[pos], 10*np.log10(P[pos])-carrier-10*np.log10(binw),lw=.7)
    ax[0].set_title("B210 LO phase noise"); ax[0].set_xlabel("offset (Hz)"); ax[0].set_ylabel("dBc/Hz")
    ax[0].grid(True,which="both",alpha=.3); ax[0].set_xlim(300,1e6)
    ax[1].hist(syms,bins=140,range=(-3200,3200),color="#3a7")
    for L in lv: ax[1].axvline(L,color="r",ls="--",alpha=.5)
    ax[1].set_title("C4FM symbol histogram (4 sharp peaks = clean)"); ax[1].set_xlabel("deviation (Hz)")
    span=int(round(2*sps)); eye=inst[:len(inst)//span*span].reshape(-1,span)
    for r in eye[:500]: ax[2].plot(r,color="b",alpha=.04,lw=.6)
    for L in lv: ax[2].axhline(L,color="r",ls="--",alpha=.4)
    ax[2].set_title("C4FM eye diagram"); ax[2].set_xlabel("sample"); ax[2].set_ylabel("Hz"); ax[2].set_ylim(-3000,3000)
    plt.tight_layout(); plt.savefig("/tmp/b210_analysis.png",dpi=95); print("\nsaved /tmp/b210_analysis.png")
else:
    print("\n(matplotlib unavailable; numeric only)")
