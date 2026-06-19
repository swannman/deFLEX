#!/usr/bin/env python3
# Wideband power census on the B210: what is actually hitting the front end?
# Sweep 80-1000 MHz at a fixed modest gain, build one stitched PSD, integrate into
# named bands, and rank them against our target (PSERN/Sno911 P25, 851-862 MHz).
# The strongest NON-target band is the overloader a preselector must reject; how many
# dB it exceeds our band is the dynamic-range demand the bare B210 is losing to.
import numpy as np
from scipy.signal import welch
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; HAVE=True
except Exception: HAVE=False
import uhd

usrp = uhd.usrp.MultiUSRP("type=b200"); ch=0
usrp.set_rx_antenna("RX2", ch)
rate=8e6; gain=20            # modest, roughly linear gain so the census reflects real relative levels
usable=3.0e6                 # keep |f|<3 MHz of each tune (avoid DC spike + band edges)
f0, f1, step = 80e6, 1000e6, 6e6
secs=0.06

def cap(center, s):
    return np.asarray(usrp.recv_num_samps(int(rate*s), center, rate, [ch], gain)).reshape(-1)

freqs=[]; psd=[]           # stitched spectrum (MHz, dB)
nps=1<<13
peakf=None; peakdb=-1e9; clipmax=0.0
for c in np.arange(f0, f1+1, step):
    x=cap(c, secs)
    clipmax=max(clipmax, float(np.max(np.abs(x))))
    f,P=welch(x, fs=rate, nperseg=nps, return_onesided=False, detrend=False)
    f=np.fft.fftshift(f); P=np.fft.fftshift(P)
    m=np.abs(f)<usable
    fa=(c+f[m])/1e6; Pa=10*np.log10(P[m]+1e-20)
    freqs.append(fa); psd.append(Pa)
    j=np.argmax(Pa)
    if Pa[j]>peakdb: peakdb=Pa[j]; peakf=fa[j]
freqs=np.concatenate(freqs); psd=np.concatenate(psd)
order=np.argsort(freqs); freqs=freqs[order]; psd=psd[order]

# uncalibrated dB; report everything relative to our target band's median
BANDS=[
 ("FM broadcast",        88,   108),
 ("VHF airband",        118,   137),
 ("VHF hi (PS/pager)",  148,   175),
 ("UHF business/PS",    450,   470),
 ("700 LTE down",       728,   768),
 ("700 MHz public sfty",769,   775),
 ("*** 851-862 P25 (TARGET)", 851, 862),
 ("862-869 P25/SMR",    862,   869),
 ("850 cellular down",  869,   894),
 ("900 ISM",            902,   928),
 ("925-960 (E-GSM/misc)",925,  960),
]
def bandpow(lo,hi):
    m=(freqs>=lo)&(freqs<hi)
    if not np.any(m): return None,None
    seg=psd[m]
    return 10*np.log10(np.mean(10**(seg/10))), np.max(seg)   # mean & peak dB
tgt_mean,_=bandpow(851,862)
print("=== B210 wideband power census (gain %d, uncalibrated dB; ref = target band mean) ===" % gain)
print("    %-26s %8s %8s   %s" % ("band (MHz)","mean","peak","vs target"))
rows=[]
for name,lo,hi in BANDS:
    mean,peak=bandpow(lo,hi)
    if mean is None: continue
    rel=mean-tgt_mean
    rows.append((name,lo,hi,mean,peak,rel))
    print("    %-26s %8.1f %8.1f   %+6.1f dB" % ("%s %d-%d"%(name,lo,hi), mean, peak, rel))
worst=max((r for r in rows if "TARGET" not in r[0]), key=lambda r:r[3])
print("\n  strongest single carrier in sweep : %.3f MHz  (%.1f dB)" % (peakf, peakdb))
print("  worst non-target BAND            : %s  (%.1f dB, %+.1f dB over target)" % (worst[0], worst[3], worst[5]))
print("  ADC peak |sample| this sweep      : %.3f  (1.0 = full scale; >~0.9 = clipping at gain %d)" % (clipmax, gain))
print("\n  read: a preselector must reject the worst non-target band; its dB-over-target is")
print("        roughly the headroom the bare B210 is forced to give up (-> low gain -> low SNR).")

if HAVE:
    plt.figure(figsize=(15,5))
    plt.plot(freqs,psd,lw=.4,color="#234")
    for name,lo,hi in BANDS:
        c = "#e33" if "TARGET" in name else "#39c"
        plt.axvspan(lo,hi,color=c,alpha=.12)
        plt.text((lo+hi)/2, np.percentile(psd,99), name.replace("*** ",""), rotation=90,
                 va="top", ha="center", fontsize=6, color=c)
    plt.title("B210 wideband power census 80-1000 MHz (gain %d) — red = P25 target band"%gain)
    plt.xlabel("MHz"); plt.ylabel("PSD (dB, uncal)"); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig("/tmp/b210_sweep.png",dpi=95); print("\nsaved /tmp/b210_sweep.png")
