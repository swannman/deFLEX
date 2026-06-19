#!/usr/bin/env python3
# Quantitative: (1) are we actually hearing the PSERN P25 control channel at 854.2875, and
# (2) what is the EXACT tuning/oscillator offset of this B210 clone?
#
# PSERN is simulcast => its transmitters are GPS-frequency-locked => 854.28750 MHz is an
# absolute reference. A P25 C4FM control channel carries scrambled data, so its four symbol
# deviations (+/-600, +/-1800 Hz) are balanced over time and the MEAN of the FM-discriminated
# instantaneous frequency == our residual carrier offset (clone osc error). The histogram of
# that instantaneous frequency should show 4 peaks at +/-600/+/-1800 Hz IF we're truly hearing
# C4FM (proof of reception); peak width vs. ideal indicates simulcast smear.
import numpy as np
from scipy.signal import welch, firwin, lfilter
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; HAVE=True
except Exception: HAVE=False
import uhd

usrp=uhd.usrp.MultiUSRP("type=b200"); ch=0
usrp.set_rx_antenna("RX2", ch)
rate=2.4e6; gain=22
fc=854.28750e6                  # nominal PSERN core CC (GPS-locked at tx)
shift=0.30e6                    # tune low so CC sits at +300kHz, clear of DC/LO leakage
cen=fc-shift

def cap(secs):
    usrp.set_rx_gain(gain,ch)
    return np.asarray(usrp.recv_num_samps(int(rate*secs),cen,rate,[ch],gain)).reshape(-1)

x=cap(6.0); t=np.arange(len(x))/rate
y=x*np.exp(-2j*np.pi*shift*t)            # bring CC to baseband (using nominal -> any residual = offset)

# SNR / presence
f,P=welch(y,fs=rate,nperseg=1<<14,return_onesided=False,detrend=False)
f=np.fft.fftshift(f);P=np.fft.fftshift(P)
sig=np.abs(f)<6.25e3; nz=(np.abs(f)>40e3)&(np.abs(f)<160e3)
snr=10*np.log10(np.mean(P[sig])/np.median(P[nz]))

# channel filter +/-6.25 kHz, FM discriminate
taps=firwin(801, 6500/(rate/2)); yf=lfilter(taps,1,y)
env=np.abs(yf); thr=np.percentile(env,40)        # CC is ~continuous; gate out only deep fades/noise
inst=np.diff(np.unwrap(np.angle(yf)))*rate/(2*np.pi)
g=env[1:]>thr; inst_g=inst[g]
inst_g=inst_g[np.isfinite(inst_g)]
inst_g=inst_g[np.abs(inst_g)<4000]               # keep within plausible C4FM range

offset=np.median(inst_g)                          # robust residual carrier offset (Hz)
ppm=offset/fc*1e6
print("=== B210 reception + offset test @ PSERN CC %.5f MHz (gain %d) ===" % (fc/1e6,gain))
print("  in-channel SNR              : %.1f dB   (>~6 => signal present)" % snr)
print("  duty (env>gate)             : %.0f%%   (P25 CC is ~continuous)" % (100*np.mean(env>thr)))
print("  EXACT freq offset (residual): %+.0f Hz" % offset)
print("  => oscillator error          : %+.2f ppm" % ppm)
print("  op25 C4FM tracking pulls in ~+/-1500 Hz; |offset|=%.0f Hz is %s" %
      (abs(offset), "WITHIN range (freq not the blocker)" if abs(offset)<1500 else "TOO LARGE (needs -q correction / calibration)"))

# C4FM symbol-level proof: histogram of instantaneous freq about the corrected center
ic=inst_g-offset
lv=np.array([-1800.,-600,600,1800]); pk=[]
for L in lv:
    w=ic[np.abs(ic-L)<300]
    pk.append((L, np.mean(w) if len(w) else float("nan"), np.std(w) if len(w) else float("nan"), len(w)))
print("\n  C4FM level check (proves we hear the control channel):")
print("    ideal   measured-mean   spread   N")
for L,m,s,n in pk:
    print("    %+5d Hz   %+7.0f Hz   %5.0f Hz  %6d" % (L,m,s,n))
four = sum(1 for _,m,_,n in pk if n>200 and np.isfinite(m))
print("  -> %d/4 C4FM levels populated => %s" % (four, "DEFINITELY hearing the P25 CC" if four>=4 else
      ("partial / noisy" if four>=2 else "NOT seeing C4FM structure (likely noise/wrong)")))

if HAVE:
    fig,ax=plt.subplots(1,2,figsize=(12,4.2))
    ax[0].semilogy(f/1e3,P); ax[0].set_xlim(-30,30); ax[0].axvspan(-6.25,6.25,color="r",alpha=.1)
    ax[0].set_title("spectrum around CC (kHz)"); ax[0].set_xlabel("kHz from 854.2875")
    ax[1].hist(ic,bins=160,range=(-3000,3000),color="#37a")
    for L in lv: ax[1].axvline(L,color="r",ls="--",alpha=.6)
    ax[1].set_title("instantaneous freq (4 peaks = C4FM)"); ax[1].set_xlabel("Hz (offset-corrected)")
    plt.tight_layout(); plt.savefig("/tmp/b210_offset.png",dpi=95); print("\nsaved /tmp/b210_offset.png")
