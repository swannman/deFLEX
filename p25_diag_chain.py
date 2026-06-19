#!/usr/bin/env python3
# Decide between "antenna/chain caps SNR" vs "PSERN-specific (simulcast/weak)".
# For each target, capture and report how far the strongest in-band carrier sits above the
# noise floor (peak-bin minus median floor = achievable SNR on that signal through THIS
# B210 + THIS antenna). A healthy chain shows huge SNR on a blowtorch (FM/NOAA). If a
# strong NON-simulcast conventional carrier in 851-854 also clears 20+ dB but the PSERN
# simulcast control channel sticks at ~10 dB, simulcast is the culprit, not the hardware.
import numpy as np
from scipy.signal import welch
import uhd

usrp=uhd.usrp.MultiUSRP("type=b200"); ch=0
usrp.set_rx_antenna("RX2", ch)

def dynrange(center, rate, gain, secs, halfbw):
    usrp.set_rx_gain(gain, ch)
    x=np.asarray(usrp.recv_num_samps(int(rate*secs),center,rate,[ch],gain)).reshape(-1)
    pk=float(np.max(np.abs(x)))
    f,P=welch(x,fs=rate,nperseg=1<<13,return_onesided=False,detrend=False)
    f=np.fft.fftshift(f);P=np.fft.fftshift(P)
    edge=(np.abs(f)>rate*0.30)&(np.abs(f)<rate*0.45)        # quiet band edges = noise floor
    floor=np.median(P[edge])
    core=np.abs(f)<halfbw
    fc_off=f[core][np.argmax(P[core])]
    snr=10*np.log10(np.max(P[core])/floor)
    return snr, (center+fc_off)/1e6, pk

print("=== B210 chain/antenna health test (peak carrier above noise floor) ===")
print("   %-34s %8s  %10s  %s" % ("target","gain","carrier","SNR(peak-floor)"))

# 1) blowtorch references: strongest FM broadcast + NOAA wx -> prove the chain CAN show big SNR
def scan_peak(lo,hi,rate,gain):
    best=(-1,None,None)
    for c in np.arange(lo+rate/2, hi, rate*0.7):
        s,fp,pk=dynrange(c,rate,gain,0.05,rate*0.30)
        if s>best[0]: best=(s,fp,pk)
    return best
s,fp,pk=scan_peak(88e6,108e6,2.4e6,30)
print("   %-34s %8d  %8.3f MHz  %6.1f dB   (FM blowtorch ref)"%("strongest FM broadcast",30,fp,s))
s,fp,pk=dynrange(162.475e6,1.2e6,30,0.1,40e3)
print("   %-34s %8d  %8.3f MHz  %6.1f dB   (NOAA wx ref)"%("NOAA weather 162.475",30,fp,s))

# 2) the 800 band at the optimum gain: strongest carriers + the PSERN control channel
print("   %s" % ("-"*70))
for seg in [851.5e6, 853.5e6, 855.5e6, 857.5e6, 859.5e6, 861.5e6]:
    s,fp,pk=dynrange(seg,2.4e6,22,0.20,1.0e6)
    print("   %-34s %8d  %8.3f MHz  %6.1f dB"%("strongest carrier in %.1f-%.1f"%((seg-1.2e6)/1e6,(seg+1.2e6)/1e6),22,fp,s))
s,fp,pk=dynrange(854.2875e6-0.4e6,2.4e6,22,0.4,8e3)
print("   %-34s %8d  %8.3f MHz  %6.1f dB   (PSERN simulcast CC)"%("PSERN control 854.2875",22,fp,s))

print("\n  if FM/NOAA show 30-50 dB but the best 800 carrier barely clears ~10 dB ->")
print("  the chain is healthy; the 800 signal is simply weak/distorted at this antenna (simulcast).")
print("  if EVERYTHING (incl. FM) caps near 10-15 dB -> the antenna/feedline/chain is the limiter.")
