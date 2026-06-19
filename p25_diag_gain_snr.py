#!/usr/bin/env python3
# Does the B210 just need MORE gain? The wideband census showed only 1.6% ADC full-scale at
# gain 20 -> ~35 dB of headroom unused, and no dominant overloader. If the real limiter is
# noise figure at the low gains we were running (0-8), then SNR should climb with gain until
# the front end finally compresses. Measure in-channel SNR + ADC fill on the PSERN control
# channel across the whole gain range and find the sweet spot.
import numpy as np
from scipy.signal import welch
import uhd

usrp = uhd.usrp.MultiUSRP("type=b200"); ch=0
usrp.set_rx_antenna("RX2", ch)
rate=2.4e6
fc=854.2875e6                 # PSERN core control channel
cen=fc-0.4e6                  # offset so the CC isn't on DC
def cap(center,g,s):
    usrp.set_rx_gain(g, ch)
    return np.asarray(usrp.recv_num_samps(int(rate*s), center, rate, [ch], g)).reshape(-1)

print("=== B210 SNR vs gain on PSERN CC %.4f MHz ===" % (fc/1e6))
print("   gain   ADC_peak  fill%%   in-chan_SNR   note")
best=None
for g in [6,14,22,30,38,46,54,62,70]:
    x=cap(cen,g,0.4)
    pk=float(np.max(np.abs(x)))
    f,P=welch(x,fs=rate,nperseg=1<<13,return_onesided=False,detrend=False)
    f=np.fft.fftshift(f); P=np.fft.fftshift(P)
    off=fc-cen
    sig=(np.abs(f-off)<6.25e3)                       # +/-6.25 kHz around the CC
    noise=((np.abs(f-off)>40e3)&(np.abs(f-off)<200e3))# nearby out-of-channel floor
    snr=10*np.log10(np.mean(P[sig]))-10*np.log10(np.median(P[noise]))
    note=""
    if pk>0.9: note="CLIPPING"
    elif pk>0.5: note="getting hot"
    rec=(snr, g, pk)
    if best is None or snr>best[0]: best=rec
    print("   %4d   %7.3f  %5.1f   %8.1f dB   %s" % (g, pk, pk*100, snr, note))
print("\n  best SNR: %.1f dB at gain %d (ADC peak %.3f)" % best)
print("  P25 C4FM typically needs ~ >12-15 dB in-channel SNR for clean FEC-passing decode.")
if best[0] >= 14:
    print("  -> verdict: enough SNR exists at the right gain; this is a GAIN/config issue, NOT a filter.")
else:
    print("  -> verdict: SNR still short even at best gain; signal really is weak (antenna/feedline/simulcast).")
