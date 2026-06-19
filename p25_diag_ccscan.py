#!/usr/bin/env python3
# Scan every PSERN control-channel frequency (RR SID 11628) and report, per channel:
#   SNR (peak above floor) and a "control-channel-ness" score = how continuously occupied it is.
# A live P25 control channel is ~100% duty (always transmitting the data stream) -> low temporal
# power variance + high SNR. A traffic/idle channel is bursty or empty. Goal: find the strongest,
# currently-active control channel from the EASIEST cell (non-simulcast Kangley, or nearby Duvall),
# instead of the Core Seattle/Eastside simulcast (854.2875) we were stuck on.
import numpy as np
from scipy.signal import welch
import uhd

usrp=uhd.usrp.MultiUSRP("type=b200"); ch=0
usrp.set_rx_antenna("RX2", ch)
rate=1.2e6; gain=22

CELLS = [
 ("Core Seattle/Eastside SIM", [851.8875,852.8625,853.825,854.2875]),
 ("NE King (Duvall) SIM",      [851.9875,852.4375,853.425,854.6375]),
 ("Seattle Perimeter SIM",     [851.5375,852.7875,853.675,854.4875]),
 ("South King (Renton) SIM",   [851.4625,851.8125,852.8125,853.175]),
 ("Three Sisters SIM",         [855.2125,856.2375,858.2375,859.7125]),
 ("McDonald Mtn Kangley *NON-SIM*",[857.4375,858.8875,859.4375,860.7125]),
 ("Grass Mtn Enumclaw SIM",    [858.7125]),
 ("Dodge Ridge/N Bend SIM",    [858.4625,859.4625]),
 ("Mercer Is Tunnel SIM",      [860.9625]),
]

def probe(fmhz):
    fc=fmhz*1e6; cen=fc-0.30e6; off=fc-cen
    usrp.set_rx_gain(gain,ch)
    x=np.asarray(usrp.recv_num_samps(int(rate*0.30),cen,rate,[ch],gain)).reshape(-1)
    # SNR: power in +/-6.25kHz of the channel vs nearby out-of-channel floor
    f,P=welch(x,fs=rate,nperseg=1<<12,return_onesided=False,detrend=False)
    f=np.fft.fftshift(f);P=np.fft.fftshift(P)
    sig=np.abs(f-off)<6.25e3; nz=(np.abs(f-off)>40e3)&(np.abs(f-off)<140e3)
    snr=10*np.log10(np.mean(P[sig])/np.median(P[nz]))
    # occupancy/continuity: bandpass to the channel, look at envelope steadiness over time
    t=np.arange(len(x))/rate; bb=x*np.exp(-2j*np.pi*off*t)
    win=int(rate/4800)*4
    pwr=np.convolve(np.abs(bb)**2, np.ones(win)/win, "valid")[::win]
    pwr=pwr[pwr>0]
    duty=10*np.log10(np.percentile(pwr,90)/np.percentile(pwr,10))  # small spread => steady carrier (CC-like)
    return snr, duty

print("=== PSERN control-channel scan @ p340 (gain %d) ===" % gain)
print("  cell                              freq       SNR    steadiness  guess")
for name,freqs in CELLS:
    for fm in freqs:
        snr,duty=probe(fm)
        active = snr>6 and duty<6
        guess = "ACTIVE CC?" if active else ("signal" if snr>6 else "")
        print("  %-32s %9.4f  %5.1f dB   %5.1f dB    %s" % (name, fm, snr, duty, guess))
print("\n  ACTIVE CC? = strong + steady (low dB spread) = looks like a live control channel.")
print("  Prefer Kangley (non-simulcast) > Duvall (near, small) > Core (avoid, worst simulcast).")
