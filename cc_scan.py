#!/usr/bin/env python3
# Which of the simulcast's control-channel candidates is ACTIVE right now? DDC each from one wideband
# grab and run the control decode -- the live CC shows NAC 0x3A5 + many valid NIDs + TSBK blocks.
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p25_core as P
from scipy.signal import firwin, upfirdn
import uhd
rate = 4.8e6; cen = 852.7e6; gain = float(os.environ.get("P25_GAIN", "32"))
CCS = [851.8875e6, 852.8625e6, 853.825e6, 854.28750e6]
SECS = 5.0
u = uhd.usrp.MultiUSRP("type=b200"); u.set_rx_antenna("RX2", 0)
raw = np.asarray(u.recv_num_samps(int(rate * SECS), cen, rate, [0], gain)).astype(np.complex64)[0]
n = np.arange(len(raw)); taps = firwin(1201, 12000.0 / (rate / 2)).astype(np.float32)
dec = int(round(rate / 48000.0))
print("scanning %d CC candidates (%.1fs grab):" % (len(CCS), SECS))
for f in CCS:
    x = upfirdn(taps, (raw * np.exp(-2j * np.pi * (f - cen) * n / rate)).astype(np.complex64), 1, dec)
    r = P.process(x.astype(np.complex64), 48000.0, fc=f)
    nac = ("0x%03X" % r["nac"]) if r.get("nac") else "--"
    print("  %.4f MHz:  acq %.2f   NID-valid %3d   NAC %s   TSBKs %d %s" % (
        f / 1e6, r.get("max_corr", 0), r.get("n_bch_valid", 0), nac, len(r.get("tsbk_blocks", [])),
        "  <-- ACTIVE CC" if r.get("n_bch_valid", 0) > 10 and nac == "0x3A5" else ""))
