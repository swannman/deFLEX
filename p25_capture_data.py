#!/usr/bin/env python3
# Capture the PSERN SNDCP data channel for offline PDU decode. Wideband capture covers control +
# the 851-855 band; decode control to find the SNDCP data-channel grant (TSBK 0x16) and resolve its
# frequency via the IDEN band plan, then DDC that channel to a C4FM baseband and save it. The data
# channel is Phase-1 FDMA C4FM (same PHY as control), so p25_data.py can reuse the p25_core
# front-end to decode the data PDUs (header CRC16 + data CRC32 -> SNDCP/IP payload).
import os, sys, json, numpy as np
from scipy.signal import firwin, upfirdn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p25_core as P, p25_tsbk as TB
import uhd

rate=4.8e6; gain=float(os.environ.get("P25_GAIN","32")); SECS=float(sys.argv[1]) if len(sys.argv)>1 else 20.0
cen=852.5e6; CTRL=854.28750e6; OUT="/tmp"
usrp=uhd.usrp.MultiUSRP("type=b200"); usrp.set_rx_antenna("RX2",0)
x=np.asarray(usrp.recv_num_samps(int(rate*SECS),cen,rate,[0],gain)).reshape(-1).astype(np.complex64)
n=np.arange(len(x))
def ddc(freq,bw):
    dec=int(round(rate/48000.0)); taps=firwin(1201,bw/(rate/2)).astype(np.float32)
    return upfirdn(taps,(x*np.exp(-2j*np.pi*(freq-cen)*n/rate)).astype(np.complex64),1,dec), rate/dec
yc,fsc=ddc(CTRL,12000.0); res=P.process(yc,fsc,fc=CTRL); iden=dict(res["iden"])
try: iden.update({int(k):tuple(v) for k,v in json.load(open(os.path.expanduser("~/p25_iden.json"))).items()})
except Exception: pass
print("control acq %.2f NAC 0x%s, iden %s"%(res["max_corr"],("%03X"%res["nac"]) if res["nac"] else "--",dict(iden)))
# find the SNDCP data-channel grant among the TSBKs and resolve its frequency
dch=[]
for blk in res.get("tsbk_blocks",[]):
    e=TB.parse(blk)
    if e.get("kind") in ("data_ch","data_grant"):
        ch=e.get("ch")
        if ch:
            fr=P.chan_freq(iden,(ch>>12)&0xF,ch&0xFFF)
            if fr: dch.append((ch,fr))
dch=sorted(set(dch))
print("SNDCP data-channel grants:", [("0x%X"%c,"%.4f MHz"%f) for c,f in dch])
if not dch:
    print("no SNDCP data channel resolved this window; retry"); sys.exit(0)
ch,fr=dch[0]; fhz=fr*1e6
yd,fsd=ddc(fhz,12000.0)
base="%s/p25_data_ch0x%X_%.4fMHz"%(OUT,ch,fr)
yd.astype(np.complex64).tofile(base+".cfile")
json.dump({"channel":ch,"freq_hz":fhz,"fs":fsd,"sym_rate":4800,"dtype":"complex64","note":"PSERN SNDCP data channel C4FM"},
          open(base+".json","w"),indent=1)
print("SAVED data channel: %s.cfile (%.1f MB) @ %.4f MHz"%(base,os.path.getsize(base+".cfile")/1e6,fr))
print("  -> decode PDUs offline with p25_data.py")
