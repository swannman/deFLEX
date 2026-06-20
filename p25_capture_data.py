#!/usr/bin/env python3
# Wide-IQ harvest: ONE sustained capture of the whole 850-855 MHz 800-band window contains the
# control channel AND every voice/data channel PSERN uses here -- so we DDC any granted channel out
# of the SAME recording, time-aligned with its control grant, with no retuning. This decodes the
# control channel for the SNDCP data-channel grant, then DDCs that channel from the same capture and
# scans for the (infrequent, bursty) data transmission, saving its C4FM baseband for offline PDU
# decode (p25_data.py). Voice channels DDC out of the same stream identically.
import os, sys, json, numpy as np
from scipy.signal import firwin, upfirdn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p25_core as P, p25_tsbk as TB
import uhd

rate=4.8e6; gain=float(os.environ.get("P25_GAIN","32")); SECS=float(sys.argv[1]) if len(sys.argv)>1 else 45.0
cen=852.7e6; CTRL=854.28750e6; OUT="/tmp"
usrp=uhd.usrp.MultiUSRP("type=b200"); usrp.set_rx_antenna("RX2",0)
print("capturing %.0fs wideband @ %.3f MHz (%.1f MHz span)..."%(SECS,cen/1e6,rate/1e6))
x=np.asarray(usrp.recv_num_samps(int(rate*SECS),cen,rate,[0],gain)).reshape(-1).astype(np.complex64)
n=np.arange(len(x))
def ddc(freq,bw):
    dec=int(round(rate/48000.0)); taps=firwin(1201,bw/(rate/2)).astype(np.float32)
    return upfirdn(taps,(x*np.exp(-2j*np.pi*(freq-cen)*n/rate)).astype(np.complex64),1,dec), rate/dec

# 1) decode the control channel from the SAME capture to find the data-channel grant + band plan
yc,fsc=ddc(CTRL,12000.0); iden={}; dgrants=set()
chunk=int(2*fsc)
for i in range(max(1,len(yc)//chunk)):
    r=P.process(yc[i*chunk:(i+1)*chunk],fsc,fc=CTRL); iden.update(r["iden"])
    for blk in r.get("tsbk_blocks",[]):
        e=TB.parse(blk)
        if e.get("kind") in ("data_ch","data_grant") and e.get("ch"): dgrants.add(e["ch"])
try: iden.update({int(k):tuple(v) for k,v in json.load(open(os.path.expanduser("~/p25_iden.json"))).items()})
except Exception: pass
freqs=sorted({round(P.chan_freq(iden,(c>>12)&0xF,c&0xFFF),5) for c in dgrants if P.chan_freq(iden,(c>>12)&0xF,c&0xFFF)})
print("control decoded; SNDCP data-channel grant freqs (MHz):", freqs)
if not freqs: print("no data grant resolved this window"); sys.exit(0)

# 2) DDC each candidate data channel out of the SAME capture and scan for the C4FM burst
fsd=None; saved=[]
for fr in freqs:
    yd,fsd=ddc(fr*1e6,12000.0)
    disc=np.angle(yd[1:]*np.conj(yd[:-1]))*fsd/(2*np.pi)
    w=int(fsd); act=[]
    for i in range(len(disc)//w):
        s=disc[i*w:(i+1)*w]; s=s-np.median(s[np.abs(s)<4000]); s=s[np.abs(s)<3000]
        act.append(float(np.mean(np.abs(s)>1200)) if len(s) else 0.0)   # outer-rail fraction
    act=np.array(act); active=list(np.where(act>0.3)[0])
    print("  %.4f MHz: outer-rail/sec max %.2f, active windows(>0.3): %s"%(fr,act.max() if len(act) else 0,active))
    if act.max()>0.3:
        base="%s/p25_data_%.4fMHz"%(OUT,fr); yd.astype(np.complex64).tofile(base+".cfile")
        json.dump({"freq_hz":fr*1e6,"fs":fsd,"sym_rate":4800,"active_sec":[int(a) for a in active],
                   "dtype":"complex64"},open(base+".json","w"))
        saved.append(base); print("    -> SAVED %s.cfile (active C4FM present)"%base)
print("saved data-channel basebands with activity:", saved or "none (no data burst in this window; capture longer)")
