#!/usr/bin/env python3
# 2-antenna MRC capture of the P25 data channel + PDU decode. Captures dual-channel wideband,
# decodes control to resolve the (current) SNDCP data channel, DDCs it from BOTH antennas, MRC-
# combines (per-window co-phase, weighted by Phase-1 frame-sync correlation), and runs the PDU
# decoder on ant0 / ant1 / MRC. The data channel is marginal/intermittent here, so this is the SNR
# push to get header-CRC-valid PDUs; the best baseband is saved for offline iteration.
import os, sys, json, numpy as np
from scipy.signal import firwin, upfirdn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p25_core as P, p25_tsbk as TB, p25_data as D
import uhd

rate=4.8e6; gain=float(os.environ.get("P25_GAIN","32")); SECS=float(sys.argv[1]) if len(sys.argv)>1 else 30.0
cen=852.7e6; CTRL=854.28750e6
usrp=uhd.usrp.MultiUSRP("type=b200")
for c in (0,1): usrp.set_rx_antenna("RX2",c)
print("capturing %.0fs 2-ch wideband..."%SECS)
raw=np.asarray(usrp.recv_num_samps(int(rate*SECS),cen,rate,[0,1],gain)).astype(np.complex64)
if raw.ndim==1: raw=raw.reshape(1,-1)
nch=raw.shape[0]; n=np.arange(raw.shape[1])
def ddc(x,freq,bw):
    dec=int(round(rate/48000.0)); taps=firwin(1201,bw/(rate/2)).astype(np.float32)
    return upfirdn(taps,(x*np.exp(-2j*np.pi*(freq-cen)*n/rate)).astype(np.complex64),1,dec)
# resolve current data channel from control
yc=ddc(raw[0],CTRL,12000.0); iden={}; dgr=set()
ch=int(2*48000)
for i in range(max(1,len(yc)//ch)):
    r=P.process(yc[i*ch:(i+1)*ch],48000.0,fc=CTRL); iden.update(r["iden"])
    for blk in r.get("tsbk_blocks",[]):
        e=TB.parse(blk)
        if e.get("kind") in ("data_ch","data_grant") and e.get("ch"): dgr.add(e["ch"])
try: iden.update({int(k):tuple(v) for k,v in json.load(open(os.path.expanduser("~/p25_iden.json"))).items()})
except Exception: pass
freqs=sorted({round(P.chan_freq(iden,(c>>12)&0xF,c&0xFFF),5) for c in dgr if P.chan_freq(iden,(c>>12)&0xF,c&0xFFF)})
print("data-channel grants (MHz):", freqs)
if not freqs: print("no data grant this window"); sys.exit(0)

def fsync_corr(y):                                  # Phase-1 frame-sync correlation strength
    try: return D._frontend(y,48000.0)[4]
    except Exception: return 0.0
def mrc(ys):
    w=[fsync_corr(y)**2 for y in ys]; ref=int(np.argmax(w)); y0=ys[ref]
    out=np.array(y0,dtype=np.complex64)*w[ref]; win=4800
    for c in range(len(ys)):
        if c==ref: continue
        b=ys[c]; yy=np.empty_like(y0)
        for i in range(0,len(y0),win):
            a=y0[i:i+win]; bb=b[i:i+win]; h=np.vdot(a[:len(bb)],bb)/(np.vdot(a[:len(bb)],a[:len(bb)])+1e-12)
            yy[i:i+len(bb)]=(np.conj(h)/(abs(h)+1e-12))*bb
        out=out+w[c]*yy
    return out.astype(np.complex64)

best=None
for fr in freqs:
    ys=[ddc(raw[c],fr*1e6,12000.0) for c in range(nch)]; N=min(len(y) for y in ys); ys=[y[:N] for y in ys]
    comb=mrc(ys)
    print("data ch %.4f MHz:"%fr)
    for lbl,y in [("ant0",ys[0])]+([("ant1",ys[1])] if nch>1 else [])+[("MRC ",comb)]:
        r=D.decode_pdus(y,48000.0)
        ok=sum(1 for p in r["pdus"] if p["payload_ok"]);
        print("  %s: corr %.2f, NID %d, PDU(0xC) %d, hdrCRC-OK %d, payloadCRC-OK %d"%(
            lbl,r["max_corr"],r["frames"],r.get("pdu_frames",0),len(r["pdus"]),ok))
        for p in r["pdus"][:6]:
            po="OK" if p["payload_ok"] else ("FAIL" if p["payload_ok"] is False else "?")
            print("    fmt=0x%02x sap=%d blks=%d payCRC=%s hdr=%s"%(p["fmt"],p["sap"],p["blks"],po," ".join("%02x"%b for b in p["header"])))
        if best is None or len(r["pdus"])>best[0]: best=(len(r["pdus"]),fr,y)
if best and best[0]>0:
    base="/tmp/p25_data2_%.4fMHz"%best[1]; best[2].astype(np.complex64).tofile(base+".cfile")
    print("saved best data baseband (%d PDUs): %s.cfile"%(best[0],base))
