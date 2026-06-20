#!/usr/bin/env python3
# p25_decoder.py — one-shot P25 Phase-1 C4FM control-channel decode of a single B210 capture,
# built on p25_core. From-scratch DSP that beats op25 (op25 can't acquire this clone's +2.7 kHz
# offset). For continuous live reception + live grant printing, use p25_receiver.py. See docs/p25.md.
#   python3 p25_decoder.py                         # one 12 s capture, PSERN Core CC
#   P25_DIVERSITY=1 P25_SECS=8 python3 p25_decoder.py
# Env: P25_GAIN (22), P25_SECS (12), P25_DIVERSITY (0/1), P25_ANT2 (RX2).
import os, sys
import numpy as np, uhd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p25_core as P

rate=2.4e6; gain=float(os.environ.get("P25_GAIN","22")); SECS=float(os.environ.get("P25_SECS","12"))
fc=854.28750e6; shift=0.30e6; cen=fc-shift
DIV=os.environ.get("P25_DIVERSITY","0")=="1"; ANT2=os.environ.get("P25_ANT2","RX2")
usrp=uhd.usrp.MultiUSRP("type=b200"); chans=[0,1] if DIV else [0]
usrp.set_rx_antenna("RX2",0); usrp.set_rx_gain(gain,0)
if DIV: usrp.set_rx_antenna(ANT2,1); usrp.set_rx_gain(gain,1)
data=np.asarray(usrp.recv_num_samps(int(rate*SECS),cen,rate,chans,gain))
if data.ndim==1: data=data[None,:]
y,div=P.to_baseband(data,rate,shift,diversity=DIV)
if div:
    print("DIVERSITY (2-ch SNR-weighted MRC): ch0 SNR=%.1f dB, ch1 SNR=%.1f dB"
          % (10*np.log10(div["snr0"]),10*np.log10(div["snr1"])))
r=P.process(y,rate,fc=fc)

print("offset %+.0f Hz (%.2f ppm) + tracked drift span %.0f Hz" % (r["offset_hz"],r["offset_hz"]/fc*1e6,r["drift_hz"]))
print("ACQUISITION: max corr %.2f, %d peaks, %d frames, mean sync %.1f/24 => %s"
      % (r["max_corr"],r["n_peaks"],r["n_frames"],r["mean_sync"],"LOCKED ✅" if r["locked"] else "ACQUIRING"))
if r["nac"] is not None:
    print("NID BCH(63,16): %d/%d frames valid (mean %.1f errs corrected); NAC=0x%03X%s; DUIDs %s"
          % (r["n_bch_valid"],r["n_total_frames"],r["mean_bch_err"],r["nac"],
             "  ✅ matches RadioReference PSERN Core" if r["nac"]==P.PSERN_NAC else "",
             {("0x%X/%s"%(k,P.DUID.get(k,"?"))):v for k,v in sorted(r["duids"].items(),key=lambda kv:-kv[1])}))
else:
    print("NID BCH: no valid frames this capture (SNR/timing)")
print("TSBK (soft Viterbi + CRC-16, time-diversity combined): %d unique valid (%d solo + %d soft-combined); opcodes %s"
      % (r["n_tsbk"],r["n_solo"],r["n_combine"],
         {("0x%02X/%s"%(o,P.OPN.get(o,"?"))):n for o,n in sorted(r["opcodes"].items(),key=lambda kv:-kv[1])}))
if r["sysinfo"]:
    s=r["sysinfo"]; w=s.get("WACN"); sy=s.get("SYSID")
    print("  system: WACN=%s SYSID=%s RFSS=%s SITE=%s%s"
          % (("0x%05X"%w if w is not None else "?"),("0x%03X"%sy if sy is not None else "?"),
             s.get("RFSS","?"),s.get("SITE","?")," ✅ PSERN" if w==0xBEE00 and sy==0x3AB else ""))
if r["iden"]:
    print("  iden->freq table: %s" % {i:"base %.4f MHz / %d Hz"%(b*5/1e6,sp*125) for i,(b,sp) in r["iden"].items()})
if r["grants"]:
    seen={}
    for iden,chan,tg,_ in r["grants"]: seen.setdefault(tg,[0,iden,chan]); seen[tg][0]+=1
    print("  🎙  TALKGROUPS GRANTED:")
    for tg in sorted(seen,key=lambda t:-seen[t][0]):
        n,iden,chan=seen[tg]; fr=P.chan_freq(r["iden"],iden,chan)
        print("    TG %-6d  x%-2d  %s" % (tg,n,("voice %.5f MHz"%fr) if fr else "(freq: need IDEN_UP)"))
elif r["n_tsbk"]:
    print("  → decoding live control content; no voice grant in this window (grants need someone keyed up)")
