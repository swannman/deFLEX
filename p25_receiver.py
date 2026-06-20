#!/usr/bin/env python3
# p25_receiver.py — continuous P25 control-channel receiver for the B210. Streams the SDR in
# chunks, decodes each via p25_core, and prints live talkgroup GRANTS (deduped) as they happen,
# accumulating the IDEN_UP channel->frequency table so TGIDs resolve to voice frequencies. This
# is the path to the goal: watch the control channel, follow grants. Ctrl-C to stop.
#   python3 p25_receiver.py                      # PSERN Core CC, single antenna
#   python3 p25_receiver.py --diversity          # 2-channel spatial MRC (needs 2nd antenna)
#   python3 p25_receiver.py --minutes 10 --chunk 4
import os, sys, time, argparse
import numpy as np, uhd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p25_core as P

def main():
    ap=argparse.ArgumentParser(description="continuous P25 control-channel receiver")
    ap.add_argument("--freq",type=float,default=854.28750e6, help="control channel Hz (default PSERN Core)")
    ap.add_argument("--gain",type=float,default=22)
    ap.add_argument("--chunk",type=float,default=4.0, help="seconds of IQ per decode pass")
    ap.add_argument("--minutes",type=float,default=0, help="run time; 0 = until Ctrl-C")
    ap.add_argument("--diversity",action="store_true", help="2-channel spatial MRC")
    ap.add_argument("--ant2",default="RX2", help="2nd RX antenna port for diversity")
    ap.add_argument("--dedup",type=float,default=15.0, help="seconds to suppress a repeated TG/channel grant")
    a=ap.parse_args()
    rate=2.4e6; shift=0.30e6; cen=a.freq-shift
    usrp=uhd.usrp.MultiUSRP("type=b200"); chans=[0,1] if a.diversity else [0]
    usrp.set_rx_antenna("RX2",0); usrp.set_rx_gain(a.gain,0)
    if a.diversity: usrp.set_rx_antenna(a.ant2,1); usrp.set_rx_gain(a.gain,1)

    IDEN={}; SYS={}; last={}; t0=time.time()
    n_chunk=tot_frames=tot_valid=tot_grants=0
    print("# P25 live receiver @ %.5f MHz  gain %g  chunk %gs%s — Ctrl-C to stop"
          % (a.freq/1e6,a.gain,a.chunk,"  [2-ch diversity]" if a.diversity else ""))
    try:
        while a.minutes==0 or (time.time()-t0)<a.minutes*60:
            data=np.asarray(usrp.recv_num_samps(int(rate*a.chunk),cen,rate,chans,a.gain))
            if data.ndim==1: data=data[None,:]
            y,div=P.to_baseband(data,rate,shift,diversity=a.diversity)
            r=P.process(y,rate,fc=a.freq)
            n_chunk+=1; tot_frames+=r["n_frames"]; tot_valid+=r["n_bch_valid"]
            for k,v in r["iden"].items(): IDEN[k]=v
            SYS.update(r["sysinfo"])
            line="%s  acq %.2f  frames %2d  NID✓ %2d (err %.1f)  TSBK %d" % (
                time.strftime("%H:%M:%S"), r["max_corr"], r["n_frames"], r["n_bch_valid"],
                r["mean_bch_err"], r["n_tsbk"])
            if div: line+="  [div %.0f/%.0f dB]" % (10*np.log10(div["snr0"]),10*np.log10(div["snr1"]))
            if r["nac"] is not None and r["nac"]!=P.PSERN_NAC: line+="  NAC 0x%03X?"%r["nac"]
            print(line, flush=True)
            for iden,chan,tg,src in r["grants"]:
                key=(tg,chan); now=time.time()
                if key in last and now-last[key]<a.dedup: last[key]=now; continue
                last[key]=now; tot_grants+=1
                fr=P.chan_freq(IDEN,iden,chan)
                where=("%.5f MHz"%fr) if fr else "ch %d-%d (freq pending IDEN_UP)"%(iden,chan)
                print("   🎙  GRANT  TG %-6d  %s%s" % (tg, where, ("  src %d"%src) if src else ""), flush=True)
    except KeyboardInterrupt:
        print()
    dt=time.time()-t0
    print("# stopped: %d chunks / %.0fs — %d frames, %d NID-valid, %d unique grants"
          % (n_chunk,dt,tot_frames,tot_valid,tot_grants))
    if SYS:
        w=SYS.get("WACN"); s=SYS.get("SYSID")
        print("# system: WACN=%s SYSID=%s RFSS=%s SITE=%s" %
              (("0x%05X"%w if w is not None else "?"),("0x%03X"%s if s is not None else "?"),
               SYS.get("RFSS","?"),SYS.get("SITE","?")))
    if IDEN:
        print("# iden->freq: %s" % {i:"base %.4f MHz / %d Hz"%(b*5/1e6,sp*125) for i,(b,sp) in IDEN.items()})

if __name__=="__main__": main()
