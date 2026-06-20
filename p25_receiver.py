#!/usr/bin/env python3
# p25_receiver.py — REAL-TIME continuous P25 control-channel receiver for the B210.
# A reader THREAD streams the SDR continuously (UHD rx_streamer) into a drop-oldest queue so the
# SDR is never blocked by decoding; the main loop feeds a p25_core.P25Stream that decodes
# overlapped windows and prints talkgroup GRANTS live as keyups happen, accumulating the IDEN_UP
# channel->frequency table. No capture-then-process gaps. Ctrl-C to stop.
#   python3 p25_receiver.py                 # PSERN Core CC, real-time
#   python3 p25_receiver.py --minutes 10
import os, sys, time, argparse, threading, queue, json
import numpy as np, uhd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p25_core as P

def load_iden(path):
    try:
        with open(path) as fh: return {int(k):tuple(v) for k,v in json.load(fh).items()}
    except Exception: return {}
def save_iden(path, iden):
    try:
        with open(path,"w") as fh: json.dump({str(k):list(v) for k,v in iden.items()}, fh)
    except Exception as e: print("# iden save failed:",e, file=sys.stderr)

def main():
    ap=argparse.ArgumentParser(description="real-time P25 control-channel receiver")
    ap.add_argument("--freq",type=float,default=854.28750e6, help="control channel Hz (PSERN Core)")
    ap.add_argument("--gain",type=float,default=22)
    ap.add_argument("--rate",type=float,default=1.2e6)
    ap.add_argument("--minutes",type=float,default=0, help="run time; 0 = until Ctrl-C")
    ap.add_argument("--dedup",type=float,default=15.0)
    ap.add_argument("--idenfile",default=os.path.join(os.path.dirname(os.path.abspath(__file__)),"p25_iden.json"),
                    help="persisted iden->freq band-plan table (loaded on start, saved when learned)")
    a=ap.parse_args()
    rate=a.rate; shift=0.30e6; cen=a.freq-shift
    usrp=uhd.usrp.MultiUSRP("type=b200")
    usrp.set_rx_antenna("RX2",0); usrp.set_rx_rate(rate,0)
    try: usrp.set_rx_freq(uhd.types.TuneRequest(cen),0)
    except AttributeError: usrp.set_rx_freq(uhd.libpyuhd.types.tune_request(cen),0)
    usrp.set_rx_gain(a.gain,0)

    def on_grant(tg, fr, src, iden, chan):
        where=("%.5f MHz"%fr) if fr else "ch %d-%d (freq pending IDEN_UP)"%(iden,chan)
        print("%s  🎙  GRANT  TG %-6d  %s%s" % (time.strftime("%H:%M:%S"), tg, where,
              ("  src %d"%src) if src else ""), flush=True)
    stream=P.P25Stream(rate, fc=a.freq, shift=shift, on_grant=on_grant, dedup_s=a.dedup)
    stream.iden.update(load_iden(a.idenfile)); _iden_n=len(stream.iden)
    if stream.iden: print("# seeded %d iden(s) from %s"%(_iden_n,a.idenfile), flush=True)

    # reader thread: drain the SDR into a drop-oldest queue (decouples recv from decode latency)
    q=queue.Queue(maxsize=80); stop=threading.Event(); ov=[0]; drop=[0]
    def reader():
        sa=uhd.usrp.StreamArgs("fc32","sc16"); sa.channels=[0]
        rx=usrp.get_rx_stream(sa); md=uhd.types.RXMetadata()
        nb=int(rate*0.05); buff=np.zeros((1,nb),dtype=np.complex64)
        cmd=uhd.types.StreamCMD(uhd.types.StreamMode.start_cont); cmd.stream_now=True
        rx.issue_stream_cmd(cmd)
        while not stop.is_set():
            n=rx.recv(buff, md, 1.0)
            if md.error_code==uhd.types.RXMetadataErrorCode.overflow: ov[0]+=1; continue
            if n==0 or md.error_code!=uhd.types.RXMetadataErrorCode.none: continue
            try: q.put_nowait(buff[0,:n].copy())
            except queue.Full:
                try: q.get_nowait(); drop[0]+=1
                except queue.Empty: pass
                try: q.put_nowait(buff[0,:n].copy())
                except queue.Full: pass
        rx.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))
    th=threading.Thread(target=reader,daemon=True); th.start()
    print("# P25 REAL-TIME receiver @ %.5f MHz  gain %g  %.2f MS/s — Ctrl-C to stop"
          % (a.freq/1e6,a.gain,rate/1e6), flush=True)

    t0=time.time(); last=t0
    try:
        while a.minutes==0 or (time.time()-t0)<a.minutes*60:
            try: chunk=q.get(timeout=0.5)
            except queue.Empty: continue
            chunks=[chunk]
            while True:
                try: chunks.append(q.get_nowait())
                except queue.Empty: break
            stream.feed(np.concatenate(chunks))
            now=time.time()
            if len(stream.iden)>_iden_n:                      # learned a new IDEN_UP -> persist it
                _iden_n=len(stream.iden); save_iden(a.idenfile, stream.iden)
                print("%s  📡 IDEN learned: %s  (saved %s)" % (time.strftime("%H:%M:%S"),
                      {i:"base %.4f MHz / %d kHz / %d-slot"%(e[0]*5/1e6,e[1]*125/1000,(e[2] if len(e)>2 else 1)) for i,e in stream.iden.items()},
                      a.idenfile), flush=True)
            if now-last>=8:
                last=now; r=stream.last_window; s=stream.stats
                lk="lock@%s"%stream.status_phase if stream.status_phase is not None else "acq"
                rt=s["windows"]*stream.adv/rate/max(now-t0,1e-9)
                print("%s  [%s acq %.2f frames %d NID✓ %d err %.1f]  grants %d  iden %d  rt %.2fx  drop %d ov %d"
                      % (time.strftime("%H:%M:%S"), lk, r.get("max_corr",0), r.get("n_frames",0),
                         r.get("n_bch_valid",0), r.get("mean_bch_err",0), s["grants"], len(stream.iden),
                         rt, drop[0], ov[0]), flush=True)
    except KeyboardInterrupt:
        print()
    stop.set(); th.join(timeout=3)
    dt=time.time()-t0; s=stream.stats
    print("# stopped: %.0fs, %d windows — %d frames, %d NID-valid, %d grants; queue-drops %d, sdr-overflows %d"
          % (dt,s["windows"],s["frames"],s["nid_valid"],s["grants"],drop[0],ov[0]))
    if stream.sysinfo:
        sy=stream.sysinfo; w=sy.get("WACN"); si=sy.get("SYSID")
        print("# system: WACN=%s SYSID=%s RFSS=%s SITE=%s" %
              (("0x%05X"%w if w is not None else "?"),("0x%03X"%si if si is not None else "?"),
               sy.get("RFSS","?"),sy.get("SITE","?")))
    if stream.iden:
        print("# iden->freq: %s" % {i:"base %.4f MHz / %d kHz / %d-slot"%(e[0]*5/1e6,e[1]*125/1000,(e[2] if len(e)>2 else 1)) for i,e in stream.iden.items()})

if __name__=="__main__": main()
