#!/usr/bin/env python3
# Sustained data-PDU harvest: loop wideband captures, resolve the (dynamic) SNDCP data channel,
# MRC the two antennas, run decode_pdus, and on ANY header-CRC-valid PDU (a GENUINE one -- the
# decoder is validated against 481 control TSBK blocks, so the CRC gate rejects BCH-misdecode fakes)
# parse it up the SNDCP/IP/LRRP stack and save its baseband. Real PSERN data PDUs are sparse, so
# this runs for several minutes to catch one.
import os, sys, time, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.signal import firwin, upfirdn
import p25_core as P, p25_tsbk as TB, p25_data as D, p25_pdu as PDU
import uhd

def main():
    DUR=float(sys.argv[1]) if len(sys.argv)>1 else 6.0
    rate=4.8e6; gain=float(os.environ.get("P25_GAIN","32")); cen=852.7e6; CTRL=854.28750e6; SECS=22.0
    u=uhd.usrp.MultiUSRP("type=b200")
    for c in (0,1): u.set_rx_antenna("RX2",c)
    LOG=open("/tmp/p25_data_harvest.log","a",buffering=1)
    def log(s): line="%s %s"%(time.strftime("%H:%M:%S"),s); print(line,flush=True); LOG.write(line+"\n")
    end=time.time()+DUR*60; it=0; npdu=0; ndg=0
    log("DATA-PDU harvest start: %.0f min"%DUR)
    while time.time()<end:
        it+=1
        try:
            raw=np.asarray(u.recv_num_samps(int(rate*SECS),cen,rate,[0,1],gain)).astype(np.complex64)
            n=np.arange(raw.shape[1])
            def ddc(x,f,bw):
                taps=firwin(1201,bw/(rate/2)).astype(np.float32)
                return upfirdn(taps,(x*np.exp(-2j*np.pi*(f-cen)*n/rate)).astype(np.complex64),1,25)
            yc=ddc(raw[0],CTRL,12000.0); iden={}; dgr=set(); ch=int(2*48000)
            for i in range(len(yc)//ch):
                r=P.process(yc[i*ch:(i+1)*ch],48000.0,fc=CTRL); iden.update(r["iden"])
                for blk in r.get("tsbk_blocks",[]):
                    e=TB.parse(blk)
                    if e.get("kind") in ("data_ch","data_grant") and e.get("ch"): dgr.add(e["ch"])
            freqs=sorted({round(P.chan_freq(iden,(c>>12)&0xF,c&0xFFF),5) for c in dgr if P.chan_freq(iden,(c>>12)&0xF,c&0xFFF)})
            ndg+=len(freqs); got=0
            for fr in freqs:
                ys=[ddc(raw[c],fr*1e6,12000.0) for c in range(raw.shape[0])]
                N=min(len(y) for y in ys); ys=[y[:N] for y in ys]
                # simple Phase-1 MRC: co-phase ant1->ant0, sum
                a,b=ys[0],ys[1]; w=4800; comb=np.empty_like(a)
                for i in range(0,len(a),w):
                    aa=a[i:i+w]; bb=b[i:i+w]; h=np.vdot(aa[:len(bb)],bb)/(np.vdot(aa[:len(bb)],aa[:len(bb)])+1e-12)
                    comb[i:i+len(bb)]=aa+(np.conj(h)/(abs(h)+1e-12))*bb
                for lbl,y in (("MRC",comb),("a1",ys[1])):
                    res=D.decode_pdus(y,48000.0)
                    real=[p for p in res["pdus"]]   # header CRC already gated inside decode_pdus
                    if real:
                        got+=len(real)
                        for p in real:
                            info=PDU.parse_pdu(p["header"],p.get("payload"))
                            log("  ** GENUINE PDU @%.4f (%s): %s"%(fr,lbl,json.dumps(info)))
                        y.astype(np.complex64).tofile("/tmp/p25_realpdu_%.4f.cfile"%fr); npdu+=len(real)
                        break
            log("it%03d: data freqs %s, genuine PDUs this round %d (total %d)"%(it,freqs,got,npdu))
        except Exception as ex:
            log("it%03d ERROR %s"%(it,repr(ex)[:120]))
    log("DATA-PDU harvest done: %d iters, %d data-grant freqs seen, %d GENUINE PDUs decoded"%(it,ndg,npdu))

if __name__=="__main__":
    main()
