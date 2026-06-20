#!/usr/bin/env python3
# P25 control-channel intelligence harvester. Sustained capture of the PSERN control channel ->
# decode EVERY CRC-valid TSBK -> structured event stream + a live system activity map: which radio
# IDs are active, which talkgroups are in use (clear vs encrypted), affiliations (unit->talkgroup),
# registrations, EMERGENCY activations, SNDCP data-channel grants, and system topology (RFSS/site/
# adjacent/secondary CCs). All of this is unencrypted even when the voice is encrypted.
#   python3 p25_harvest.py <minutes>   -> /tmp/p25_events.jsonl + periodic summary
import os, sys, time, json, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.signal import firwin, upfirdn
import p25_core as P, p25_tsbk as TB
import uhd

def main():
    DUR=float(sys.argv[1]) if len(sys.argv)>1 else 30.0
    rate=1.2e6; gain=float(os.environ.get("P25_GAIN","32")); CTRL=854.28750e6; cen=CTRL-0.3e6; SECS=10.0
    usrp=uhd.usrp.MultiUSRP("type=b200"); usrp.set_rx_antenna("RX2",0)
    EV=open("/tmp/p25_events.jsonl","a",buffering=1); LOG=open("/tmp/p25_harvest.log","a",buffering=1)
    def log(s):
        line="%s %s"%(time.strftime("%H:%M:%S"),s); print(line,flush=True); LOG.write(line+"\n")
    radios=set(); tg=collections.defaultdict(lambda:{"clear":0,"enc":0,"emerg":0}); affil={}; reg=set()
    datagr=[]; emerg=[]; sysinfo={}; secondary=set(); adjacent={}; opcount=collections.Counter()
    iden={}; ntsbk=0
    end=time.time()+DUR*60; it=0
    log("HARVEST start: %.0f min on CC %.4f MHz"%(DUR,CTRL/1e6))
    while time.time()<end:
        it+=1
        try:
            x=np.asarray(usrp.recv_num_samps(int(rate*SECS),cen,rate,[0],gain)).reshape(-1).astype(np.complex64)
            n=np.arange(len(x)); dec=int(round(rate/48000.0)); taps=firwin(801,7000/(rate/2)).astype(np.float32)
            yc=upfirdn(taps,(x*np.exp(-2j*np.pi*(CTRL-cen)*n/rate)).astype(np.complex64),1,dec)
            res=P.process(yc,rate/dec,fc=CTRL)
            iden.update(res["iden"]); sysinfo.update(res.get("sysinfo",{}))
            blocks=res.get("tsbk_blocks",[]); ntsbk+=len(blocks)
            ts=time.strftime("%H:%M:%S")
            for blk in blocks:
                e=TB.parse(blk); opcount[e["opname"]]+=1; e["t"]=ts; EV.write(json.dumps(e)+"\n")
                k=e.get("kind")
                if k in ("grant","grant_upd"):
                    t=e.get("tg")
                    if t:
                        if e.get("unit"): radios.add(e["unit"])
                        d=tg[t]; d["enc" if e.get("encrypted") else "clear"]+=1
                        if e.get("emergency"): d["emerg"]+=1; emerg.append((ts,e.get("unit"),t)); log("  !! EMERGENCY unit %s TG %d"%(e.get("unit"),t))
                elif k=="affiliation":
                    if e.get("unit"): affil[e["unit"]]=e.get("group"); radios.add(e["unit"])
                elif k in ("unit_reg","loc_reg","unit_dereg"):
                    if e.get("unit"): reg.add(e["unit"]); radios.add(e["unit"])
                elif k in ("data_grant","data_ch"):
                    datagr.append((ts,e)); log("  ** SNDCP data %s ch=0x%x"%(e["opname"],e.get("ch",0)))
                elif k=="secondary_cc": secondary.add(e.get("ch"))
                elif k=="adjacent": adjacent[(e.get("rfss"),e.get("site"))]=e.get("ch")
            ce=sum(1 for d in tg.values() if d["clear"]); en=sum(1 for d in tg.values() if d["enc"] and not d["clear"])
            log("it%03d acq %.2f: %d TSBK | radios %d | TGs %d (%d clear, %d enc) | affil %d | data %d | emerg %d"%(
                it,res["max_corr"],len(blocks),len(radios),len(tg),ce,en,len(affil),len(datagr),len(emerg)))
            del x
        except Exception as ex:
            log("it%03d ERROR %s"%(it,repr(ex)[:140]))
    # final report
    clear_tgs=sorted([t for t,d in tg.items() if d["clear"]>=d["enc"]])
    enc_tgs=sorted([t for t,d in tg.items() if d["enc"]>d["clear"]])
    summary={"minutes":DUR,"tsbk_total":ntsbk,"unique_radios":len(radios),"talkgroups":len(tg),
             "clear_tgs":clear_tgs,"encrypted_tgs":enc_tgs,"affiliations":len(affil),"registrations":len(reg),
             "data_grants":len(datagr),"emergencies":emerg,"sysinfo":sysinfo,
             "secondary_cc":sorted(x for x in secondary if x),"adjacent_sites":len(adjacent),
             "opcodes":dict(opcount.most_common())}
    json.dump(summary,open("/tmp/p25_harvest_summary.json","w"),indent=1)
    log("HARVEST done: %d TSBKs, %d radios, %d TGs (%d clear / %d enc), %d affil, %d data grants, %d EMERGENCIES"%(
        ntsbk,len(radios),len(tg),len(clear_tgs),len(enc_tgs),len(affil),len(datagr),len(emerg)))
    log("  clear TGs: %s"%clear_tgs[:40])
    log("  enc TGs:   %s"%enc_tgs[:40])
    log("  opcodes:   %s"%dict(opcount.most_common(15)))

if __name__=="__main__":
    main()
