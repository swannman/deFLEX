#!/usr/bin/env python3
# P25 Phase-2 superframe tracker + protocol layer (offline). Ties together: carrier-offset demod
# (p25_p2_offline) -> CRC-validated MAC PDUs (p25p2_mac) to lock the 180-symbol superframe grid
# -> per-burst superframe position -> MAC (SACCH/FACCH), ESS encryption gate, and voice bursts at
# their tracked descramble positions. The MAC CRC-12 (1-in-4096) anchors the grid with certainty;
# the grid then assigns a position to EVERY burst including the ones too weak to self-decode.
import sys, collections, itertools, numpy as np
import p25_p2_offline as O
import p25p2_voice as V
import p25p2_mac as M

WS=O.WHICH_SLOT
DUID_KIND={3:"SACCH",9:"FACCH"}

def demod_call(y, fs=48000.0):
    foff=O.est_foff(y,fs); dphi,cc,pk,mag=O.demod(y,fs,foff)
    th=float(np.median([np.angle(cc[p]) for p in pk])) if len(pk) else 0.0
    return dphi,cc,pk,mag,th,foff

def find_mac_pdus(dphi,cc,pk,th):
    seen=set(); pdus=[]
    for p in pk:
        for k in range(-16,17):
            q=p+k*180
            if q<0 or q+180>len(dphi) or q in seen: continue
            seen.add(q); dib=O.slice_dibits(dphi[q:q+180]-th); bt=O.burst_duid(dib)
            kind=DUID_KIND.get(bt)
            if not kind: continue
            for pos in range(12):
                r=M.decode_acch(dib,pos,kind)
                if r: pdus.append((q,pos,r)); break
    return pdus

def lock_grid(pdus):
    """Return (q0,pos0,agree,total): the 180-symbol superframe grid most MAC PDUs agree on."""
    best=(0,0,0)
    for q0,pos0,_ in pdus:
        ag=sum(1 for q,pos,_ in pdus
               if ((q-q0)%180<=4 or (q-q0)%180>=176) and ((pos0+round((q-q0)/180))%12)==pos)
        if ag>best[2]: best=(q0,pos0,ag)
    return best[0],best[1],best[2],len(pdus)

def pos_at(q, q0, pos0):
    return (pos0+round((q-q0)/180))%12

def voice_groups(dphi,th,q0,pos0):
    """Group voice bursts per superframe per slot -> {(slot,sf): {'4V':[(dib,pos)],'2V':(dib,pos)}}."""
    g=collections.defaultdict(lambda:{"4V":[],"2V":None})
    nmin=-(q0//180); nmax=(len(dphi)-180-q0)//180
    for n in range(nmin,nmax+1):
        q=q0+n*180
        if q<0 or q+180>len(dphi): continue
        pos=(pos0+n)%12; slot=WS[pos]; sf=(pos0+n)//12
        dib=O.slice_dibits(dphi[q:q+180]-th); bt=O.burst_duid(dib)
        if bt==0: g[(slot,sf)]["4V"].append((dib,pos))
        elif bt==6: g[(slot,sf)]["2V"]=(dib,pos)
    return g

def ess_gate(groups):
    """Decode ESS per superframe (RS self-validates the 4V burst order) -> algid histogram."""
    alg=collections.Counter(); rows=[]
    for (slot,sf),gp in sorted(groups.items()):
        if len(gp["4V"])!=4 or gp["2V"] is None: continue
        best=None
        for perm in itertools.permutations(range(4)):
            by_id={i:gp["4V"][perm[i]] for i in range(4)}; by_id[4]=gp["2V"]
            r=M.ess_from_superframe(by_id)
            if r and (best is None or r["rs_errs"]<best["rs_errs"]): best=r
        if best: alg[best["algid"]]+=1; rows.append((slot,sf,best))
    return alg,rows

def main(path):
    y=np.fromfile(path,dtype=np.complex64); fs=48000.0
    dphi,cc,pk,mag,th,foff=demod_call(y,fs)
    pdus=find_mac_pdus(dphi,cc,pk,th)
    q0,pos0,agree,total=lock_grid(pdus)
    print("%s: foff %+d Hz, %d syncs, %d MAC PDUs (CRC-12), grid %d/%d agree @ q0=%d pos0=%d"%(
        path,foff,len(pk),total,agree,total,q0,pos0))
    opc=collections.Counter(r["op"] for _,_,r in pdus)
    print("  MAC opcodes:", dict(opc))
    for q,pos,r in pdus:
        if r["opcode"]==1:
            print("  %.2fs MAC_PTT algid=0x%02X keyid=0x%X src=%d grp=%d %s"%(
                q/fs,r["algid"],r["keyid"],r["srcaddr"],r["grpaddr"],"ENC" if r["encrypted"] else "CLEAR"))
    groups=voice_groups(dphi,th,q0,pos0)
    alg,rows=ess_gate(groups)
    if alg:
        gate="CLEAR" if set(alg)=={0x80} else ("ENCRYPTED" if 0x80 not in alg else "MIXED")
        print("  ESS encryption gate: %s  algid histogram=%s (%d superframes)"%(
            gate,{("0x%02X"%k):v for k,v in alg.most_common()},len(rows)))
    else:
        print("  ESS: no superframe fully decoded (SNR); gate defaults CLEAR (algid 0x80) until PTT/ESS")
    return dict(q0=q0,pos0=pos0,pdus=pdus,groups=groups,alg=alg)

if __name__=="__main__":
    if not hasattr(V,"SCR"): V.SCR=V.load_scramble("p25_scramble_3A5.txt")
    main(sys.argv[1] if len(sys.argv)>1 else "p25_voice_TG213_851.1875MHz.cfile")
