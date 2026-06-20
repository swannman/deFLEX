#!/usr/bin/env python3
# Emit decoded P25-P2 voice as a time-ordered stream of 36-dibit AMBE subframes for the op25/mbelib
# vocoder (the patent-encumbered AMBE+2 synthesis is the one reuse point). We do the hard part --
# demod the B210 clone, track the superframe, descramble each voice subframe at its tracked
# position -- which op25 cannot (it can't even acquire the clone's offset). The C harness
# p25p2_vocode.cc then runs op25's process_vcw + mbe synthesis + ER-gate/frame-repeat -> PCM.
import sys, struct, numpy as np
import p25_p2_offline as O
import p25p2_voice as V
import p25p2_track as T

def emit_baseband(y, out="/tmp/p25_subframes.bin", fs=48000.0, tlo=None, thi=None):
    """Emit the voice slot's time-ordered 36-dibit AMBE subframes from a baseband array."""
    dphi,cc,pk,mag,th,foff=T.demod_call(y,fs)
    pdus=T.find_mac_pdus(dphi,cc,pk,th); q0,pos0,agree,total=T.lock_grid(pdus)
    # which slot carries voice? the slot with the most 4V/2V bursts
    WS=O.WHICH_SLOT; nmin=-(q0//180); nmax=(len(dphi)-180-q0)//180
    vc={0:0,1:0}
    for n in range(nmin,nmax+1):
        q=q0+n*180
        if q<0 or q+180>len(dphi): continue
        if O.burst_duid(O.slice_dibits(dphi[q:q+180]-th)) in (0,6): vc[WS[(pos0+n)%12]]+=1
    vslot=0 if vc[0]>=vc[1] else 1
    subs=[]
    for n in range(nmin,nmax+1):
        q=q0+n*180; t=q/6000.0   # dphi is at the 6000 sym/s symbol rate, not fs
        if q<0 or q+180>len(dphi): continue
        if tlo is not None and not (tlo<=t<thi): continue
        pos=(pos0+n)%12
        if WS[pos]!=vslot: continue
        dib=O.slice_dibits(dphi[q:q+180]-th); bt=O.burst_duid(dib)
        if bt not in (0,6): continue
        nsf=4 if bt==0 else 2
        for s in V.descramble_burst(dib,V.SCR,pos)[:nsf]:
            subs.append(np.array(s,dtype=np.int8))
    with open(out,"wb") as f:
        f.write(struct.pack("<I",len(subs)))
        for s in subs: f.write(s.tobytes())
    print("voice slot %d (%d/%d voice bursts); emitted %d AMBE subframes (%.1fs audio) -> %s"%(
        vslot,vc[vslot],sum(vc.values()),len(subs),len(subs)*0.02,out))
    return len(subs)

def emit(path, out="/tmp/p25_subframes.bin", tlo=None, thi=None):
    y=np.fromfile(path,dtype=np.complex64)
    return emit_baseband(y, out, 48000.0, tlo, thi)

if __name__=="__main__":
    if not hasattr(V,"SCR"): V.SCR=V.load_scramble("p25_scramble_3A5.txt")
    a=sys.argv
    emit(a[1] if len(a)>1 else "p25_voice_TG213_851.1875MHz.cfile",
         a[2] if len(a)>2 else "/tmp/p25_subframes.bin",
         float(a[3]) if len(a)>3 else None, float(a[4]) if len(a)>4 else None)
