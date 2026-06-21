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
    """Emit the voice slot's time-ordered AMBE subframes, FILLING faded bursts with silence so the
    audio preserves the FULL transmission timeline -- a faded burst becomes silence in its own slot
    rather than a deleted gap that collapses the duration (and the temporal continuity ASR needs).
    Self-calibrates the 4V/2V superframe pattern per call from the decoded bursts; clean calls are
    byte-identical to before (no spurious fill), and only INTERNAL gaps (between the first and last
    decoded voice burst) are filled -- leading/trailing idle is trimmed."""
    from collections import Counter
    dphi,cc,pk,mag,th,foff=T.demod_call(y,fs)
    pdus=T.find_mac_pdus(dphi,cc,pk,th); q0,pos0,agree,total=T.lock_grid(pdus)
    WS=O.WHICH_SLOT; nmin=-(q0//180); nmax=(len(dphi)-180-q0)//180
    bursts=[]   # (q, pos-in-superframe, burst_type, dibits)
    for n in range(nmin,nmax+1):
        q=q0+n*180
        if q<0 or q+180>len(dphi): continue
        pos=(pos0+n)%12; dib=O.slice_dibits(dphi[q:q+180]-th)
        bursts.append((q,pos,O.burst_duid(dib),dib))
    vc={0:0,1:0}
    for q,pos,bt,dib in bursts:
        if bt in (0,6) and WS[pos] in (0,1): vc[WS[pos]]+=1
    vslot=0 if vc[0]>=vc[1] else 1
    # self-calibrate each voice-slot position's role (4V->4 / 2V->2 subframes) by majority decode
    postype={}
    for q,pos,bt,dib in bursts:
        if WS[pos]==vslot and bt in (0,6): postype.setdefault(pos,Counter())[bt]+=1
    role={pos:(4 if c.most_common(1)[0][0]==0 else 2) for pos,c in postype.items()}
    vidx=[i for i,(q,pos,bt,dib) in enumerate(bursts) if bt in (0,6) and WS[pos]==vslot]
    subs=[]; nfill=0; SIL=np.zeros(36,dtype=np.int8)
    for i in (range(vidx[0],vidx[-1]+1) if vidx else []):
        q,pos,bt,dib=bursts[i]
        if WS[pos]!=vslot or pos not in role: continue   # skip signaling (SACCH/FACCH-only) positions
        if tlo is not None and not (tlo<=q/6000.0<thi): continue
        if bt in (0,6):
            for s in V.descramble_burst(dib,V.SCR,pos)[:(4 if bt==0 else 2)]:
                subs.append(np.array(s,dtype=np.int8))
        else:
            subs+=[SIL]*role[pos]; nfill+=role[pos]   # faded voice burst -> silence, preserve timeline
    with open(out,"wb") as f:
        f.write(struct.pack("<I",len(subs)))
        for s in subs: f.write(s.tobytes())
    print("voice slot %d: %d subframes (%.1fs, %d silence-filled) -> %s"%(
        vslot,len(subs),len(subs)*0.02,nfill,out))
    return len(subs)

def emit_baseband_div(ch0, ch1, out="/tmp/p25_subframes.bin", fs=48000.0):
    """2-antenna PER-BURST diversity + silence-fill. Decodes each voice burst from BOTH antennas
    (each with its own est_foff demod) and keeps the copy with FEWER Golay errors -- recovering the
    union of what either antenna gets, which a single-whip scanner cannot. Beats whole-call MRC,
    whose low-SNR per-window co-phase mis-aligns and corrupts the good antenna. Faded bursts (neither
    antenna decodes) become silence, preserving the full timeline. Validated: weak call 14->54
    subframes, strong call unchanged."""
    from collections import Counter
    D0=T.demod_call(np.asarray(ch0),fs); D1=T.demod_call(np.asarray(ch1),fs)
    use=D0 if len(D0[2])>=len(D1[2]) else D1
    pdus=T.find_mac_pdus(use[0],use[1],use[2],use[4]); q0,pos0,agree,total=T.lock_grid(pdus)
    WS=O.WHICH_SLOT; L=min(len(D0[0]),len(D1[0])); nmin=-(q0//180); nmax=(L-180-q0)//180
    B=[]
    for n in range(nmin,nmax+1):
        q=q0+n*180
        if q<0 or q+180>L: continue
        pos=(pos0+n)%12
        d0=O.slice_dibits(D0[0][q:q+180]-D0[4]); d1=O.slice_dibits(D1[0][q:q+180]-D1[4])
        B.append((pos,O.burst_duid(d0),d0,O.burst_duid(d1),d1))
    vc={0:0,1:0}
    for pos,b0,d0,b1,d1 in B:
        if WS[pos] in (0,1) and (b0 in (0,6) or b1 in (0,6)): vc[WS[pos]]+=1
    vslot=0 if vc[0]>=vc[1] else 1
    pt={}
    for pos,b0,d0,b1,d1 in B:
        if WS[pos]==vslot:
            for b in (b0,b1):
                if b in (0,6): pt.setdefault(pos,Counter())[b]+=1
    role={p:(4 if c.most_common(1)[0][0]==0 else 2) for p,c in pt.items()}
    def burst_subs(dib,pos,bt):
        ss=V.descramble_burst(dib,V.SCR,pos)[:(4 if bt==0 else 2)]; errs=[V.process_vcw(s)[1] for s in ss]
        return [np.array(s,dtype=np.int8) for s in ss],errs
    ref0=(use is D0)   # anchor the timeline extent on the stronger antenna (avoid false-detection stretch)
    vidx=[i for i,(pos,b0,d0,b1,d1) in enumerate(B) if WS[pos]==vslot and ((b0 if ref0 else b1) in (0,6))]
    subs=[]; nfill=0; nexp=0; nreal=0; gerr=[]; SIL=np.zeros(36,dtype=np.int8)
    for i in (range(vidx[0],vidx[-1]+1) if vidx else []):
        pos,b0,d0,b1,d1=B[i]
        if WS[pos]!=vslot or pos not in role: continue
        nexp+=1; cands=[]
        if b0 in (0,6): cands.append(burst_subs(d0,pos,b0))
        if b1 in (0,6): cands.append(burst_subs(d1,pos,b1))
        if cands:
            ss,errs=min(cands,key=lambda x:sum(x[1])); nreal+=1; gerr+=errs
            ss=ss[:role[pos]]+[SIL]*(role[pos]-len(ss))   # align to timeline
            subs+=ss
        else:
            subs+=[SIL]*role[pos]; nfill+=role[pos]
    with open(out,"wb") as f:
        f.write(struct.pack("<I",len(subs)))
        for s in subs: f.write(s.tobytes())
    # objective decode quality (digital, no Whisper): burst recovery + Golay FEC error per frame
    dq={"recov":round(nreal/nexp,3) if nexp else 0.0, "gerr":round(float(np.mean(gerr)),2) if gerr else None,
        "gzero":round(float(np.mean(np.array(gerr)==0)),3) if gerr else None, "nframe":len(subs), "nfill":nfill}
    print("voice slot %d (div): %d subframes (%.1fs)  recovery %.0f%%  Golay err %s  %%bit-perfect %s"%(
        vslot,len(subs),len(subs)*0.02,100*dq["recov"],dq["gerr"],("%.0f%%"%(100*dq["gzero"])) if dq["gzero"] is not None else "-"))
    return len(subs), dq

def emit(path, out="/tmp/p25_subframes.bin", tlo=None, thi=None):
    y=np.fromfile(path,dtype=np.complex64)
    return emit_baseband(y, out, 48000.0, tlo, thi)

if __name__=="__main__":
    if not hasattr(V,"SCR"): V.SCR=V.load_scramble("p25_scramble_3A5.txt")
    a=sys.argv
    emit(a[1] if len(a)>1 else "p25_voice_TG213_851.1875MHz.cfile",
         a[2] if len(a)>2 else "/tmp/p25_subframes.bin",
         float(a[3]) if len(a)>3 else None, float(a[4]) if len(a)>4 else None)
