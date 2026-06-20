#!/usr/bin/env python3
# P25 Phase-2 voice decoder (offline, from-scratch) -- the full chain validated end to end:
#   block carrier-offset correction (pre-RRC) -> H-DQPSK demod -> S-ISCH sync + I-ISCH superframe
#   tracking -> per-burst descramble at the TRACKED superframe position -> voice Golay(24/23) FEC
#   -> AMBE+2 codewords u[4]. Reports Golay error rate on properly-tracked 4V/2V bursts (no
#   min-over-positions cheat). Next stop: AMBE+2 vocoder -> PCM -> Whisper.
import sys, numpy as np
import p25_p2_offline as O
import p25p2_voice as V

RRC=O._rrc(0.2,8.0,8)
def block_foff(seg, fs=48000.0, lo=2600, hi=4200, step=50):
    n=np.arange(len(seg)); best=(-1,0)
    for foff in range(lo,hi,step):
        yf=np.convolve(seg*np.exp(-2j*np.pi*foff*n/fs),RRC,'same'); c=0
        for ph in range(8):
            sym=yf[ph::8]; d=sym[1:]*np.conj(sym[:-1]); u=d/(np.abs(d)+1e-12)
            cc=np.abs(np.convolve(u,np.conj(O._E[::-1]),'valid'))/len(O._E); c=max(c,int((cc>0.85).sum()))
        if c>best[0]: best=(c,foff)
    return best[1]

def isch_pos(dphi, th, q):                      # absolute superframe position from I-ISCH, else None
    cw=0
    for v in O.slice_dibits(dphi[q:q+20]-th): cw=(cw<<2)|int(v)
    if (cw^O.SYNC_MAGIC).bit_count()<=3: return "S"      # S-ISCH (sync) burst
    rc=O.isch_lookup(np.uint64(cw))
    if rc<0: return None
    cv=((rc>>3)&3)*4+((rc>>5)&3)
    return cv if cv<=11 else None

def decode_block(seg, fs=48000.0):
    foff=block_foff(seg,fs); n=np.arange(len(seg))
    dphi,cc,pk,mag=O.demod(seg*np.exp(-2j*np.pi*foff*n/fs),fs)
    if len(pk)<3: return foff,0,0,0,[]
    th=float(np.median([np.angle(cc[p]) for p in pk]))
    # burst grid: all 180-spaced positions anchored on syncs
    grid=set()
    for p in pk:
        for k in range(-12,13):
            q=p+k*180
            if 0<=q<=len(dphi)-180: grid.add(q)
    grid=sorted(grid)
    # anchor absolute superframe position from any I-ISCH decode, propagate by +/-1 per 180
    anchor=None
    for q in grid:
        cv=isch_pos(dphi,th,q)
        if isinstance(cv,int): anchor=(q,cv); break
    if anchor is None: return foff,len(pk),len(grid),0,[]
    q0,cv0=anchor
    results=[]
    for q in grid:
        dib=O.slice_dibits(dphi[q:q+180]-th)
        bt=O.burst_duid(dib)
        if bt in (0,6):                          # 4V or 2V voice burst
            # self-anchor: prefer this burst's own I-ISCH position; else propagate from anchor
            cv=isch_pos(dphi,th,q)
            pos=cv if isinstance(cv,int) else (cv0+(q-q0)//180)%12
            nsf=4 if bt==0 else 2
            subs=V.descramble_burst(dib,V.SCR,pos)[:nsf]
            errs=[V.process_vcw(s)[1] for s in subs]
            results.append((q,pos,bt,errs))
    return foff,len(pk),len(grid),len(results),results

def main(path):
    y=np.fromfile(path,dtype=np.complex64); fs=48000.0
    BLK=int(4.5*fs); HOP=int(4.0*fs); allres=[]; totsync=0
    print("%s (%.1fs)"%(path,len(y)/fs))
    for a in range(0,len(y)-BLK,HOP):
        foff,nsync,ng,nv,res=decode_block(y[a:a+BLK],fs)
        if nsync>=3:
            totsync+=nsync
            ve=[e for _,_,_,errs in res for e in errs]
            clean=sum(1 for e in ve if e<=2)
            print("  %5.1fs foff%+5d  syncs%3d  voice-subframes%4d  clean(<=2 errs)%4d  meanGolay %.2f"%(
                a/fs,foff,nsync,len(ve),clean,np.mean(ve) if ve else 0))
            allres+=ve
    allres=np.array(allres)
    if len(allres):
        print("TOTAL voice subframes (tracked superframe pos): %d"%len(allres))
        print("  Golay errs/subframe:  ==0:%d  <=1:%d  <=2:%d  >3:%d"%(
            (allres==0).sum(),(allres<=1).sum(),(allres<=2).sum(),(allres>3).sum()))
        print("  clean codeword rate (<=2 of 2 Golay decodes): %.1f%%   mean %.2f"%(100*(allres<=2).mean(),allres.mean()))

if __name__=="__main__":
    if not hasattr(V,"SCR"): V.SCR=V.load_scramble("p25_scramble_3A5.txt")
    main(sys.argv[1] if len(sys.argv)>1 else "p25_voice_TG213_851.1875MHz.cfile")
