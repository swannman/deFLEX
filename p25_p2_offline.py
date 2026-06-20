#!/usr/bin/env python3
# Offline P25 Phase-2 voice decoder harness — iterate the ISCH/voice/AMBE chain against a saved
# .cfile (from p25_capture_voice.py) at full speed, no SDR. Currently: demod -> frame-sync ->
# ISCH decode -> TDMA superframe tracking. Next: voice-burst (4V/2V) extraction -> AMBE -> Whisper.
#   python3 p25_p2_offline.py p25_voice_TG213_851.1875MHz.cfile
import sys, re, numpy as np
from scipy.signal import firwin

# --- P25 Phase-2 constants ---
SYNC_MAGIC=0x575D57F7FF
DPHI=np.array([np.pi/4,3*np.pi/4,-np.pi/4,-3*np.pi/4])    # dibit value -> pi/4-DQPSK phase change
_SY=[(SYNC_MAGIC>>(2*(19-i)))&3 for i in range(20)]; _E=np.exp(1j*DPHI[_SY])
# 128-entry ISCH (40,9,16) codeword map, loaded from p25_diag_phase2.py to avoid duplication
import os; _here=os.path.dirname(os.path.abspath(__file__))
ISCH_MAP=eval(re.search(r"ISCH_MAP=(\{.*?\})\n",open(os.path.join(_here,"p25_diag_phase2.py")).read()).group(1))
_IK=np.array(list(ISCH_MAP),dtype=np.uint64); _IV=np.array(list(ISCH_MAP.values()))
EXPECTED_SYNC=[0,1,-2,-2,4,5,-2,-2,8,9,-2,-2]            # superframe pos -> I-ISCH checkval (-2 = S-ISCH/sync)
WHICH_SLOT=[0,1,0,1,0,1,0,1,0,1,1,0]                     # superframe pos -> physical slot
# DUID: 8-bit codeword from burst dibits[20,57,142,179] -> burst type (op25 p25p2_duid)
DUID_LOOKUP=[0,0,0,-1,0,-1,-1,1,0,-1,-1,4,-1,8,2,-1,0,-1,-1,1,-1,1,1,1,-1,3,9,-1,5,-1,-1,1,
 0,-1,-1,10,-1,6,2,-1,-1,3,2,-1,2,-1,2,2,-1,3,7,-1,11,-1,-1,1,3,3,-1,3,-1,3,2,-1,
 0,-1,-1,4,-1,6,12,-1,-1,4,4,4,5,-1,-1,4,-1,13,7,-1,5,-1,-1,1,5,-1,-1,4,5,5,5,-1,
 -1,6,7,-1,6,6,-1,6,14,-1,-1,4,-1,6,2,-1,7,-1,7,7,-1,6,7,-1,-1,3,7,-1,5,-1,-1,15,
 0,-1,-1,10,-1,8,12,-1,-1,8,9,-1,8,8,-1,8,-1,13,9,-1,11,-1,-1,1,9,-1,9,9,-1,8,9,-1,
 -1,10,10,10,11,-1,-1,10,14,-1,-1,10,-1,8,2,-1,11,-1,-1,10,11,11,11,-1,-1,3,9,-1,11,-1,-1,15,
 -1,13,12,-1,12,-1,12,12,14,-1,-1,4,-1,8,12,-1,13,13,-1,13,-1,13,12,-1,-1,13,9,-1,5,-1,-1,15,
 14,-1,-1,10,-1,6,12,-1,14,14,14,-1,14,-1,-1,15,-1,13,7,-1,11,-1,-1,15,14,-1,-1,15,-1,15,15,15]
DUID_NAME={0:"4V",6:"2V",3:"SACCH",9:"FACCH",12:"uSACCH",13:"uLCCH",15:"uFACCH"}
def burst_duid(dib180):                                  # dib180: 180 sliced dibits of a burst -> type or -1
    cw=(int(dib180[20])<<6)+(int(dib180[57])<<4)+(int(dib180[142])<<2)+int(dib180[179])
    return DUID_LOOKUP[cw]

def isch_lookup(cw):
    if cw in ISCH_MAP: return ISCH_MAP[cw]
    hd=np.array([bin(int(cw^k)).count("1") for k in _IK]); j=int(np.argmin(hd))
    return int(_IV[j]) if hd[j]<=7 else -1
def _rrc(b,sps,sp):
    nn=np.arange(-sp*sps/2,sp*sps/2+1); x=nn/sps
    h=(np.sin(np.pi*x*(1-b))+4*b*x*np.cos(np.pi*x*(1+b)))/(np.pi*x*(1-(4*b*x)**2)+1e-12)
    h[np.abs(x)<1e-8]=1-b+4*b/np.pi; return h/np.sqrt(np.sum(h**2))
def slice_dibits(dphi): return np.argmin(np.abs(((dphi[:,None]-DPHI[None,:]+np.pi)%(2*np.pi))-np.pi),axis=1)

def est_foff(y, fs=48000.0, lo=-4000, hi=4000, step=100):
    """Carrier offset (Hz) that best CENTRES the signal in the RRC matched filter. The B210 clone
    leaves a ~3 kHz residual on the voice baseband; differential demod hides it but an off-centre
    signal sits half outside the matched filter -> ISI/SNR loss. Pick the offset maximising sync
    count (tripling vs uncorrected). Removing this BEFORE the RRC is the key voice-decode fix."""
    sps=fs/6000.0; rrc=_rrc(0.2,sps,8); n=np.arange(len(y)); best=(-1.0,0)
    for foff in range(lo,hi,step):
        yf=np.convolve(y*np.exp(-2j*np.pi*foff*n/fs),rrc,"same"); c=0
        for ph in range(int(round(sps))):
            sym=yf[ph::int(round(sps))]; d=sym[1:]*np.conj(sym[:-1]); u=d/(np.abs(d)+1e-12)
            cc=np.abs(np.convolve(u,np.conj(_E[::-1]),"valid"))/len(_E); c=max(c,int((cc>0.85).sum()))
        if c>best[0]: best=(c,foff)
    return best[1]

def demod_full(y, fs=48000.0, foff=None):
    """H-DQPSK demod core. Returns dict with: dphi (differential phase), d (complex differential
    sym[n]*conj(sym[n-1]) -- the SOFT metric source), sym (complex symbols), cc (sync correlation),
    mag, pk (sync peaks), foff, ph (best integer timing phase). foff removed BEFORE the RRC."""
    sps=fs/6000.0; spsr=int(round(sps))
    if foff is None: foff=est_foff(y,fs)
    if foff: y=y*np.exp(-2j*np.pi*foff*np.arange(len(y))/fs)
    yf=np.convolve(y,_rrc(0.2,sps,8),"same")
    best=None
    for ph in range(spsr):
        sym=yf[ph::spsr]; d=sym[1:]*np.conj(sym[:-1]); u=d/(np.abs(d)+1e-12)
        cc=np.convolve(u,np.conj(_E[::-1]),"valid")/len(_E); mag=np.abs(cc)
        if best is None or np.max(mag)>best[0]: best=(float(np.max(mag)),np.angle(d),cc,mag,d,sym,ph)
    _,dphi,cc,mag,d,sym,ph=best
    return dict(dphi=dphi,d=d,sym=sym,cc=cc,mag=mag,pk=np.where(mag>0.85)[0],foff=foff,ph=ph)

def demod(y, fs=48000.0, foff=None):
    """H-DQPSK demod -> (dphi, complex sync-correlation, sync peaks, mag). foff removed pre-RRC."""
    r=demod_full(y,fs,foff)
    return r["dphi"],r["cc"],r["pk"],r["mag"]

def codeword20(dphi, cc, pos):
    """Derotate by the local carrier offset and hard-decode the 20-dibit ISCH/sync field at pos."""
    th=np.angle(cc[min(pos,len(cc)-1)])
    d=slice_dibits(dphi[pos:pos+20]-th); cw=0
    for v in d: cw=(cw<<2)|int(v)
    return cw

def main(path):
    y=np.fromfile(path, dtype=np.complex64); fs=48000.0
    dphi,cc,pk,mag=demod(y,fs)
    print("%s: %.1f s, sync corr peak %.2f, %d S-ISCH syncs"%(path,len(y)/fs,mag.max(),len(pk)))
    # decode ISCH at every 180-dibit burst boundary; the fixed-sync bursts are S-ISCH, the rest I-ISCH
    pos_seen=set(); bursts=[]
    for p in pk:
        for k in range(-6,7):
            pos=p+k*180
            if 0<=pos<=len(dphi)-20 and pos not in pos_seen:
                pos_seen.add(pos); bursts.append(pos)
    bursts.sort()
    sframe=[]
    for pos in bursts:
        cw=codeword20(dphi,cc,pos)
        if (cw ^ SYNC_MAGIC).bit_count()<=3: sframe.append((pos,-2,"S-ISCH"))   # the sync
        else:
            rc=isch_lookup(np.uint64(cw))
            if rc>=0:
                cv=((rc>>3)&3)*4+((rc>>5)&3)
                if cv<=11: sframe.append((pos,cv,"slot%d"%WHICH_SLOT[cv]))
    cvs=[c for _,c,_ in sframe if c>=0]
    import collections
    print("decoded bursts: %d (%d S-ISCH sync, %d I-ISCH)"%(len(sframe),sum(1 for _,c,_ in sframe if c==-2),len(cvs)))
    print("  superframe positions seen:", dict(sorted(collections.Counter(cvs).items())))
    print("  (expected I-ISCH positions: 0,1,4,5,8,9) =>", "✅ superframe framing valid"
          if cvs and set(cvs)<=set(EXPECTED_SYNC) else "check")
    # DUID burst-type classification over all 180-dibit burst boundaries -> locate 4V/2V voice
    seen=set(); types=collections.Counter()
    for p in pk:
        for k in range(-8,9):
            q=p+k*180
            if q in seen or q<0 or q+180>len(dphi): continue
            seen.add(q); th=np.angle(cc[min(q,len(cc)-1)])
            bt=burst_duid(slice_dibits(dphi[q:q+180]-th))
            if bt>=0: types[bt]+=1
    voice=types[0]+types[6]
    print("  burst types (DUID): %s"%{DUID_NAME.get(k,"t%d"%k):v for k,v in types.most_common()})
    print("  => %d voice bursts (4V/2V) located %s"%(voice,"✅ VOICE BURSTS LOCATED" if voice>=3 else ""))
    return sframe

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else "p25_voice_TG213_851.1875MHz.cfile")
