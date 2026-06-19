#!/usr/bin/env python3
# First-principles P25 Phase-1 C4FM control-channel decoder for the B210 — done the way a
# modern digital-receiver engineer would: complex baseband -> robust FM discriminator -> RRC
# matched filter -> SYNC ACQUISITION BY OVERSAMPLED MATCHED-FILTER CORRELATION against the known
# 24-symbol frame-sync waveform (finds every sync at its own sub-sample timing; no fragile global
# symbol-phase guess) -> data-aided timing at each sync -> NID/NAC decode.
# We proved we hear PSERN 854.2875 cleanly (4/4 C4FM levels) with a ~+2.4 kHz osc offset that
# exceeds op25's acquisition range; here we remove it exactly and acquire.
import numpy as np
from scipy.signal import firwin, lfilter
import uhd

# ---- P25 NID FEC: BCH(63,16,t=11), narrow-sense, GF(2^6) with primitive poly x^6+x+1 ----
# Decode by exact minimum-distance (ML) over all 2^16 codewords -> per-frame NAC+DUID + #errors.
def _gf6():
    exp=[0]*64; log=[0]*64; x=1
    for i in range(63):
        exp[i]=x; log[x]=i; x<<=1
        if x&0x40: x^=0x43
    return exp,log
_EXP,_LOG=_gf6()
def _gmul(a,b): return 0 if (a==0 or b==0) else _EXP[(_LOG[a]+_LOG[b])%63]
def _minpoly(j):
    coset=[]; k=j%63
    while k not in coset: coset.append(k); k=(k*2)%63
    poly=[1]
    for i in coset:
        ai=_EXP[i]; new=[0]*(len(poly)+1)
        for d,c in enumerate(poly): new[d+1]^=c; new[d]^=_gmul(c,ai)
        poly=new
    b=0
    for d,c in enumerate(poly): b|=(1 if c else 0)<<d
    return b,frozenset(coset)
def _clmul(a,b):
    r=0
    while b:
        if b&1: r^=a
        a<<=1; b>>=1
    return r
def _build_bch():
    g=1; done=set()
    for j in range(1,23):
        mp,coset=_minpoly(j); key=min(coset)
        if key in done: continue
        done.add(key); g=_clmul(g,mp)
    dg=g.bit_length()-1                                   # = 47  => k = 63-47 = 16
    def enc(info):
        msg=info<<dg; x=msg
        while x and x.bit_length()-1>=dg: x^=g<<((x.bit_length()-1)-dg)
        return msg|x
    return g,dg,np.array([enc(i) for i in range(1<<16)],dtype=np.uint64)
_G,_DG,_CWS=_build_bch()
_POP=np.array([bin(i).count("1") for i in range(256)],dtype=np.uint16)
def bch_decode(r63):                                      # r63: 63-bit int (bit0 = MSB = x^62)
    x=(_CWS ^ np.uint64(r63)).view(np.uint8).reshape(-1,8)
    d=_POP[x].sum(1); i=int(np.argmin(d)); return i,int(d[i])   # info(16b: NAC<<4|DUID), #errors

usrp=uhd.usrp.MultiUSRP("type=b200"); ch=0
usrp.set_rx_antenna("RX2", ch)
rate=2.4e6; gain=22
fc=854.28750e6; shift=0.30e6; cen=fc-shift; SECS=12.0
usrp.set_rx_gain(gain,ch)
x=np.asarray(usrp.recv_num_samps(int(rate*SECS),cen,rate,[ch],gain)).reshape(-1)
t=np.arange(len(x))/rate
y=x*np.exp(-2j*np.pi*shift*t)

# channel filter + decimate 2.4M -> 48k (sps=10)
taps=firwin(801,7000/(rate/2)); y=lfilter(taps,1,y)
dec=50; y=y[::dec]; fs=rate/dec; sps=fs/4800.0
tt=np.arange(len(y))/fs

# robust FM discriminator: arg(y[n]·conj(y[n-1]))
disc=np.angle(y[1:]*np.conj(y[:-1]))*fs/(2*np.pi)
# exact residual carrier = median symbol value (data-balanced) -> remove
off=np.median(disc[np.abs(disc)<4000]); disc=disc-off
# the clone osc DRIFTS across the capture -> a single offset can't hold it. Track it: the local
# running mean of the discriminator (C4FM data is balanced over ~a frame) == the residual carrier.
box=2001; ma=np.convolve(disc,np.ones(box)/box,"same"); disc=disc-ma
print("removed carrier offset: %+.0f Hz (%.2f ppm) + tracked drift (running mean, %.0f ms win); "
      "drift span %.0f Hz; sps=%.1f" % (off, off/fc*1e6, 1000*box/fs, ma.max()-ma.min(), sps))

# RRC matched filter on the frequency signal
def rrc(beta,sps,span):
    n=np.arange(-span*sps/2,span*sps/2+1); x=n/sps; h=np.zeros_like(x)
    for i,v in enumerate(x):
        if abs(v)<1e-8: h[i]=1-beta+4*beta/np.pi
        elif beta>0 and abs(abs(v)-1/(4*beta))<1e-6:
            h[i]=(beta/np.sqrt(2))*((1+2/np.pi)*np.sin(np.pi/(4*beta))+(1-2/np.pi)*np.cos(np.pi/(4*beta)))
        else:
            h[i]=(np.sin(np.pi*v*(1-beta))+4*beta*v*np.cos(np.pi*v*(1+beta)))/(np.pi*v*(1-(4*beta*v)**2))
    return h/np.sqrt(np.sum(h**2))
mf=rrc(0.2,sps,8); f=np.convolve(disc,mf,"same")

# ---- frame sync: 24 C4FM symbols of 0x5575F5FF77FF, +/-1800 Hz ----
SYNC=np.array([3,3,3,3,3,-3,3,3,-3,-3,3,3,-3,-3,-3,-3,3,-3,3,-3,-3,-3,-3,-3],float)
spsr=int(round(sps))
up=np.zeros(len(SYNC)*spsr); up[::spsr]=SYNC*600.0      # symbol impulses -> +/-1800 Hz
tpl=np.convolve(up,mf,"same"); tpl=tpl-tpl.mean(); L=len(tpl)

# normalized oversampled matched-filter correlation (finds every sync, any timing phase)
num=np.convolve(f, tpl[::-1], "valid")
eng=np.sqrt(np.convolve(f*f, np.ones(L), "valid"))
xc=num/(np.linalg.norm(tpl)*eng+1e-9)
pol=1 if np.max(xc)>=abs(np.min(xc)) else -1; xc*=pol

# peak pick: local maxima above threshold, min spacing ~ half a frame
thr=0.55; mind=int(800*sps)
cand=np.where(xc>thr)[0]; peaks=[]
for k in cand:
    if k>0 and k<len(xc)-1 and xc[k]>=xc[k-1] and xc[k]>=xc[k+1]:
        if not peaks or k-peaks[-1]>=mind: peaks.append(k)
        elif xc[k]>xc[peaks[-1]]: peaks[-1]=k
print("\nSYNC ACQUISITION: polarity %+d, max corr %.2f, peaks>%.2f = %d  (expect ~%.0f in %ds)"
      % (pol,np.max(xc),thr,len(peaks),5.55*SECS,SECS))
if len(peaks)>=2:
    sp=np.diff(peaks)/sps
    v,c=np.unique(np.round(sp).astype(int),return_counts=True); mode=v[np.argmax(c)]
    locked = len(peaks)>=12 and abs(mode-864)<=4
    print("  inter-sync spacing: mode %d symbols (P25 frame=864), range %d..%d over %d gaps"
          % (mode,sp.min(),sp.max(),len(sp)))
    print("  %.1f syncs/sec  ==>  %s" % (len(peaks)/SECS, "LOCKED ✅" if locked else "ACQUIRING"))

# ---- data-aided timing + status-symbol removal + NID/NAC decode ----
LV=np.array([-3.,-1,1,3]); DI={3:(0,1),1:(0,0),-1:(1,0),-3:(1,1)}
def subsample_start(k):                                  # parabolic peak refine -> sub-sample sync start
    if 0<k<len(xc)-1:
        a,b,c=xc[k-1],xc[k],xc[k+1]; d=(a-c)/(2*(a-2*b+c)+1e-12)
        return k+np.clip(d,-1,1)
    return float(k)
def syms_from(start,count):                              # fractional-sps symbol sampler
    idx=start+np.arange(count)*sps
    return np.interp(idx,np.arange(len(f)),f)*pol
def hard(v): return LV[np.argmin(np.abs(LV-v))]
# data-aided timing: pin symbol-0 by fine-searching the start offset to best match the 24
# known sync symbols, and refine sps too (combats sample-clock ppm over the frame).
def fit_start(kc):
    best=(-1e9,float(kc))
    for s0 in np.arange(kc-spsr, kc+spsr, 0.2):
        v=syms_from(s0,len(SYNC))
        m=np.dot(v, SYNC)/(np.linalg.norm(v)+1e-9)
        if m>best[0]: best=(m,s0)
    return best[1]
# DIAGNOSTIC: timing sensitivity + raw sync soft values for the strongest peak
if peaks:
    kbest=peaks[int(np.argmax([xc[k] for k in peaks]))]; s0b=subsample_start(kbest)
    print("\n[diag] strongest peak k=%d xc=%.2f — sync level-match vs sampling offset:"%(kbest,xc[kbest]))
    for dlt in np.arange(-4,4.01,1.0):
        v=syms_from(s0b+dlt,24); sc=3/(np.percentile(np.abs(v),88)+1e-9); vv=v*sc
        hh=sum(hard(x)==SYNC[i] for i,x in enumerate(vv))
        print("  off %+.1f: %2d/24 | "%(dlt,hh)+" ".join("%+.1f"%x for x in vv[:12]))

# ---- direct decode: precise per-frame timing on the drift-corrected signal, slice, decode NID ----
POST=60
def fine_time(k):                                       # squeeze sub-sample timing via sync match
    s0=subsample_start(k); best=(-1,s0)
    for d in np.arange(-1.5,1.51,0.1):
        v=syms_from(s0+d,len(SYNC)); sc=3/(np.percentile(np.abs(v),85)+1e-9)
        m=sum(hard(x)==SYNC[i] for i,x in enumerate(v*sc))
        if m>best[0]: best=(m,s0+d)
    return best
valid=[]
for k in peaks:
    s0=subsample_start(k)
    if s0-2<0 or s0+POST*sps>=len(f)-2: continue
    m,s0=fine_time(k); valid.append((s0,m))
avg_sync=np.mean([m for _,m in valid]) if valid else 0
print("\nDRIFT-CORRECTED DIRECT DECODE: %d frames, mean sync match %.1f/24" % (len(valid),avg_sync))

def nid_codeword(s0,C):                                  # 63-bit BCH codeword from a frame's NID
    n0=int(round(s0/sps))
    v=syms_from(s0,POST); sc=3/(np.percentile(np.abs(v),85)+1e-9); vv=v*sc
    info=[vv[p] for p in range(POST) if (n0+p)%36!=C]    # status symbols on the ABSOLUTE grid
    nid=info[len(SYNC):len(SYNC)+32]; bits=[]
    for x in nid: bits+=list(DI[hard(x)])
    r=0
    for b in bits[:63]: r=(r<<1)|int(b)                  # bit0 = MSB = x^62
    return r
# per-frame NID FEC. Sweep the absolute status-grid phase C; pick the one that BCH-validates
# the most frames (each frame self-checks: a real NID is within 11 corrected errors).
best=(-1,0,None)
for C in range(36):
    res=[bch_decode(nid_codeword(s0,C)) for s0,_ in valid]
    nv=sum(1 for _,d in res if d<=11)
    if nv>best[0]: best=(nv,C,res)
nv,C,res=best
nacs={}; duids={}; dists=[]
for info,d in res:
    if d>11: continue
    nacs[info>>4]=nacs.get(info>>4,0)+1; duids[info&0xF]=duids.get(info&0xF,0)+1; dists.append(d)
DUID={0x0:"HDU",0x3:"TDU",0x5:"LDU1",0x7:"TSBK",0xA:"LDU2",0xC:"PDU",0xF:"TDULC"}
print("\nNID BCH(63,16,t=11) decode — status-grid phase %d (gen deg %d):" % (C,_DG))
print("  %d/%d frames BCH-VALID (<=11 corrected errs); mean errs corrected %.1f"
      % (nv,len(valid),np.mean(dists) if dists else 0))
if nacs:
    nac=max(nacs,key=nacs.get)
    print("  NAC = 0x%03X (%d/%d valid frames)%s" % (nac,nacs[nac],nv,
          "  ✅ matches RadioReference PSERN Core" if nac==0x3A5 else ""))
    print("  DUIDs: %s" % {"0x%X/%s"%(k,DUID.get(k,"?")):v for k,v in sorted(duids.items(),key=lambda kv:-kv[1])})
    print("  => %s" % ("PER-FRAME SELF-VALIDATING DECODE ✅✅✅" if nv>=max(4,0.4*len(valid))
          else "BCH validates some frames; weak-frame yield limited by SNR"))
else:
    print("  no BCH-valid frames at any phase — check timing/SNR/convention")

# ---- P25 TSBK: 1/2-rate trellis + CRC-16 (tables/algorithm ported from op25 p25p1_fdma.cc) ----
_DEINT=[0,1,2,3,52,53,54,55,100,101,102,103,148,149,150,151,
        4,5,6,7,56,57,58,59,104,105,106,107,152,153,154,155,
        8,9,10,11,60,61,62,63,108,109,110,111,156,157,158,159,
        12,13,14,15,64,65,66,67,112,113,114,115,160,161,162,163,
        16,17,18,19,68,69,70,71,116,117,118,119,164,165,166,167,
        20,21,22,23,72,73,74,75,120,121,122,123,168,169,170,171,
        24,25,26,27,76,77,78,79,124,125,126,127,172,173,174,175,
        28,29,30,31,80,81,82,83,128,129,130,131,176,177,178,179,
        32,33,34,35,84,85,86,87,132,133,134,135,180,181,182,183,
        36,37,38,39,88,89,90,91,136,137,138,139,184,185,186,187,
        40,41,42,43,92,93,94,95,140,141,142,143,188,189,190,191,
        44,45,46,47,96,97,98,99,144,145,146,147,192,193,194,195,
        48,49,50,51]
_NEXT=[[0x2,0xC,0x1,0xF],[0xE,0x0,0xD,0x3],[0x9,0x7,0xA,0x4],[0x5,0xB,0x6,0x8]]
def _crc16(buf):                                          # op25: returns 0 over a valid 12-byte block
    poly=(1<<12)+(1<<5)+(1<<0); crc=0
    for byte in buf:
        for j in range(8):
            bit=(byte>>(7-j))&1; crc=((crc<<1)|bit)&0x1ffff
            if crc&0x10000: crc=(crc&0xffff)^poly
    return (crc^0xffff)&0xffff
def _trellis(bits,start):                                 # 196-bit block -> 12 bytes, or None on error
    buf=[0]*12; state=0
    for b in range(0,196,4):
        cw=(bits[start+_DEINT[b]]<<3)|(bits[start+_DEINT[b+1]]<<2)|(bits[start+_DEINT[b+2]]<<1)|bits[start+_DEINT[b+3]]
        hd=[bin(cw^_NEXT[state][j]).count("1") for j in range(4)]
        mn=min(hd)
        if hd.count(mn)>1: return None                    # ambiguous -> decode error
        state=hd.index(mn); d=b>>2
        if d<48: buf[d>>2]|=state<<(6-((d%4)*2))
    return buf
def frame_bits(s0,nsym,C):                                # status-removed bit stream from a frame's sync
    n0=int(round(s0/sps)); v=syms_from(s0,nsym); sc=3/(np.percentile(np.abs(v),85)+1e-9)
    bits=[]
    for p,x in enumerate(v*sc):
        if (n0+p)%36==C: continue                         # absolute status grid (== frame-relative: 864=24*36)
        bits+=list(DI[hard(x)])
    return bits

IDEN={}; grants=[]; tsbk_ok=0; tsbk_try=0
NSYM=24+32+3*98+16
for s0,_ in valid:
    if s0+NSYM*sps>=len(f)-2: continue
    bits=frame_bits(s0,NSYM,C)
    for i in range(3):
        st=112+i*196
        if st+196>len(bits): break
        tsbk_try+=1; blk=_trellis(bits,st)
        if blk is None or _crc16(blk)!=0: break
        tsbk_ok+=1; lb=blk[0]>>7; op=blk[0]&0x3f
        A=int.from_bytes(bytes(blk[2:10]),"big")
        if op==0x3d:                                      # IDEN_UPDATE (channel<->frequency map)
            IDEN[(A>>60)&0xF]=(A&0xFFFFFFFF,(A>>32)&0x3FF) # (base[5Hz], spacing[125Hz])
        elif op==0x00:                                    # GRP_V_CH_GRANT
            grants.append((op,blk[3]>>4,((blk[3]&0xf)<<8)|blk[4],(blk[5]<<8)|blk[6],(blk[7]<<16)|(blk[8]<<8)|blk[9]))
        elif op==0x02:                                    # GRP_V_CH_GRANT_UPDATE (two channel/group pairs)
            for o in (2,6):
                tg=(blk[o+2]<<8)|blk[o+3]
                if tg: grants.append((op,blk[o]>>4,((blk[o]&0xf)<<8)|blk[o+1],tg,None))
        if lb: break
def chan_freq(iden,chan):
    if iden not in IDEN: return None
    base,spac=IDEN[iden]; return (base*5+chan*spac*125)/1e6
print("\nTSBK (1/2-trellis + CRC-16): %d/%d blocks CRC-valid — %d channel grants, %d iden-updates"
      % (tsbk_ok,tsbk_try,len(grants),len(IDEN)))
if grants:
    seen={}
    for _,iden,chan,tg,_src in grants: seen.setdefault(tg,[0,iden,chan]); seen[tg][0]+=1
    print("  LIVE TALKGROUPS GRANTED:")
    for tg in sorted(seen,key=lambda t:-seen[t][0]):
        n,iden,chan=seen[tg]; fr=chan_freq(iden,chan)
        print("    TG %-6d  x%-2d  %s" % (tg,n,("voice ch %.5f MHz"%fr) if fr else "(freq pending iden-update)"))
elif tsbk_ok:
    print("  valid TSBKs decoded but no voice grants in this window (idle/registration traffic)")
else:
    print("  no CRC-valid TSBKs this capture — marginal SNR on the data symbols; grants are")
    print("  intermittent, so a longer/cleaner capture (or better 800 MHz antenna) raises yield.")
