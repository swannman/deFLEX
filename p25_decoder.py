#!/usr/bin/env python3
# First-principles P25 Phase-1 C4FM control-channel decoder for the B210 — done the way a
# modern digital-receiver engineer would: complex baseband -> robust FM discriminator -> RRC
# matched filter -> SYNC ACQUISITION BY OVERSAMPLED MATCHED-FILTER CORRELATION against the known
# 24-symbol frame-sync waveform (finds every sync at its own sub-sample timing; no fragile global
# symbol-phase guess) -> data-aided timing at each sync -> NID/NAC decode.
# We proved we hear PSERN 854.2875 cleanly (4/4 C4FM levels) with a ~+2.4 kHz osc offset that
# exceeds op25's acquisition range; here we remove it exactly and acquire.
import os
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

rate=2.4e6; gain=float(os.environ.get("P25_GAIN","22"))
fc=854.28750e6; shift=0.30e6; cen=fc-shift; SECS=float(os.environ.get("P25_SECS","12"))
DIV=os.environ.get("P25_DIVERSITY","0")=="1"; ANT2=os.environ.get("P25_ANT2","RX2")
usrp=uhd.usrp.MultiUSRP("type=b200")
chans=[0,1] if DIV else [0]
usrp.set_rx_antenna("RX2",0); usrp.set_rx_gain(gain,0)
if DIV: usrp.set_rx_antenna(ANT2,1); usrp.set_rx_gain(gain,1)   # 2nd antenna on side B
data=np.asarray(usrp.recv_num_samps(int(rate*SECS),cen,rate,chans,gain))
if data.ndim==1: data=data[None,:]
t=np.arange(data.shape[1])/rate; dr=np.exp(-2j*np.pi*shift*t)
if DIV:
    # spatial maximal-ratio combining. Weight each antenna by its ESTIMATED SNR (not power: a
    # loud-but-noisy antenna must be down-weighted), co-phase per window, then combine. Graceful:
    # reduces to the better channel when one antenna is bad; fills fades when both are good.
    from scipy.signal import welch as _welch
    y0=data[0]*dr; y1=data[1]*dr
    def _snr(yy):
        ff,P=_welch(yy,fs=rate,nperseg=8192,return_onesided=False); ff=np.fft.fftshift(ff); P=np.fft.fftshift(P)
        return float(P[np.abs(ff)<6.25e3].mean()/(np.median(P[(np.abs(ff)>50e3)&(np.abs(ff)<250e3)])+1e-30))
    w0=_snr(y0); w1=_snr(y1)
    if w1>w0: y0,y1,w0,w1=y1,y0,w1,w0                       # co-phase off the better-SNR channel
    win=4800; y=np.empty_like(y0)
    for i in range(0,len(y0),win):
        a=y0[i:i+win]; b=y1[i:i+win]; h=np.vdot(a,b)/(np.vdot(a,a)+1e-12)  # h1/h0 (phase+amp)
        ph=np.conj(h)/(abs(h)+1e-12)                                       # co-phase ch1 -> ch0
        y[i:i+win]=w0*a+w1*ph*b                                            # SNR-weighted combine
    print("DIVERSITY (2-ch SNR-weighted MRC): ch0 SNR=%.1f dB, ch1 SNR=%.1f dB (weights %.2f/%.2f)" %
          (10*np.log10(w0),10*np.log10(w1),w0/(w0+w1),w1/(w0+w1)))
else:
    y=data[0]*dr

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
_NEG=-1e9
def trellis_soft(soft,start):                             # SOFT-decision Viterbi -> 12 bytes
    pm=[0.0,_NEG,_NEG,_NEG]; tb=[[0]*4 for _ in range(49)] # encoder starts in state 0
    for s in range(49):
        d0=start+_DEINT[4*s]; d1=start+_DEINT[4*s+1]; d2=start+_DEINT[4*s+2]; d3=start+_DEINT[4*s+3]
        npm=[_NEG]*4
        for st in range(4):
            if pm[st]<=_NEG/2: continue
            for j in range(4):
                cw=_NEXT[st][j]
                br=(soft[d0]*(1-2*((cw>>3)&1))+soft[d1]*(1-2*((cw>>2)&1))
                   +soft[d2]*(1-2*((cw>>1)&1))+soft[d3]*(1-2*(cw&1)))  # correlate soft bits w/ branch
                v=pm[st]+br
                if v>npm[j]: npm[j]=v; tb[s][j]=st
        pm=npm
    seq=[0]*49; seq[48]=max(range(4),key=lambda q:pm[q])
    for s in range(48,0,-1): seq[s-1]=tb[s][seq[s]]
    buf=[0]*12
    for d in range(48): buf[d>>2]|=seq[d]<<(6-((d%4)*2))
    return buf
# ---- KNOWN PLAINTEXT: the NID is identical in every control frame (NAC 0x3A5 + DUID TSBK) ----
# Re-encode it -> the exact transmitted NID symbols -> a 55-symbol known pilot (sync + NID) used
# for a per-frame PILOT-AIDED EQUALIZER and a known-answer quality gate (decision-aided demod).
def _enc(info):
    msg=info<<_DG; x=msg
    while x and x.bit_length()-1>=_DG: x^=_G<<((x.bit_length()-1)-_DG)
    return msg|x
_KNOWN=_enc((0x3A5<<4)|0x7)                               # 63-bit BCH codeword
_DIINV={(0,1):3.0,(0,0):1.0,(1,0):-1.0,(1,1):-3.0}
NID_SYMS=[_DIINV[((_KNOWN>>(62-2*k))&1,(_KNOWN>>(61-2*k))&1)] for k in range(31)]  # first 31 NID symbols
PILOT=list(SYNC.astype(float))+NID_SYMS                  # 55 known info symbols (sync + NID)
EQT=7; EQC=3
def frame_eq_soft(s0,C):                                  # pilot-aided equalize -> (soft bits, NID symbol-err)
    n0=int(round(s0/sps)); vv=syms_from(s0,NSYM)
    sc=3/(np.percentile(np.abs(vv[:140]),85)+1e-9); vv=vv*sc
    exp={}; ii=0                                          # transmitted pos -> (expected sym, info idx)
    for t in range(NSYM):
        if (n0+t)%36==C: continue
        if ii<len(PILOT): exp[t]=(PILOT[ii],ii)
        ii+=1
    rows=[]; tg=[]
    for t,(e,_ii) in exp.items():
        if EQC<=t<len(vv)-EQC: rows.append(list(vv[t-EQC:t+EQC+1])+[1.0]); tg.append(e)
    if len(rows)<12: return None,1.0
    A=np.array(rows); w,*_=np.linalg.lstsq(A.T@A+1e-2*np.eye(EQT+1),A.T@np.array(tg),rcond=None)
    eq=vv.copy()
    for t in range(EQC,len(vv)-EQC): eq[t]=np.dot(list(vv[t-EQC:t+EQC+1])+[1.0],w)
    nerr=sum(1 for t,(e,ii) in exp.items() if ii>=24 and hard(eq[t])!=e)
    ntot=sum(1 for _,(e,ii) in exp.items() if ii>=24)
    soft=[]
    for t in range(NSYM):
        if (n0+t)%36==C: continue
        x=eq[t]; soft.append(float(x)); soft.append(float(2.0-abs(x)))
    return soft, nerr/max(ntot,1)

OPN={0x00:"GRP_V_GRANT",0x02:"GRP_V_GRANT_UPD",0x03:"GRP_V_GRANT_UPD_EXP",0x04:"UU_V_GRANT",
     0x06:"UU_V_GRANT_UPD",0x16:"SNDCP_GRANT",0x27:"DENY_RSP",0x28:"GRP_AFF_RSP",0x29:"SCCB_EXP",
     0x2C:"U_REG_RSP",0x2F:"U_DEREG_ACK",0x34:"IDEN_UP_VU",0x39:"SCCB",0x3A:"RFSS_STS",
     0x3B:"NET_STS",0x3C:"ADJ_STS",0x3D:"IDEN_UP"}
import itertools
IDEN={}; grants=[]; opcount={}; sysinfo={}
NSYM=24+32+3*98+16
fsoft=[]                                                  # equalized soft bits per gated frame
for s0,_ in valid:
    if s0+NSYM*sps>=len(f)-2: continue
    soft,nid_err=frame_eq_soft(s0,C)
    if soft is None or nid_err>0.45: continue
    fsoft.append(soft)
ngate=len(fsoft)
uniq={}                                                   # unique CRC-valid 12-byte blocks
for soft in fsoft:                                        # 1) solo decode, each block position
    for i in range(3):
        st=112+i*196
        if st+196<=len(soft):
            blk=trellis_soft(soft,st)
            if _crc16(blk)==0: uniq.setdefault(bytes(blk),blk)
nsolo=len(uniq)
# 2) TIME DIVERSITY: sum soft symbols of frame pairs (repeated msgs add coherently, ~sqrt-N SNR;
#    different msgs -> garbage rejected by CRC). All frames share the status grid so bits align.
for a,b in itertools.combinations(range(len(fsoft)),2):
    for i in range(2):
        st=112+i*196
        if st+196<=len(fsoft[a]) and st+196<=len(fsoft[b]):
            comb=[fsoft[a][st+k]+fsoft[b][st+k] for k in range(196)]
            blk=trellis_soft(comb,0)
            if _crc16(blk)==0: uniq.setdefault(bytes(blk),blk)
ncomb=len(uniq)-nsolo
for blk in uniq.values():                                 # parse all unique valid TSBKs
    op=blk[0]&0x3f; opcount[op]=opcount.get(op,0)+1
    A=int.from_bytes(bytes(blk[2:10]),"big")
    if op==0x3d:   IDEN[(A>>60)&0xF]=(A&0xFFFFFFFF,(A>>32)&0x3FF)
    elif op==0x3b: sysinfo["WACN"]=(A>>36)&0xFFFFF; sysinfo["SYSID"]=(A>>24)&0xFFF
    elif op==0x3a: sysinfo["RFSS"]=blk[3]; sysinfo["SITE"]=blk[4]
    elif op==0x00: grants.append((blk[3]>>4,((blk[3]&0xf)<<8)|blk[4],(blk[5]<<8)|blk[6],(blk[7]<<16)|(blk[8]<<8)|blk[9]))
    elif op==0x02:
        for o in (2,6):
            tg=(blk[o+2]<<8)|blk[o+3]
            if tg: grants.append((blk[o]>>4,((blk[o]&0xf)<<8)|blk[o+1],tg,0))
def chan_freq(iden,chan):
    if iden not in IDEN: return None
    base,spac=IDEN[iden]; return (base*5+chan*spac*125)/1e6
print("\nTSBK (soft Viterbi + CRC-16, time-diversity combined): %d gated frames; %d unique valid TSBKs (%d solo + %d via soft-combine)"
      % (ngate,len(uniq),nsolo,ncomb))
if opcount:
    print("  opcodes decoded: %s" % {("0x%02X/%s"%(o,OPN.get(o,"?"))):n for o,n in sorted(opcount.items(),key=lambda kv:-kv[1])})
if sysinfo:
    w=sysinfo.get("WACN"); s=sysinfo.get("SYSID")
    val=" ✅ matches PSERN (WACN BEE00 / SYSID 3AB)" if w==0xBEE00 and s==0x3AB else ""
    print("  system: WACN=0x%s SYSID=0x%s RFSS=%s SITE=%s%s" %
          (("%05X"%w if w is not None else "?"),("%03X"%s if s is not None else "?"),
           sysinfo.get("RFSS","?"),sysinfo.get("SITE","?"),val))
if IDEN:
    print("  iden->freq table: %s" % {i:"base %.4f MHz, %dHz sp"%(b*5/1e6,sp*125) for i,(b,sp) in IDEN.items()})
if grants:
    seen={}
    for iden,chan,tg,_ in grants: seen.setdefault(tg,[0,iden,chan]); seen[tg][0]+=1
    print("  🎙  LIVE TALKGROUPS GRANTED:")
    for tg in sorted(seen,key=lambda t:-seen[t][0]):
        n,iden,chan=seen[tg]; fr=chan_freq(iden,chan)
        print("    TG %-6d  x%-2d  %s" % (tg,n,("voice ch %.5f MHz"%fr) if fr else "(freq: need iden-update)"))
elif uniq:
    print("  → decoding live control content; no voice grant in this %ds window (grants need someone keyed up)" % int(SECS))
else:
    print("  → no CRC-valid TSBKs this capture (marginal SNR); retry / longer capture / better antenna")
