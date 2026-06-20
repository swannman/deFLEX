#!/usr/bin/env python3
# p25_core.py — P25 Phase-1 C4FM control-channel decode core (importable, pure numpy/scipy).
# DSP + protocol: drift-tracked FM-discriminator front end, matched-filter sync acquisition,
# BCH(63,16) NID FEC, soft-decision 1/2-trellis Viterbi + CRC-16 TSBK decode with known-NID
# pilot equalization and time-diversity soft-combining. Used by p25_decoder.py (one-shot) and
# p25_receiver.py (continuous). See docs/p25.md. Default target: PSERN Core CC (NAC 0x3A5).
import numpy as np, itertools
from scipy.signal import firwin, lfilter, welch, upfirdn

PSERN_NAC=0x3A5
DUID={0x0:"HDU",0x3:"TDU",0x5:"LDU1",0x7:"TSBK",0xA:"LDU2",0xC:"PDU",0xF:"TDULC"}
OPN={0x00:"GRP_V_GRANT",0x02:"GRP_V_GRANT_UPD",0x03:"GRP_V_GRANT_UPD_EXP",0x04:"UU_V_GRANT",
     0x06:"UU_V_GRANT_UPD",0x16:"SNDCP_GRANT",0x27:"DENY_RSP",0x28:"GRP_AFF_RSP",0x29:"SCCB_EXP",
     0x2C:"U_REG_RSP",0x2F:"U_DEREG_ACK",0x33:"IDEN_UP_TDMA",0x34:"IDEN_UP_VU",0x39:"SCCB",
     0x3A:"RFSS_STS",0x3B:"NET_STS",0x3C:"ADJ_STS",0x3D:"IDEN_UP"}

# ===== BCH(63,16,t=11) NID FEC: narrow-sense, GF(2^6), x^6+x+1; ML over all 2^16 codewords =====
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
    dg=g.bit_length()-1
    def enc(info):
        msg=info<<dg; x=msg
        while x and x.bit_length()-1>=dg: x^=g<<((x.bit_length()-1)-dg)
        return msg|x
    return g,dg,enc,np.array([enc(i) for i in range(1<<16)],dtype=np.uint64)
_G,_DG,_enc,_CWS=_build_bch()
_POP=np.array([bin(i).count("1") for i in range(256)],dtype=np.uint16)
def bch_decode(r63):                                      # -> (info16 = NAC<<4|DUID, #errors)
    x=(_CWS ^ np.uint64(r63)).view(np.uint8).reshape(-1,8)
    d=_POP[x].sum(1); i=int(np.argmin(d)); return i,int(d[i])

# ===== C4FM symbols / known-NID pilot =====
SYNC=np.array([3,3,3,3,3,-3,3,3,-3,-3,3,3,-3,-3,-3,-3,3,-3,3,-3,-3,-3,-3,-3],float)
DI={3:(0,1),1:(0,0),-1:(1,0),-3:(1,1)}; _DIINV={(0,1):3.0,(0,0):1.0,(1,0):-1.0,(1,1):-3.0}
LV=np.array([-3.,-1,1,3])
def hard(v): return LV[np.argmin(np.abs(LV-v))]
def fast_hard(a): return np.clip(np.round((np.asarray(a)+3)/2)*2-3,-3,3)   # vectorized slice -> {-3,-1,1,3}
_KNOWN=_enc((PSERN_NAC<<4)|0x7)                           # known control-frame NID codeword
NID_SYMS=[_DIINV[((_KNOWN>>(62-2*k))&1,(_KNOWN>>(61-2*k))&1)] for k in range(31)]
PILOT=list(SYNC.astype(float))+NID_SYMS                  # 55 known info symbols (sync + NID)

# ===== TSBK: deinterleave + 1/2-rate trellis + CRC-16 (algorithm from op25 p25p1_fdma.cc) =====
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
def crc16(buf):                                           # returns 0 over a valid 12-byte block
    poly=(1<<12)+(1<<5)+(1<<0); crc=0
    for byte in buf:
        for j in range(8):
            bit=(byte>>(7-j))&1; crc=((crc<<1)|bit)&0x1ffff
            if crc&0x10000: crc=(crc&0xffff)^poly
    return (crc^0xffff)&0xffff
_NEG=-1e9
def trellis_soft(soft,start):                             # soft-decision Viterbi -> 12 bytes
    pm=[0.0,_NEG,_NEG,_NEG]; tb=[[0]*4 for _ in range(49)]
    for s in range(49):
        d0=start+_DEINT[4*s]; d1=start+_DEINT[4*s+1]; d2=start+_DEINT[4*s+2]; d3=start+_DEINT[4*s+3]
        npm=[_NEG]*4
        for st in range(4):
            if pm[st]<=_NEG/2: continue
            for j in range(4):
                cw=_NEXT[st][j]
                br=(soft[d0]*(1-2*((cw>>3)&1))+soft[d1]*(1-2*((cw>>2)&1))
                   +soft[d2]*(1-2*((cw>>1)&1))+soft[d3]*(1-2*(cw&1)))
                v=pm[st]+br
                if v>npm[j]: npm[j]=v; tb[s][j]=st
        pm=npm
    seq=[0]*49; seq[48]=max(range(4),key=lambda q:pm[q])
    for s in range(48,0,-1): seq[s-1]=tb[s][seq[s]]
    buf=[0]*12
    for d in range(48): buf[d>>2]|=seq[d]<<(6-((d%4)*2))
    return buf
_TDMA_SLOTS=[1,1,1,2,4,2,2,2,2,2,2,2,2,2,2,2]            # channel_type -> slots/carrier (op25)
def parse_tsbk(blk, iden, grants, opcount, sysinfo):
    op=blk[0]&0x3f; opcount[op]=opcount.get(op,0)+1
    A=int.from_bytes(bytes(blk[2:10]),"big")              # iden value = (base[5Hz], spacing[125Hz], slots)
    if op==0x3d:   iden[(A>>60)&0xF]=(A&0xFFFFFFFF,(A>>32)&0x3FF,1)             # FDMA IDEN_UP
    elif op==0x33: iden[(A>>60)&0xF]=(A&0xFFFFFFFF,(A>>32)&0x3FF,_TDMA_SLOTS[(A>>56)&0xF])  # TDMA IDEN_UP
    elif op==0x3b: sysinfo["WACN"]=(A>>36)&0xFFFFF; sysinfo["SYSID"]=(A>>24)&0xFFF
    elif op==0x3a: sysinfo["RFSS"]=blk[3]; sysinfo["SITE"]=blk[4]
    elif op==0x00: grants.append((blk[3]>>4,((blk[3]&0xf)<<8)|blk[4],(blk[5]<<8)|blk[6],(blk[7]<<16)|(blk[8]<<8)|blk[9]))
    elif op==0x02:
        for o in (2,6):
            tg=(blk[o+2]<<8)|blk[o+3]
            if tg: grants.append((blk[o]>>4,((blk[o]&0xf)<<8)|blk[o+1],tg,0))
def chan_freq(iden_tbl, iden, chan):                      # TDMA: LSBs select the slot -> divide by slots
    if iden not in iden_tbl: return None
    e=iden_tbl[iden]; slots=e[2] if len(e)>2 else 1
    return (e[0]*5 + (chan//slots)*e[1]*125)/1e6

# ===== front end =====
def _rrc(beta,sps,span):
    n=np.arange(-span*sps/2,span*sps/2+1); x=n/sps; h=np.zeros_like(x)
    for i,v in enumerate(x):
        if abs(v)<1e-8: h[i]=1-beta+4*beta/np.pi
        elif beta>0 and abs(abs(v)-1/(4*beta))<1e-6:
            h[i]=(beta/np.sqrt(2))*((1+2/np.pi)*np.sin(np.pi/(4*beta))+(1-2/np.pi)*np.cos(np.pi/(4*beta)))
        else:
            h[i]=(np.sin(np.pi*v*(1-beta))+4*beta*v*np.cos(np.pi*v*(1+beta)))/(np.pi*v*(1-(4*beta*v)**2))
    return h/np.sqrt(np.sum(h**2))
def _snr_est(yy,rate):
    ff,P=welch(yy,fs=rate,nperseg=8192,return_onesided=False); ff=np.fft.fftshift(ff); P=np.fft.fftshift(P)
    return float(P[np.abs(ff)<6.25e3].mean()/(np.median(P[(np.abs(ff)>50e3)&(np.abs(ff)<250e3)])+1e-30))
def to_baseband(data, rate, shift=0.30e6, diversity=False):
    # data: (nch, N) at tuner center = CC - shift. Returns (complex baseband with CC at 0, div_info|None)
    t=np.arange(data.shape[1])/rate; dr=np.exp(-2j*np.pi*shift*t)
    if not diversity or data.shape[0]<2: return data[0]*dr, None
    y0=data[0]*dr; y1=data[1]*dr; w0=_snr_est(y0,rate); w1=_snr_est(y1,rate)
    if w1>w0: y0,y1,w0,w1=y1,y0,w1,w0                     # co-phase off the better-SNR channel
    win=4800; y=np.empty_like(y0)
    for i in range(0,len(y0),win):
        a=y0[i:i+win]; b=y1[i:i+win]; h=np.vdot(a,b)/(np.vdot(a,a)+1e-12)
        y[i:i+win]=w0*a+w1*(np.conj(h)/(abs(h)+1e-12))*b
    return y, {"snr0":w0,"snr1":w1}

# ===== full decode of one baseband chunk =====
def process(y_bb, rate, fc=854.28750e6, status_phase=None, do_combine=True, combine_window=4):
    # status_phase: lock the absolute status-grid phase (skip the 36-phase search) once known.
    # do_combine: time-diversity soft-combine; combine_window caps it to consecutive frames (real-time).
    dec=max(1,int(round(rate/48000.0))); taps=firwin(801,7000/(rate/2))
    y=upfirdn(taps, y_bb, up=1, down=dec) if dec>1 else lfilter(taps,1,y_bb)  # polyphase: ~dec x faster
    fs=rate/dec; sps=fs/4800.0
    disc=np.angle(y[1:]*np.conj(y[:-1]))*fs/(2*np.pi)
    off=np.median(disc[np.abs(disc)<4000]); disc=disc-off
    box=2001; ma=np.convolve(disc,np.ones(box)/box,"same"); disc=disc-ma
    mf=_rrc(0.2,sps,8); f=np.convolve(disc,mf,"same")
    spsr=int(round(sps)); up=np.zeros(len(SYNC)*spsr); up[::spsr]=SYNC*600.0
    tpl=np.convolve(up,mf,"same"); tpl=tpl-tpl.mean(); L=len(tpl)
    if len(f)<=L: return {"max_corr":0,"n_peaks":0,"n_frames":0,"mean_sync":0,"locked":False,
        "offset_hz":off,"drift_hz":float(ma.max()-ma.min()),"nac":None,"n_bch_valid":0,
        "n_total_frames":0,"mean_bch_err":0,"duids":{},"sysinfo":{},"iden":{},"grants":[],
        "opcodes":{},"n_tsbk":0,"n_solo":0,"n_combine":0}
    num=np.convolve(f,tpl[::-1],"valid"); eng=np.sqrt(np.convolve(f*f,np.ones(L),"valid"))
    xc=num/(np.linalg.norm(tpl)*eng+1e-9)
    pol=1 if np.max(xc)>=abs(np.min(xc)) else -1; xc=xc*pol
    thr=0.55; mind=int(800*sps); peaks=[]
    for k in np.where(xc>thr)[0]:
        if 0<k<len(xc)-1 and xc[k]>=xc[k-1] and xc[k]>=xc[k+1]:
            if not peaks or k-peaks[-1]>=mind: peaks.append(int(k))
            elif xc[k]>xc[peaks[-1]]: peaks[-1]=int(k)
    def syms_from(start,count): idx=start+np.arange(count)*sps; return np.interp(idx,np.arange(len(f)),f)*pol
    def subsample_start(k):
        if 0<k<len(xc)-1:
            a,b,c=xc[k-1],xc[k],xc[k+1]; d=(a-c)/(2*(a-2*b+c)+1e-12); return k+np.clip(d,-1,1)
        return float(k)
    def fine_time(k):
        s0=subsample_start(k); best=(-1,s0)
        for d in np.arange(-1.0,1.01,0.25):
            v=syms_from(s0+d,len(SYNC)); sc=3/(np.percentile(np.abs(v),85)+1e-9)
            m=int(np.sum(fast_hard(v*sc)==SYNC))
            if m>best[0]: best=(m,s0+d)
        return best
    POST=60; NSYM=24+32+3*98+16
    valid=[]
    for k in peaks:
        s0=subsample_start(k)
        if s0-2<0 or s0+NSYM*sps>=len(f)-2: continue
        m,s0=fine_time(k); valid.append((s0,m))
    out={"max_corr":float(np.max(xc)),"n_peaks":len(peaks),"n_frames":len(valid),
         "mean_sync":float(np.mean([m for _,m in valid])) if valid else 0,
         "offset_hz":float(off),"drift_hz":float(ma.max()-ma.min())}
    if peaks and len(peaks)>=2:
        sp=np.diff(peaks)/sps; vmode=np.round(sp).astype(int)
        u,c=np.unique(vmode,return_counts=True); mode=int(u[np.argmax(c)])
        out["locked"]=bool(len(peaks)>=12 and abs(mode-864)<=4)
    else: out["locked"]=False
    fvv=[]                                                # cache per-frame scaled symbols + abs index
    for s0,_ in valid:
        v=syms_from(s0,POST); fvv.append((int(round(s0/sps)), v*(3/(np.percentile(np.abs(v),85)+1e-9))))
    _keep={}
    def keep_for(n0,C):                                   # kept (non-status) positions; depends on n0%36,C
        key=(n0%36,C)
        if key not in _keep: _keep[key]=[p for p in range(POST) if (n0+p)%36!=C]
        return _keep[key]
    knownNID=np.array(NID_SYMS)
    if status_phase is not None:
        C=status_phase
    elif fvv:                                             # find status phase cheaply via the KNOWN NID
        bestC=(-1,0)
        for Cc in range(36):
            tot=0
            for n0,vv in fvv:
                kp=keep_for(n0,Cc)
                if len(kp)>=56: tot+=int(np.sum(fast_hard(vv[kp[24:55]])==knownNID))
            if tot>bestC[0]: bestC=(tot,Cc)
        C=bestC[1]
    else: C=0
    def nid_cw_at(n0,vv):
        kp=keep_for(n0,C)
        if len(kp)<56: return 0
        bits=[]
        for x in vv[kp[24:56]]: bits+=DI[hard(x)]
        r=0
        for b in bits[:63]: r=(r<<1)|int(b)
        return r
    rr=[bch_decode(nid_cw_at(n0,vv)) for n0,vv in fvv]
    nv=sum(1 for _,d in rr if d<=11)
    nacs={}; duids={}; dists=[]
    for info,d in (rr or []):
        if d>11: continue
        nacs[info>>4]=nacs.get(info>>4,0)+1; duids[info&0xF]=duids.get(info&0xF,0)+1; dists.append(d)
    out.update({"nac":(max(nacs,key=nacs.get) if nacs else None),"status_phase":C,
                "n_bch_valid":nv,"n_total_frames":len(valid),
                "mean_bch_err":float(np.mean(dists)) if dists else 0.0,"duids":duids})
    # TSBK: pilot-equalize gated frames, soft-decode solo + time-diversity-combined; parse
    EQT=7; EQC=3
    def frame_eq_soft(s0):
        n0=int(round(s0/sps)); vv=syms_from(s0,NSYM); sc=3/(np.percentile(np.abs(vv[:140]),85)+1e-9); vv=vv*sc
        exp={}; ii=0
        for t in range(NSYM):
            if (n0+t)%36==C: continue
            if ii<len(PILOT): exp[t]=(PILOT[ii],ii)
            ii+=1
        rows=[]; tgt=[]
        for t,(e,_ii) in exp.items():
            if EQC<=t<len(vv)-EQC: rows.append(list(vv[t-EQC:t+EQC+1])+[1.0]); tgt.append(e)
        if len(rows)<12: return None,1.0
        A=np.array(rows); w,*_=np.linalg.lstsq(A.T@A+1e-2*np.eye(EQT+1),A.T@np.array(tgt),rcond=None)
        eq=vv.copy()
        for t in range(EQC,len(vv)-EQC): eq[t]=np.dot(list(vv[t-EQC:t+EQC+1])+[1.0],w)
        nerr=sum(1 for t,(e,ii) in exp.items() if ii>=24 and hard(eq[t])!=e)
        ntot=sum(1 for _,(e,ii) in exp.items() if ii>=24)
        soft=[]
        for t in range(NSYM):
            if (n0+t)%36==C: continue
            x=eq[t]; soft.append(float(x)); soft.append(float(2.0-abs(x)))
        return soft, nerr/max(ntot,1)
    fsoft=[]
    for s0,_ in valid:
        if s0+NSYM*sps>=len(f)-2: continue
        soft,nerr=frame_eq_soft(s0)
        if soft is not None and nerr<=0.45: fsoft.append(soft)
    uniq={}
    for soft in fsoft:
        for i in range(3):
            st=112+i*196
            if st+196<=len(soft):
                blk=trellis_soft(soft,st)
                if crc16(blk)==0: uniq.setdefault(bytes(blk),blk)
    nsolo=len(uniq)
    if do_combine:
        pairs=([(a,b) for a in range(len(fsoft)) for b in range(a+1,min(a+1+combine_window,len(fsoft)))]
               if combine_window else list(itertools.combinations(range(len(fsoft)),2)))
        for a,b in pairs:
            for i in range(2):
                st=112+i*196
                if st+196<=len(fsoft[a]) and st+196<=len(fsoft[b]):
                    comb=[fsoft[a][st+k]+fsoft[b][st+k] for k in range(196)]
                    blk=trellis_soft(comb,0)
                    if crc16(blk)==0: uniq.setdefault(bytes(blk),blk)
    iden={}; grants=[]; opcount={}; sysinfo={}
    for blk in uniq.values(): parse_tsbk(blk,iden,grants,opcount,sysinfo)
    out.update({"sysinfo":sysinfo,"iden":iden,"grants":grants,"opcodes":opcount,
                "tsbk_blocks":[list(b) for b in uniq.values()],  # raw CRC-valid TSBKs for full harvest
                "n_tsbk":len(uniq),"n_solo":nsolo,"n_combine":len(uniq)-nsolo,"n_gated":len(fsoft)})
    return out


class P25Stream:
    """Stateful real-time P25 control-channel decoder (like FLEXStream/POCSAGStream).
    feed() continuous complex baseband captured at tuner center (= fc - shift); it derotates
    the control channel to DC with continuous phase, processes OVERLAPPED windows, and calls
    on_grant(tg, freq|None, src, iden, chan) once per new talkgroup grant (deduped). Accumulates
    the IDEN->frequency table + system info and locks the status-grid phase once acquired so each
    window skips the 36-phase search (keeps it real-time)."""
    def __init__(self, rate, fc=854.28750e6, shift=0.30e6, on_grant=None, on_window=None,
                 window_s=1.5, advance_s=1.2, dedup_s=15.0):
        self.rate=rate; self.fc=fc; self.shift=shift; self.on_grant=on_grant; self.on_window=on_window
        self.win=int(rate*window_s); self.adv=int(rate*advance_s); self.dedup=dedup_s
        self.buf=np.zeros(0,np.complex64); self.acc=0.0
        self.iden={}; self.sysinfo={}; self.status_phase=None; self.last={}
        self.stats={"windows":0,"frames":0,"nid_valid":0,"tsbk":0,"grants":0}
        self.last_window={}
    def feed(self, samples, t=None):
        import time as _t
        s=np.asarray(samples,np.complex64); m=len(s)
        if m:
            ph=self.acc+self.shift*np.arange(m)/self.rate
            self.buf=np.concatenate([self.buf, s*np.exp(-2j*np.pi*ph).astype(np.complex64)])
            self.acc=(self.acc+self.shift*m/self.rate)%1.0
        while len(self.buf)>=self.win:
            self._decode(self.buf[:self.win], t if t is not None else _t.time())
            self.buf=self.buf[self.adv:]
    def _decode(self, y, now):
        r=process(y, self.rate, fc=self.fc, status_phase=self.status_phase, do_combine=True)
        st=self.stats; st["windows"]+=1; st["frames"]+=r["n_frames"]
        st["nid_valid"]+=r["n_bch_valid"]; st["tsbk"]+=r["n_tsbk"]; self.last_window=r
        if self.status_phase is None:
            if r.get("nac")==PSERN_NAC and r["n_bch_valid"]>=2: self.status_phase=r["status_phase"]
        elif r["n_frames"]>=6 and r["n_bch_valid"]==0:
            self.status_phase=None                            # phase drifted/wrong -> re-search next window
        for k,v in r["iden"].items(): self.iden[k]=v
        self.sysinfo.update(r["sysinfo"])
        for iden,chan,tg,src in r["grants"]:
            key=(tg,chan)
            if key in self.last and now-self.last[key]<self.dedup: self.last[key]=now; continue
            self.last[key]=now; st["grants"]+=1
            if self.on_grant: self.on_grant(tg, chan_freq(self.iden,iden,chan), src, iden, chan)
        if self.on_window: self.on_window(r)
