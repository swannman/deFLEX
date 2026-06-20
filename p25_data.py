#!/usr/bin/env python3
# P25 Phase-1 data-channel PDU decoder. Decodes SNDCP/data packet PDUs on a C4FM data channel:
# C4FM demod (reusing the p25_core front-end) -> frame sync -> NID (DUID 0xC = PDU) -> per-block
# deinterleave + 1/2-rate trellis (op25 block_deinterleave) -> header block (CRC-16) + data blocks
# (payload CRC-32) -> PDU payload bytes. Ported from op25 p25p1_fdma.cc process_PDU/process_blocks.
# The payload is then parsed (MBT trunking message, or SNDCP packet data -> IP/UDP/LRRP) by p25_pdu.py.
import numpy as np
from scipy.signal import firwin, upfirdn
from p25_core import SYNC, _rrc, bch_decode, crc16, DI, hard, fast_hard, NID_SYMS

# op25 block_deinterleave table (196 entries) + 1/2-rate trellis state table
_TB=[0,1,2,3,52,53,54,55,100,101,102,103,148,149,150,151, 4,5,6,7,56,57,58,59,104,105,106,107,152,153,154,155,
 8,9,10,11,60,61,62,63,108,109,110,111,156,157,158,159, 12,13,14,15,64,65,66,67,112,113,114,115,160,161,162,163,
 16,17,18,19,68,69,70,71,116,117,118,119,164,165,166,167, 20,21,22,23,72,73,74,75,120,121,122,123,168,169,170,171,
 24,25,26,27,76,77,78,79,124,125,126,127,172,173,174,175, 28,29,30,31,80,81,82,83,128,129,130,131,176,177,178,179,
 32,33,34,35,84,85,86,87,132,133,134,135,180,181,182,183, 36,37,38,39,88,89,90,91,136,137,138,139,184,185,186,187,
 40,41,42,43,92,93,94,95,140,141,142,143,188,189,190,191, 44,45,46,47,96,97,98,99,144,145,146,147,192,193,194,195, 48,49,50,51]
_NW=[[0x2,0xC,0x1,0xF],[0xE,0x0,0xD,0x3],[0x9,0x7,0xA,0x4],[0x5,0xB,0x6,0x8]]
def _cb(x): return bin(x).count("1")
def block_deinterleave(bits):
    """bits: 196 ints (symbol-order C4FM bits of one block). Returns 12 bytes (deinterleave+trellis)."""
    buf=[0]*12; state=0
    for b in range(0,196,4):
        cw=(bits[_TB[b]]<<3)|(bits[_TB[b+1]]<<2)|(bits[_TB[b+2]]<<1)|bits[_TB[b+3]]
        hd=[_cb(cw^_NW[state][j]) for j in range(4)]; state=int(np.argmin(hd))
        d=b>>2
        if d<48: buf[d>>2]|=state<<(6-((d%4)*2))
    return buf
def crc32_p25(buf, nbits):                                   # op25 p25p1_fdma crc32, poly 0x04c11db7
    g=0x04c11db7; crc=0
    for i in range(nbits):
        crc=(crc<<1)&0x1ffffffff; bit=(buf[i>>3]>>(7-(i&7)))&1
        if ((crc>>32)^bit)&1: crc^=g
    return (crc&0xffffffff)^0xffffffff

# ---- C4FM front-end (replicated from p25_core.process, exposing per-frame symbols) ----
def _frontend(y_bb, rate=48000.0):
    dec=max(1,int(round(rate/48000.0))); taps=firwin(801,7000/(rate/2))
    y=upfirdn(taps,y_bb,1,dec) if dec>1 else y_bb
    fs=rate/dec; sps=fs/4800.0
    disc=np.angle(y[1:]*np.conj(y[:-1]))*fs/(2*np.pi)
    disc=disc-np.median(disc[np.abs(disc)<4000])
    ma=np.convolve(disc,np.ones(2001)/2001,"same"); disc=disc-ma
    mf=_rrc(0.2,sps,8); f=np.convolve(disc,mf,"same")
    spsr=int(round(sps)); up=np.zeros(len(SYNC)*spsr); up[::spsr]=SYNC*600.0
    tpl=np.convolve(up,mf,"same"); tpl=tpl-tpl.mean(); L=len(tpl)
    num=np.convolve(f,tpl[::-1],"valid"); eng=np.sqrt(np.convolve(f*f,np.ones(L),"valid"))
    xc=num/(np.linalg.norm(tpl)*eng+1e-9); pol=1 if xc.max()>=abs(xc.min()) else -1; xc=xc*pol
    peaks=[]
    for k in np.where(xc>0.55)[0]:
        if 0<k<len(xc)-1 and xc[k]>=xc[k-1] and xc[k]>=xc[k+1]:
            if not peaks or k-peaks[-1]>=int(50*sps): peaks.append(int(k))
            elif xc[k]>xc[peaks[-1]]: peaks[-1]=int(k)
    return f,sps,pol,peaks,float(xc.max())

def _syms(f,pol,s0,count,sps): return np.interp(s0+np.arange(count)*sps,np.arange(len(f)),f)*pol
def _substart(xc_unused,k): return float(k)

def decode_pdus(y_bb, rate=48000.0, debug=False):
    f,sps,pol,peaks,mx=_frontend(y_bb,rate)
    kn=np.array(NID_SYMS); _keep={}
    def keep_for(n0,C,N):
        key=(n0%36,C,N)
        if key not in _keep: _keep[key]=[p for p in range(N) if (n0+p)%36!=C]
        return _keep[key]
    # status phase C via the known NID (same as p25_core)
    cache=[]
    for k in peaks:
        s0=float(k)
        if s0-2<0 or s0+60*sps>=len(f)-2: continue
        n0=int(round(s0/sps)); v=_syms(f,pol,s0,60,sps); v=v*(3/(np.percentile(np.abs(v),85)+1e-9))
        cache.append((n0,s0,v))
    if not cache: return {"frames":0,"pdus":[],"max_corr":mx}
    bestC=(-1,0)
    for Cc in range(36):
        tot=0
        for n0,s0,v in cache:
            kp=keep_for(n0,Cc,60)
            if len(kp)>=56: tot+=int(np.sum(fast_hard(v[kp[24:55]])==kn))
        if tot>bestC[0]: bestC=(tot,Cc)
    C=bestC[1]
    def nid_duid(n0,v):
        kp=keep_for(n0,C,60)
        if len(kp)<56: return None,None
        bits=[]
        for x in v[kp[24:56]]: bits+=DI[hard(x)]
        r=0
        for b in bits[:63]: r=(r<<1)|int(b)
        info,d=bch_decode(r)
        return (info,d) if d<=11 else (None,None)
    pdus=[]; nframe=0; npdu_duid=0
    for n0,s0,v in cache:
        info,d=nid_duid(n0,v)
        if info is None: continue
        nframe+=1; duid=info&0xF
        if duid!=0xC: continue
        npdu_duid+=1
        # extract a long symbol run for this frame and de-status
        NSY=56+13*98+40
        if s0+NSY*sps>=len(f)-2: continue
        vv=_syms(f,pol,s0,NSY,sps); vv=vv*(3/(np.percentile(np.abs(vv),85)+1e-9))
        kp=keep_for(n0,C,NSY)
        sym=[hard(vv[p]) for p in kp]                        # de-status'd symbols
        def block_bits(bidx):
            seg=sym[56+bidx*98:56+(bidx+1)*98]
            if len(seg)<98: return None
            bits=[]
            for s in seg: bits+=DI[s]
            return bits
        b0=block_bits(0)
        if b0 is None: continue
        hdr=block_deinterleave(b0)
        if crc16(hdr)!=0: continue                            # header CRC-16 gate
        fmt=hdr[0]&0x1f; sap=hdr[1]&0x3f; blks=hdr[6]&0x7f
        rec={"nac":info>>4,"fmt":fmt,"sap":sap,"blks":blks,"header":hdr,"data":[],"payload_ok":None}
        # data blocks + payload CRC-32 (MBT: blks data blocks, crc32 over (blks*12-4) bytes)
        dblocks=[]
        for bi in range(1,blks+1):
            bb=block_bits(bi)
            if bb is None: break
            dblocks.append(block_deinterleave(bb))
        if len(dblocks)==blks and blks>=1:
            payload=[byte for blk in dblocks for byte in blk]
            crc_calc=crc32_p25(payload,(blks*12-4)*8)
            crc_rx=(dblocks[-1][8]<<24)|(dblocks[-1][9]<<16)|(dblocks[-1][10]<<8)|dblocks[-1][11]
            rec["payload_ok"]=(crc_calc==crc_rx); rec["data"]=dblocks
            rec["payload"]=payload[:(blks*12-4)]
        pdus.append(rec)
    return {"frames":nframe,"pdu_frames":npdu_duid,"pdus":pdus,"max_corr":mx,"status_phase":C}

if __name__=="__main__":
    import sys
    y=np.fromfile(sys.argv[1],dtype=np.complex64)
    r=decode_pdus(y)
    print("max_corr %.2f, valid NID frames %d, PDU(0xC) frames %d, PDUs with header CRC OK %d"%(
        r["max_corr"],r["frames"],r.get("pdu_frames",0),len(r["pdus"])))
    for p in r["pdus"][:10]:
        po="OK" if p["payload_ok"] else ("FAIL" if p["payload_ok"] is False else "?")
        print("  PDU fmt=0x%02x sap=%d blks=%d hdrCRC=ok payloadCRC=%s hdr=%s"%(
            p["fmt"],p["sap"],p["blks"],po," ".join("%02x"%b for b in p["header"])))
