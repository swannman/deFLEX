#!/usr/bin/env python3
# P25 Phase-2 voice-codeword chain (ported from op25 p25p2_vf.cc / rs.cc / lfsr.py): network
# descramble -> voice-subframe deinterleave (extract_vcw) -> Golay(24,12)/(23,12) FEC -> AMBE+2
# parameters u[4]. Used by p25_p2_offline.py against a saved call (p25_capture_voice.py).
#
# STATUS: VALIDATED. The chain matches op25 line-for-line (extract_vcw deinterleave, Golay 0xC75,
# the m1 PRNG, the descramble formula, and the network-scramble sequence is byte-identical to op25's
# lfsr.py) and the dibit phase->value map is the identity (0,1,2,3). On the saved call it recovers
# bit-exact AMBE+2 codewords -- 63 voice subframes decode with ZERO Golay errors, all inside the
# strongest voiced block. The earlier "high error" symptom was NOT in this chain: the demod was
# matched-filtering before removing the ~3.25 kHz clone carrier offset (now fixed in
# p25_p2_offline.demod/est_foff). Remaining: feed u[4] to the AMBE vocoder (op25 imbe_vocoder /
# mbelib -- C, the reuse point) -> PCM -> Whisper. See p25_p2_decode.py for the full tracked decoder.
import os, numpy as np
from itertools import combinations

# ---- Golay(23,12), generator 0xC75 (op25 rs.cc gly23127GetSyn); table = the 2048 weight<=3 cosets
def _getsyn(p):
    aux=0x400000
    while p & 0xFFFFF800:
        while (aux & p)==0: aux>>=1
        p ^= (aux//0x800)*0xC75
    return p
_GT={}
for _w in range(4):
    for _bits in combinations(range(23),_w):
        _e=0
        for _b in _bits: _e|=1<<_b
        _GT[_getsyn(_e)]=_e
def gly23(cw): c=_GT[_getsyn(cw&0x7FFFFF)]; return (cw^c)>>11, bin(c).count("1")
def gly24(n):  return gly23(n>>1)                          # toss parity bit then Golay23

# ---- voice-codeword deinterleave (op25 p25p2_vf::extract_vcw) : vf bit i -> c{0..3}[pos] ----
_DI=[("c0",23),("c0",5),("c1",10),("c2",3),("c0",22),("c0",4),("c1",9),("c2",2),("c0",21),("c0",3),("c1",8),("c2",1),
 ("c0",20),("c0",2),("c1",7),("c2",0),("c0",19),("c0",1),("c1",6),("c3",13),("c0",18),("c0",0),("c1",5),("c3",12),
 ("c0",17),("c1",22),("c1",4),("c3",11),("c0",16),("c1",21),("c1",3),("c3",10),("c0",15),("c1",20),("c1",2),("c3",9),
 ("c0",14),("c1",19),("c1",1),("c3",8),("c0",13),("c1",18),("c1",0),("c3",7),("c0",12),("c1",17),("c2",10),("c3",6),
 ("c0",11),("c1",16),("c2",9),("c3",5),("c0",10),("c1",15),("c2",8),("c3",4),("c0",9),("c1",14),("c2",7),("c3",3),
 ("c0",8),("c1",13),("c2",6),("c3",2),("c0",7),("c1",12),("c2",5),("c3",1),("c0",6),("c1",11),("c2",4),("c3",0)]
_LEN={"c0":24,"c1":23,"c2":11,"c3":14}
def _li(a):                                                # op25 load_i: src[0] = LSB
    d=0
    for i in range(len(a)): d=(d<<1)+a[len(a)-1-i]
    return d
def extract_vcw(dib36):
    vf=[]
    for d in dib36: vf+=[(int(d)>>1)&1,int(d)&1]           # dibit -> MSB,LSB (op25)
    C={k:[0]*v for k,v in _LEN.items()}
    for i in range(72): nm,pos=_DI[i]; C[nm][pos]=vf[i]
    return _li(C["c0"]),_li(C["c1"]),_li(C["c2"]),_li(C["c3"])
def process_vcw(dib36):                                    # 36 dibits -> (u[4], golay error count)
    c0,c1,c2,c3=extract_vcw(dib36)
    u0,e0=gly24(c0)
    pr=16*u0; mb=[]                                         # m1 PRNG keyed by u0 (op25 process_vcw)
    for _ in range(23): pr=(173*pr+13849)%65536; mb.append((pr//32768)&1)
    mb.append(0); m1=0
    for i in range(23): m1=(m1<<1)+mb[i]
    u1,e1=gly23(c1^m1)
    return (u0,u1,c2,c3), e0+e1

# ---- network descramble (op25 lfsr.p25p2_lfsr seeded by NAC/SYSID/WACN) ----
VOICE_OFFSETS=[11,48,96,133]                               # AMBE subframe starts within the descrambled body
def load_scramble(path):
    return np.array([int(v) for v in open(path).read().split(",")], dtype=np.uint8)  # 2160 dibits
def descramble_burst(dib180, scramble, sframe_pos):
    """dib180: sliced dibits of one burst; returns the 4 descrambled 36-dibit AMBE subframes."""
    out=[]
    for o in VOICE_OFFSETS:
        out.append([int(dib180[10+o+k]) ^ int(scramble[sframe_pos*180+o+k]) for k in range(36)])
    return out
