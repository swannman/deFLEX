#!/usr/bin/env python3
# Soft-decision P25-P2 voice-codeword decode. The hard chain (p25p2_voice) slices dibits then
# hard-decodes Golay; this carries per-bit LLRs from the complex differential phasors all the way
# into ML Golay (argmax over the 4096-word codebooks). ~1.5-2 dB over hard decode at the cliff,
# and yields a per-subframe soft "correction" count that feeds the MBE error-rate gate.
#
# LLR convention (post-derotation differential phasor z = sym[n]*conj(sym[n-1])*exp(-j*th)):
#   dibit value v in {0,1,2,3} -> phase [pi/4,3pi/4,-pi/4,-3pi/4]; MSB=v>>1, LSB=v&1.
#   MSB=0 <=> Im(z)>0  -> LLR_MSB = Im(z);   LSB=0 <=> Re(z)>0 -> LLR_LSB = Re(z).
#   network descramble XORs the dibit with scramble s -> flip LLR sign per s bit.
import numpy as np
from p25p2_voice import _DI, _LEN, _getsyn, VOICE_OFFSETS

# ---- Golay codebooks (systematic, message = high 12 bits), built from generator 0xC75 ----
def _enc23(m):                                  # (23,12): cw = (m<<11) ^ syndrome
    return (m<<11) ^ _getsyn(m<<11)
def _enc24(m):                                  # (24,12): append overall even-parity bit
    c=_enc23(m); return (c<<1) | (bin(c).count("1") & 1)
_M=np.arange(4096)
_CW23=np.array([_enc23(int(m)) for m in _M], dtype=np.int64)
_CW24=np.array([_enc24(int(m)) for m in _M], dtype=np.int64)
def _bits_pm(cws, n):                            # (4096,n) of +-1, bit b at column b (LSB..MSB)
    B=((cws[:,None]>>np.arange(n)[None,:])&1)
    return 1-2*B
_PM23=_bits_pm(_CW23,23); _PM24=_bits_pm(_CW24,24)

def _soft_golay(llr, PM, CW, nbits):
    """llr[b] aligned to integer bit b (LLR>0 => bit 0). Returns (message, soft_corrections)."""
    metric=PM @ llr                              # (4096,)
    mi=int(np.argmax(metric)); m=int(_M[mi])
    hard=int(np.sum((llr<0).astype(np.int64) * (1<<np.arange(nbits))))
    soft_corr=bin(int(CW[mi]) ^ hard).count("1")
    return m, soft_corr

def _vf_llr(z36, scr36):
    """36 derotated differential phasors + 36 scramble dibits -> 72 descrambled bit-LLRs (vf order)."""
    vf=np.empty(72)
    for i in range(36):
        s=int(scr36[i]); zi=z36[i]
        vf[2*i]  = zi.imag * (1-2*((s>>1)&1))    # MSB
        vf[2*i+1]= zi.real * (1-2*(s&1))         # LSB
    return vf

def process_vcw_soft(z36, scr36):
    """z36: 36 complex derotated differential phasors of one AMBE subframe. scr36: its scramble
    dibits. Returns (u[4], soft_corrections) -- soft analogue of p25p2_voice.process_vcw."""
    vf=_vf_llr(z36, scr36)
    C={k:np.zeros(v) for k,v in _LEN.items()}
    for i in range(72):
        nm,pos=_DI[i]; C[nm][pos]=vf[i]
    u0,e0=_soft_golay(C["c0"], _PM24, _CW24, 24)
    # m1 PRNG keyed by u0 (op25), then descramble c1 LLRs by m1 (sign flip per m1 bit)
    pr=16*u0; mb=[]
    for _ in range(23): pr=(173*pr+13849)%65536; mb.append((pr//32768)&1)
    m1=0
    for i in range(23): m1=(m1<<1)+mb[i]
    c1=C["c1"].copy()
    for b in range(23):
        if (m1>>b)&1: c1[b]=-c1[b]
    u1,e1=_soft_golay(c1, _PM23, _CW23, 23)
    u2=int(np.sum((C["c2"]<0).astype(np.int64)*(1<<np.arange(11))))   # uncoded
    u3=int(np.sum((C["c3"]<0).astype(np.int64)*(1<<np.arange(14))))
    return (u0,u1,u2,u3), e0+e1

def descramble_soft(z180, scr_seq, sframe_pos):
    """z180: 180 derotated differential phasors of a burst. Returns the 4 (z36, scr36) AMBE
    subframes (op25 layout: data at burst dibit 10+o, scramble at sframe_pos*180+o)."""
    out=[]
    for o in VOICE_OFFSETS:
        z=z180[10+o:10+o+36]
        scr=[int(scr_seq[sframe_pos*180+o+k]) for k in range(36)]
        out.append((z,scr))
    return out
