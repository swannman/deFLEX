#!/usr/bin/env python3
# P25 Phase-2 MAC layer: SACCH/FACCH ACCH decode (network descramble -> hexbit assembly ->
# RS(63,35) with fixed erasures -> CRC-12 -> MAC PDU) and the 4V/2V ESS (RS shortened 16+28 ->
# algid/keyid/MI). Ported from op25 p25p2_tdma.cc handle_acch_frame / handle_4V2V_ess /
# process_mac_pdu / handle_mac_ptt. Gives the ENCRYPTION GATE (algid 0x80 == clear) plus
# CRC-validated re-sync, source/group addresses, and the first-4V slot offset.
import numpy as np
import p25p2_fec as FEC
import p25p2_voice as V

# ACCH bit-gather offsets within the 180-dibit burst (op25 reads dibits[i], i.e. dib[10+i] after
# burstp=&dibits[10]; we pass the full 180-dibit burst so offsets are +10 vs op25's xored_burst).
SACCH_SEG=[(21,36),(58,84),(143,36)]          # (start_dibit, count): 11,48,133 in xored_burst
FACCH_SEG=[(21,36),(58,31),(110,32),(143,36)] # 11,48,100,133 in xored_burst
SACCH_J=5; SACCH_ERAS=[0,1,2,3,4,57,58,59,60,61,62]; SACCH_MSGHEX=30   # HB[5..35) = 180 bits
FACCH_J=9; FACCH_ERAS=[0,1,2,3,4,5,6,7,8,54,55,56,57,58,59,60,61,62]; FACCH_MSGHEX=26 # HB[9..35)=156

def _xb(dib180, pos, m):
    """descrambled xored_burst[m] = dib180[10+m] ^ scramble[pos*180+m] (op25 handle_packet)."""
    return int(dib180[10+m]) ^ int(V.SCR[pos*180+m])

def _acch_bits(dib180, pos, segs):
    bits=[]
    for start,cnt in segs:                       # start = absolute dib180 index (= op25 xored_burst idx + 10)
        for k in range(start, start+cnt):
            d=_xb(dib180, pos, k-10)
            bits.append((d>>1)&1); bits.append(d&1)
    return bits

def _rs_acch(bits, j, eras, msghex):
    HB=[0]*63
    for i in range(0,len(bits),6):
        HB[j]=(bits[i]<<5)+(bits[i+1]<<4)+(bits[i+2]<<3)+(bits[i+3]<<2)+(bits[i+4]<<1)+bits[i+5]; j+=1
    dec,ec=FEC.decode_rs(HB,eras)
    if ec<0: return None,ec
    # message hexbits -> bits (msghex hexbits starting at the message offset)
    moff=eras_msg_off(eras); mb=[]
    for h in range(moff, moff+msghex):
        v=dec[h]
        for b in range(5,-1,-1): mb.append((v>>b)&1)
    return mb, max(0,ec-len(eras))

def eras_msg_off(eras):
    # first non-erased message hexbit index (message region 0..34)
    e=set(eras); h=0
    while h in e: h+=1
    return h

def decode_acch(dib180, pos, kind):
    segs,j,eras,msghex = (SACCH_SEG,SACCH_J,SACCH_ERAS,SACCH_MSGHEX) if kind=="SACCH" else (FACCH_SEG,FACCH_J,FACCH_ERAS,FACCH_MSGHEX)
    bits=_acch_bits(dib180,pos,segs)
    mb,ec=_rs_acch(bits,j,eras,msghex)
    if mb is None: return None
    # CRC: message is mlen bits + 12 CRC. Try the standard split (mlen = msghex*6 - 12).
    mlen=msghex*6-12
    if not FEC.crc12_ok(mb, mlen): return None
    nby=mlen//8
    byte_buf=[0]*32
    for i in range(nby):
        byte_buf[i]=sum(mb[i*8+b]<<(7-b) for b in range(8))
    return parse_mac(byte_buf,nby,ec)

OPC={0:"SIGNAL",1:"PTT",2:"END_PTT",3:"IDLE",4:"ACTIVE",6:"HANGTIME"}
def parse_mac(bb, ln, rs_errs):
    offset=(bb[0]>>2)&0x7; opcode=(bb[0]>>5)&0x7
    out={"opcode":opcode,"op":OPC.get(opcode,"op%d"%opcode),"offset":offset,"rs_errs":rs_errs,"len":ln}
    if opcode==1:  # MAC_PTT
        out["algid"]=bb[10]; out["keyid"]=(bb[11]<<8)+bb[12]
        out["srcaddr"]=(bb[13]<<16)+(bb[14]<<8)+bb[15]; out["grpaddr"]=(bb[16]<<8)+bb[17]
        out["encrypted"]=bb[10]!=0x80
    return out

# ---- ESS from 4V/2V bursts (op25 handle_4V2V_ess): ESS region = xored_burst[84..] ----
def ess_from_superframe(by_id):
    """by_id: {burst_id 0..4 -> (dib180, pos)}. 4V=burst_id 0-3 (ESS-B), 2V=4 (ESS-A)."""
    if any(b not in by_id for b in range(5)): return None
    ESS_B=[0]*16; ESS_A=[0]*28
    def E(dib180,pos,t): return _xb(dib180,pos,84+t)   # ESS region
    for bid in range(4):
        dib,pos=by_id[bid]
        for i in range(0,12,3):
            ESS_B[4*bid+i//3]=(E(dib,pos,i)<<4)+(E(dib,pos,i+1)<<2)+E(dib,pos,i+2)
    dib,pos=by_id[4]; j=0
    for i in range(28):
        ESS_A[i]=(E(dib,pos,j)<<4)+(E(dib,pos,j+1)<<2)+E(dib,pos,j+2)
        j=j+4 if i==15 else j+3
    cw=[0]*19+ESS_B+ESS_A                               # shortened RS(63,35)
    dec,ec=FEC.decode_rs(cw)
    if ec<0 or ec>14: return None
    EB=dec[19:35]
    algid=(EB[0]<<2)+(EB[1]>>4); keyid=((EB[1]&15)<<12)+(EB[2]<<6)+EB[3]
    return {"algid":algid,"keyid":keyid,"encrypted":algid!=0x80,"rs_errs":ec}
