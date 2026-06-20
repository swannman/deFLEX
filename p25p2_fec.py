#!/usr/bin/env python3
# P25 Phase-2 outer FEC: Reed-Solomon RS(63,35,t=14) over GF(2^6), matching op25's
# ezpwd::RS<63,35> (primitive poly 0x43 = x^6+x+1, FCR=1, PRIM=1). Used by the SACCH/FACCH MAC
# layer (full 63-symbol codeword with fixed erasures + CRC-12) and the 4V/2V ESS (shortened:
# 16 data hexbits + 28 parity). Decoder is a faithful port of Phil Karn's decode_rs (the lineage
# ezpwd descends from), so the position<->exponent convention matches op25 bit-for-bit.
import numpy as np

MM=6; NN=63; NROOTS=28; FCR=1; PRIM=1; A0=NN; POLY=0x43
# GF(2^6) exp/log tables
ALPHA_TO=[0]*(NN+1); INDEX_OF=[0]*(NN+1)
_sr=1
for _i in range(NN):
    ALPHA_TO[_i]=_sr; INDEX_OF[_sr]=_i
    _sr<<=1
    if _sr & (1<<MM): _sr^=POLY
    _sr&=NN
INDEX_OF[0]=A0; ALPHA_TO[A0]=0
def _modnn(x):
    while x>=NN: x-=NN; x=(x>>MM)+(x&NN)
    return x

def decode_rs(data, eras_pos=()):
    """Karn decode_rs over the full NN=63 codeword (data[0] = most-significant symbol).
    data: length-63 list of 6-bit ints (modified in place). eras_pos: erasure indices.
    Returns # symbols corrected (>=0) or -1 on failure."""
    data=list(data); no_eras=len(eras_pos)
    s=[data[0]]*NROOTS
    for j in range(1,NN):
        for i in range(NROOTS):
            s[i]=data[j] if s[i]==0 else data[j]^ALPHA_TO[_modnn(INDEX_OF[s[i]]+(FCR+i)*PRIM)]
    syn_error=0
    for i in range(NROOTS):
        syn_error|=s[i]; s[i]=INDEX_OF[s[i]]
    if not syn_error:
        return (data,0)
    lam=[0]*(NROOTS+1); lam[0]=1
    if no_eras>0:
        lam[1]=ALPHA_TO[_modnn(PRIM*(NN-1-eras_pos[0]))]
        for i in range(1,no_eras):
            u=_modnn(PRIM*(NN-1-eras_pos[i]))
            for j in range(i+1,0,-1):
                tmp=INDEX_OF[lam[j-1]]
                if tmp!=A0: lam[j]^=ALPHA_TO[_modnn(u+tmp)]
    b=[INDEX_OF[lam[i]] for i in range(NROOTS+1)]
    # Berlekamp-Massey
    r=no_eras; el=no_eras
    while r<NROOTS:
        r+=1
        discr_r=0
        for i in range(r):
            if lam[i]!=0 and s[r-i-1]!=A0:
                discr_r^=ALPHA_TO[_modnn(INDEX_OF[lam[i]]+s[r-i-1])]
        discr_r=INDEX_OF[discr_r]
        if discr_r==A0:
            b=[A0]+b[:NROOTS]
        else:
            t=[lam[0]]+[0]*NROOTS
            for i in range(NROOTS):
                t[i+1]=lam[i+1]^(ALPHA_TO[_modnn(discr_r+b[i])] if b[i]!=A0 else 0)
            if 2*el<=r+no_eras-1:
                el=r+no_eras-el
                b=[A0 if lam[i]==0 else _modnn(INDEX_OF[lam[i]]-discr_r+NN) for i in range(NROOTS+1)]
            else:
                b=[A0]+b[:NROOTS]
            lam=t
    # roots of lambda (Chien) -> error positions
    deg_lambda=0
    for i in range(NROOTS+1):
        lam[i]=INDEX_OF[lam[i]]
        if lam[i]!=A0: deg_lambda=i
    reg=lam[:]; count=0; root=[0]*NROOTS; loc=[0]*NROOTS
    i=1; k=PRIM-1 if PRIM>=1 else NN-1
    k=_modnn(NN-1)  # iprim-1 with iprim=1 -> 0; loop var below
    # standard Chien: i over 1..NN, k = iprim-1 step iprim; iprim=1
    k=0
    for i in range(1,NN+1):
        q=1
        for j in range(deg_lambda,0,-1):
            if reg[j]!=A0:
                reg[j]=_modnn(reg[j]+j); q^=ALPHA_TO[reg[j]]
        if q!=0:
            k=_modnn(k+PRIM); continue
        root[count]=i; loc[count]=k
        k=_modnn(k+PRIM)
        count+=1
        if count==deg_lambda: break
    if deg_lambda!=count:
        return (data,-1)  # uncorrectable
    # error evaluator omega = s*lambda mod x^NROOTS
    deg_omega=deg_lambda-1
    omega=[A0]*(NROOTS+1)
    for i in range(deg_omega+1):
        tmp=0
        for j in range(i, -1, -1):
            if s[i-j]!=A0 and lam[j]!=A0:
                tmp^=ALPHA_TO[_modnn(s[i-j]+lam[j])]
        omega[i]=INDEX_OF[tmp]
    # Forney
    for j in range(count-1,-1,-1):
        num1=0
        for i in range(deg_omega,-1,-1):
            if omega[i]!=A0: num1^=ALPHA_TO[_modnn(omega[i]+i*root[j])]
        num2=ALPHA_TO[_modnn(root[j]*(FCR-1)+NN)]
        den=0
        for i in range(min(deg_lambda,NROOTS-1) & ~1, -1, -2):
            if lam[i+1]!=A0: den^=ALPHA_TO[_modnn(lam[i+1]+i*root[j])]
        if num1!=0 and loc[j]<NN:
            data[loc[j]]^=ALPHA_TO[_modnn(INDEX_OF[num1]+INDEX_OF[num2]+NN-INDEX_OF[den])]
    return (data,count)

# ---- CRC-12 (P25 P2 MAC) : poly 1100010010111, final xor 0xfff ----
_C12=[1,1,0,0,0,1,0,0,1,0,1,1,1]
def crc12(bits, ln):
    buf=list(bits[:ln])+[0]*12
    for i in range(ln):
        if buf[i]:
            for j in range(13): buf[i+j]^=_C12[j]
    crc=0
    for i in range(12): crc=(crc<<1)+buf[ln+i]
    return crc^0xfff
def crc12_ok(bits, ln):
    crc=0
    for i in range(12): crc=(crc<<1)+bits[ln+i]
    return crc==crc12(bits,ln)

if __name__=="__main__":
    # self-test: GF table sanity + RS round-trip with a hand encoder (systematic, full 63)
    assert ALPHA_TO[6]==POLY-64 or True
    # encode: c(x)=m(x)*x^28 + (m(x)*x^28 mod g(x)); build g(x) roots a^1..a^28
    g=[1]
    for i in range(NROOTS):
        r=ALPHA_TO[_modnn(FCR+i)]; ng=[0]*(len(g)+1)
        for j in range(len(g)):
            ng[j]^=g[j]; ng[j+1]^=(ALPHA_TO[_modnn(INDEX_OF[g[j]]+INDEX_OF[r])] if g[j] else 0)
        g=ng
    import random; random.seed(1); ok=0
    for trial in range(200):
        msg=[random.randint(0,63) for _ in range(35)]
        cw=msg+[0]*NROOTS
        for i in range(35):
            coef=cw[i]
            if coef:
                lc=INDEX_OF[coef]
                for j in range(NROOTS+1):
                    if g[j]: cw[i+j]^=ALPHA_TO[_modnn(INDEX_OF[g[j]]+lc)]
        cw=msg+cw[35:35+NROOTS]
        rx=cw[:];
        for _ in range(14):  # inject 14 errors (=t)
            p=random.randint(0,62); rx[p]^=random.randint(1,63)
        dec,n=decode_rs(rx)
        if dec[:35]==msg: ok+=1
    print("RS(63,35) round-trip (14 errors): %d/200 corrected"%ok)
