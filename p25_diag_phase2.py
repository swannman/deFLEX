#!/usr/bin/env python3
# Phase-4 step 1: prove we can find + demodulate a LIVE Phase-2 TDMA voice channel.
# Capture wideband covering BOTH the control channel (854.2875) and the voice band (851-854),
# decode the control channel to learn which voice frequency is granted (=active) right now, then
# DDC that channel, H-DQPSK demod (6000 sym/s) and search for the 40-bit P25P2 frame sync
# 0x575D57F7FF. Finding the sync = Phase-2 acquisition.
import os, sys, numpy as np
from scipy.signal import firwin, upfirdn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p25_core as P
import uhd
usrp=uhd.usrp.MultiUSRP("type=b200"); ch=0; usrp.set_rx_antenna("RX2",ch)
rate=6.0e6; gain=float(os.environ.get("P25_GAIN","32")); SECS=float(sys.argv[1]) if len(sys.argv)>1 else 30.0
cen=852.5e6; CTRL=854.28750e6
print("capturing %.0fs of %.1f MHz @ %.3f MHz (control+voice), gain %g ..."%(SECS,rate/1e6,cen/1e6,gain))
x=np.asarray(usrp.recv_num_samps(int(rate*SECS),cen,rate,[ch],gain)).reshape(-1).astype(np.complex64)
n=np.arange(len(x))
def ddc(freq, outrate, bw):
    dec=int(round(rate/outrate)); taps=firwin(1201, bw/(rate/2)).astype(np.float32)
    sh=np.exp(-2j*np.pi*(freq-cen)*n/rate).astype(np.complex64)
    return upfirdn(taps, x*sh, 1, dec), rate/dec

# ---- decode the control channel from the wideband capture -> grants (active voice freqs) ----
yc,fsc=ddc(CTRL, 48000.0, 12000.0)            # control to 48 kHz baseband (at DC)
res=P.process(yc, fsc, fc=CTRL)
grants=res["grants"]; vfreqs=[]
print("control: acq %.2f, %d frames, NID✓ %d, NAC 0x%s; %d grants"%(
    res["max_corr"],res["n_frames"],res["n_bch_valid"], ("%03X"%res["nac"]) if res["nac"] else "---", len(grants)))
seed=P.load_iden if hasattr(P,"load_iden") else None
iden=res["iden"]
try:
    import json; iden.update({int(k):tuple(v) for k,v in json.load(open(os.path.expanduser("~/p25_iden.json"))).items()})
except Exception: pass
for ig,cg,tg,src in grants:
    fr=P.chan_freq(iden,ig,cg)
    if fr and 850.0<fr<856.0:
        vfreqs.append((tg,fr*1e6)); print("  grant TG %-6d -> %.5f MHz"%(tg,fr))
if not vfreqs:
    print("no in-band voice grant captured this window (try again / longer capture)"); sys.exit(0)

# ---- demod the most-recently-granted active voice channel ----
# P25 dibit -> phase-change map (CQPSK/H-DQPSK): 00:+pi/4 01:+3pi/4 10:-pi/4 11:-3pi/4
_DPHI={0:np.pi/4,1:3*np.pi/4,2:-np.pi/4,3:-3*np.pi/4}
SYNC=[(0x575D57F7FF>>(2*(19-i)))&3 for i in range(20)]
_E=np.exp(1j*np.array([_DPHI[d] for d in SYNC]))         # expected sync phasor sequence (len 20)
def _rrc(beta,sps,span):
    n=np.arange(-span*sps/2,span*sps/2+1); x=n/sps; h=np.zeros_like(x)
    for i,v in enumerate(x):
        if abs(v)<1e-8: h[i]=1-beta+4*beta/np.pi
        elif beta>0 and abs(abs(v)-1/(4*beta))<1e-6:
            h[i]=(beta/np.sqrt(2))*((1+2/np.pi)*np.sin(np.pi/(4*beta))+(1-2/np.pi)*np.cos(np.pi/(4*beta)))
        else: h[i]=(np.sin(np.pi*v*(1-beta))+4*beta*v*np.cos(np.pi*v*(1+beta)))/(np.pi*v*(1-(4*beta*v)**2))
    return h/np.sqrt(np.sum(h**2))
_TARG=np.array([np.pi/4,3*np.pi/4,-np.pi/4,-3*np.pi/4])    # dibit -> dphi (index = dibit value)
def _slice(dphi):                                         # nearest pi/4-DQPSK transition -> dibit value
    return np.argmin(np.abs(((dphi[:,None]-_TARG[None,:]+np.pi)%(2*np.pi))-np.pi),axis=1).astype(np.uint8)
def demod(y, fs):                                          # -> (peak, ph, inv, sync positions, dphi, complex corr)
    sps=fs/6000.0; spsr=int(round(sps)); yf=np.convolve(y,_rrc(0.2,sps,8),"same")
    best=(0.0,0,1,None,None,None)
    for ph in range(spsr):
        sym=yf[ph::spsr]; d=sym[1:]*np.conj(sym[:-1])
        for inv in (1,-1):
            dd=d if inv>0 else np.conj(d); u=dd/(np.abs(dd)+1e-12)
            cc=np.convolve(u, np.conj(_E[::-1]), "valid")/len(_E)     # COMPLEX correlation
            mag=np.abs(cc)
            if len(mag) and np.max(mag)>best[0]:
                best=(float(np.max(mag)),ph,inv,np.where(mag>0.75)[0],np.angle(dd),cc)
    return best
# ISCH: 20-dibit -> 40-bit codeword, nearest map entry <=7 errors -> 0..127
ISCH_MAP={0x184229d461:0,0x18761451f6:1,0x181ae27e2f:2,0x182edffbb8:3,0x18df8a7510:4,0x18ebb7f087:5,0x188741df5e:6,0x18b37c5ac9:7,0x1146a44f13:8,0x117299ca84:9,0x111e6fe55d:10,0x112a5260ca:11,0x11db07ee62:12,0x11ef3a6bf5:13,0x1183cc442c:14,0x11b7f1c1bb:15,0x1a4a2e239e:16,0x1a7e13a609:17,0x1a12e589d0:18,0x1a26d80c47:19,0x1ad78d82ef:20,0x1ae3b00778:21,0x1a8f4628a1:22,0x1abb7bad36:23,0x134ea3b8ec:24,0x137a9e3d7b:25,0x13166812a2:26,0x1322559735:27,0x13d300199d:28,0x13e73d9c0a:29,0x138bcbb3d3:30,0x13bff63644:31,0x1442f705ef:32,0x1476ca8078:33,0x141a3cafa1:34,0x142e012a36:35,0x14df54a49e:36,0x14eb692109:37,0x14879f0ed0:38,0x14b3a28b47:39,0x1d467a9e9d:40,0x1d72471b0a:41,0x1d1eb134d3:42,0x1d2a8cb144:43,0x1ddbd93fec:44,0x1defe4ba7b:45,0x1d831295a2:46,0x1db72f1035:47,0x164af0f210:48,0x167ecd7787:49,0x16123b585e:50,0x162606ddc9:51,0x16d7535361:52,0x16e36ed6f6:53,0x168f98f92f:54,0x16bba57cb8:55,0x1f4e7d6962:56,0x1f7a40ecf5:57,0x1f16b6c32c:58,0x1f228b46bb:59,0x1fd3dec813:60,0x1fe7e34d84:61,0x1f8b15625d:62,0x1fbf28e7ca:63,0x084d62c339:64,0x08795f46ae:65,0x0815a96977:66,0x082194ece0:67,0x08d0c16248:68,0x08e4fce7df:69,0x08880ac806:70,0x08bc374d91:71,0x0149ef584b:72,0x017dd2dddc:73,0x011124f205:74,0x0125197792:75,0x01d44cf93a:76,0x01e0717cad:77,0x018c875374:78,0x01b8bad6e3:79,0x0a456534c6:80,0x0a7158b151:81,0x0a1dae9e88:82,0x0a29931b1f:83,0x0ad8c695b7:84,0x0aecfb1020:85,0x0a800d3ff9:86,0x0ab430ba6e:87,0x0341e8afb4:88,0x0375d52a23:89,0x03192305fa:90,0x032d1e806d:91,0x03dc4b0ec5:92,0x03e8768b52:93,0x038480a48b:94,0x03b0bd211c:95,0x044dbc12b7:96,0x0479819720:97,0x041577b8f9:98,0x04214a3d6e:99,0x04d01fb3c6:100,0x04e4223651:101,0x0488d41988:102,0x04bce99c1f:103,0x0d493189c5:104,0x0d7d0c0c52:105,0x0d11fa238b:106,0x0d25c7a61c:107,0x0dd49228b4:108,0x0de0afad23:109,0x0d8c5982fa:110,0x0db864076d:111,0x0645bbe548:112,0x06718660df:113,0x061d704f06:114,0x06294dca91:115,0x06d8184439:116,0x06ec25c1ae:117,0x0680d3ee77:118,0x06b4ee6be0:119,0x0f41367e3a:120,0x0f750bfbad:121,0x0f19fdd474:122,0x0f2dc051e3:123,0x0fdc95df4b:124,0x0fe8a85adc:125,0x0f845e7505:126,0x0fb063f092:127}
_IK=np.array(list(ISCH_MAP.keys()),dtype=np.uint64); _IV=np.array(list(ISCH_MAP.values()))
def isch_lookup(cw):
    if cw in ISCH_MAP: return ISCH_MAP[cw]
    hd=np.array([bin(int(cw^k)).count("1") for k in _IK]); j=int(np.argmin(hd))
    return int(_IV[j]) if hd[j]<=7 else -1
print()
best_ch=None
for tg,vf in vfreqs[::-1][:5]:
    yv,fsv=ddc(vf, 48000.0, 14000.0); env=np.abs(yv)
    snr=10*np.log10(np.percentile(env,95)**2/(np.percentile(env,20)**2+1e-20))
    peak,ph,inv,pk,dphi,cc=demod(yv,fsv); pk=pk if pk is not None else np.array([])
    sp=np.diff(pk); period=int(np.bincount(sp[(sp>50)&(sp<400)]).argmax()) if np.any((sp>50)&(sp<400)) else 0
    framed=abs(period-180)<=2
    print("TG %-6d @ %.5f MHz: span %.1f dB; corr %.2f, %d syncs, period %d%s"%(
        tg,vf/1e6,snr,peak,len(pk),period,"  ✅ FRAMED" if framed else ("  ✅ SYNC" if len(pk)>=2 else "")))
    if framed and best_ch is None: best_ch=(tg,vf,pk,dphi,cc)
if best_ch:
    tg,vf,pk,dphi,cc=best_ch
    # per-sync DEROTATE by the residual freq offset (= phase of the complex sync correlation),
    # then slice; ISCH = the 20 dibits right after the 20-dibit sync.
    rcs=[]
    for p in pk:
        if p+40>len(dphi): continue
        th=np.angle(cc[p])                                # constant phase-change offset for this burst
        dib=_slice(dphi[p:p+40]-th)
        cw=0
        for i in range(20): cw=(cw<<2)|int(dib[20+i])
        rcs.append(isch_lookup(np.uint64(cw)))
    valid=[r for r in rcs if r>=0]
    cv=[ (((r>>3)&3)*4 + ((r>>5)&3)) for r in valid]                  # checkval = loc*4 + chn (per op25)
    print("\nISCH decode on TG %d @ %.5f MHz: %d/%d syncs decoded a valid ISCH codeword (<=7 errs)"%(
        tg,vf/1e6,len(valid),len(rcs)))
    if cv:
        import collections
        print("  superframe positions (checkval) seen: %s"%dict(sorted(collections.Counter(cv).items())))
        ok=len(valid)>=0.5*len(rcs) and all(c<=11 for c in cv)
        print("  => %s"%("ISCH DECODED — TDMA superframe framing ✅✅" if ok else "partial ISCH (marginal / mapping)"))
print("\n(>=2 sync peaks>0.75 + 180-dibit period = framed; valid ISCH lookups = superframe tracking.)")
