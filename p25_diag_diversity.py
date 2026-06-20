#!/usr/bin/env python3
# Is spatial diversity actually buying anything on the B210's 2 RX channels?
# Measures: (1) cross-channel time lag (should be 0 - shared sample clock), (2) complex coherence
# |<y0,y1>|/sqrt(P0 P1) (high => correlated antennas => little diversity gain), and (3) the decode
# metric (frame-sync correlation + #syncs) for ch0, ch1, and the MRC combine. If combine doesn't
# beat the better single channel, the antennas are too correlated (move them apart / cross-polarize)
# or the error is common-mode simulcast ISI, not independent fading.
import numpy as np
from scipy.signal import firwin, lfilter, correlate
import uhd, os
usrp=uhd.usrp.MultiUSRP("type=b200")
rate=2.4e6; gain=float(os.environ.get("P25_GAIN","22")); SECS=6.0
fc=854.28750e6; shift=0.30e6; cen=fc-shift; ANT2=os.environ.get("P25_ANT2","RX2")
usrp.set_rx_antenna("RX2",0); usrp.set_rx_gain(gain,0)
usrp.set_rx_antenna(ANT2,1); usrp.set_rx_gain(gain,1)
d=np.asarray(usrp.recv_num_samps(int(rate*SECS),cen,rate,[0,1],gain))
t=np.arange(d.shape[1])/rate; dr=np.exp(-2j*np.pi*shift*t)
y0=d[0]*dr; y1=d[1]*dr

# time lag between channels
seg=slice(0,200000)
xc=correlate(y1[seg], y0[seg], mode="same"); lag=np.argmax(np.abs(xc))-len(y0[seg])//2
coh=abs(np.vdot(y0,y1))/np.sqrt(abs(np.vdot(y0,y0)*np.vdot(y1,y1)))
p0=np.mean(np.abs(y0)**2); p1=np.mean(np.abs(y1)**2)
print("ch0/ch1 powers: %.2e / %.2e  (ratio %.1f dB)"%(p0,p1,10*np.log10(p1/p0)))
print("cross-channel lag: %d samples (want 0)   complex coherence |rho|=%.3f"%(lag,coh))
print("  -> |rho| near 1 = highly correlated antennas (little diversity); lower = independent fades")

SYNC=np.array([3,3,3,3,3,-3,3,3,-3,-3,3,3,-3,-3,-3,-3,3,-3,3,-3,-3,-3,-3,-3],float)
def mrc(y0,y1,win=4800):
    y=np.empty_like(y0)
    for i in range(0,len(y0),win):
        a=y0[i:i+win]; b=y1[i:i+win]; h=np.vdot(a,b)/(np.vdot(a,a)+1e-12); y[i:i+win]=a+np.conj(h)*b
    return y
def syncmetric(y):
    taps=firwin(801,7000/(rate/2)); y=lfilter(taps,1,y); y=y[::50]; fs=rate/50; sps=fs/4800.0
    disc=np.angle(y[1:]*np.conj(y[:-1]))*fs/(2*np.pi)
    disc=disc-np.median(disc[np.abs(disc)<4000])
    box=2001; disc=disc-np.convolve(disc,np.ones(box)/box,"same")
    spsr=int(round(sps)); up=np.zeros(len(SYNC)*spsr); up[::spsr]=SYNC*600.0
    mf=firwin(81,0.2); tpl=np.convolve(up,mf,"same"); tpl=tpl-tpl.mean(); L=len(tpl)
    num=np.convolve(disc,tpl[::-1],"valid"); eng=np.sqrt(np.convolve(disc*disc,np.ones(L),"valid"))
    xc=np.abs(num)/(np.linalg.norm(tpl)*eng+1e-9)
    return np.max(xc), int(np.sum(xc>0.6))
for name,y in [("ch0",y0),("ch1",y1),("MRC combine",mrc(y0,y1))]:
    mx,n=syncmetric(y); print("  %-12s sync corr max %.3f, syncs>0.6 = %d"%(name,mx,n))
print("\nverdict: MRC helps only if 'MRC combine' beats the best single channel above.")
