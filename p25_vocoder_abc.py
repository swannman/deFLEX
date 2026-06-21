#!/usr/bin/env python3
# A/B/C vocoder bench: take ONE decoded P25-P2 call (the descrambled 36-dibit AMBE+2 subframe stream
# that emit_baseband_div already produces) and render it through three synthesizers from the SAME bits:
#   A = mbelib uvq3            (our live /tmp/p25vocode -- the open-source ceiling, "underwater")
#   B = jMBE   (DSheirer)      (better OSS AMBE+2; takes the 72-bit on-air frame, does its own Golay FEC)
#   C = md380-emu              (GENUINE DVSI firmware, ARM-emulated; takes the 49-bit post-FEC codeword)
#
# The hard P25 work (demod the B210 clone, track the superframe, descramble) is already done upstream;
# this only re-packs the per-frame bits into each vocoder's expected input and runs it. The 49-bit
# packing order for md380-emu (DVSI) is resolved EMPIRICALLY against the mbelib reference (correlate
# output speech envelopes), since op25/mbelib never materialize an ambe_d[49] vector to copy.
import os, sys, json, struct, subprocess, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p25p2_voice as V, p25p2_audio as A

HERE=os.path.dirname(os.path.abspath(__file__))
VOCODE="/tmp/p25vocode"
JMBE_JAR=os.path.expanduser("~/jmbe/codec/build/libs/jmbe-1.0.9.jar")
JMBE_API=os.path.expanduser("~/jmbe/api/build/libs/jmbe-api-1.0.9.jar")
MD380=os.path.expanduser("~/md380tools/emulator/md380-emu")

def load_subframes(binpath):
    """emit_baseband_div .bin -> list of 36-dibit subframes (int 0..3). Silence frames are all-zero."""
    with open(binpath,"rb") as f:
        n=struct.unpack("<I",f.read(4))[0]
        return [list(f.read(36)) for _ in range(n)]

def bits72(sf):
    out=[]
    for d in sf: out += [(d>>1)&1, d&1]   # dibit -> MSB,LSB (op25 vf order)
    return out                              # 72 bits

def bits49(sf, order="u0u1u2u3"):
    """post-FEC 49-bit codeword from process_vcw U[4]=(u0:12,u1:12,u2:11,u3:14)."""
    (u0,u1,u2,u3),_ = V.process_vcw(sf)
    def b(v,n): return [(v>>(n-1-i))&1 for i in range(n)]   # MSB-first
    parts={"u0":b(u0,12),"u1":b(u1,12),"u2":b(u2,11),"u3":b(u3,14)}
    seq=[]
    for tok in (order[i:i+2] for i in range(0,len(order),2)): seq+=parts[tok]
    return seq  # 49 bits

def write_md380_amb(subframes, path, order="u0u1u2u3"):
    """md380-emu .amb: 4-byte '.amb' header, then 8-byte frames: [status=0][6 bytes=48 bits MSB-first][byte7 bit0=49th]."""
    with open(path,"wb") as f:
        f.write(b".amb")
        for sf in subframes:
            bb=bits49(sf,order); fr=bytearray(8)
            for i in range(6):
                byte=0
                for j in range(8): byte=(byte<<1)|bb[i*8+j]
                fr[1+i]=byte
            fr[7]=bb[48]&1
            f.write(bytes(fr))

def subframes_to_amb(sfbin, ambpath, order="u0u1u2u3"):
    """Read emit_baseband_div's 36-dibit .bin -> md380 .amb (49-bit/frame). Returns the list of
    silence-fill frame indices (all-zero dibit frames) so the caller can zero their PCM windows --
    md380-emu has no ER-gate, so a faded-burst fill would otherwise synthesize noise, not silence."""
    subs=load_subframes(sfbin); sil=[i for i,s in enumerate(subs) if not any(s)]
    write_md380_amb(subs,ambpath,order)
    return sil

def write_jmbe_bits(subframes, path):
    """flat file: one byte per bit (0/1), 72 bits per frame, frame-count header (uint32 LE)."""
    with open(path,"wb") as f:
        f.write(struct.pack("<I",len(subframes)))
        for sf in subframes: f.write(bytes(bits72(sf)))

def run_mbelib(binpath, rawout):
    subprocess.run([VOCODE,binpath,rawout,"3"],stderr=subprocess.DEVNULL,timeout=180)
    return np.fromfile(rawout,np.int16)

def run_md380(ambpath, rawout):
    subprocess.run(["qemu-arm-static",MD380,"-d","-i",ambpath,"-o",rawout],
                   stderr=subprocess.DEVNULL,timeout=600)
    return np.fromfile(rawout,np.int16)

import glob as _glob
def _jmbe_cp():
    g=os.path.expanduser("~/.gradle/caches/modules-2/files-2.1")
    deps=[]
    for pat in ("**/slf4j-api-1.7.25.jar","**/slf4j-simple-1.7.25.jar","**/JTransforms-3.1.jar","**/JLargeArrays-1.6.jar","**/commons-math3-*.jar"):
        deps+=_glob.glob(os.path.join(g,pat),recursive=True)
    return ":".join([JMBE_JAR,JMBE_API]+deps+[HERE])
def run_jmbe(bitspath, rawout):
    cp=_jmbe_cp()
    subprocess.run(["java","-cp",cp,"JmbeBench",bitspath,rawout],cwd=HERE,
                   stderr=subprocess.DEVNULL,timeout=180)
    return np.fromfile(rawout,np.int16)

def write_wav(path, pcm8k):
    from scipy.io import wavfile; from scipy.signal import resample_poly
    x=resample_poly(pcm8k.astype(np.float32),2,1); x=np.clip(x/max(1,np.abs(x).max())*0.95,-1,1)
    wavfile.write(path,16000,(x*32767).astype(np.int16))

def envcorr(a,b):
    """coarse intelligibility check: correlate short-time energy envelopes (8kHz, 20ms hops)."""
    n=min(len(a),len(b)); a=a[:n].astype(np.float64); b=b[:n].astype(np.float64)
    if n<320: return 0.0
    h=160; ea=np.array([np.abs(a[i:i+h]).mean() for i in range(0,n-h,h)])
    eb=np.array([np.abs(b[i:i+h]).mean() for i in range(0,n-h,h)])
    if ea.std()<1e-6 or eb.std()<1e-6: return 0.0
    return float(np.corrcoef(ea,eb)[0,1])

if __name__=="__main__":
    V.SCR=V.load_scramble(os.path.join(HERE,"p25_scramble_3A5.txt"))
    npz=sys.argv[1] if len(sys.argv)>1 else os.path.expanduser("~/p25_best_call.npz")
    d=np.load(npz,allow_pickle=True)
    sfbin="/tmp/abc_sf.bin"
    nsub,dq=A.emit_baseband_div(d["ch0"], d["ch1"], sfbin)
    subs=load_subframes(sfbin)
    print("decoded %d subframes (%.1fs); dq=%s"%(len(subs),len(subs)*0.02,dq))
    # A: mbelib reference
    a_raw=run_mbelib(sfbin,"/tmp/abc_A.raw")
    print("A mbelib: %d samples (%.1fs)"%(len(a_raw),len(a_raw)/8000))
    # C: md380-emu -- find the 49-bit order that best matches the mbelib envelope
    best=None
    for order in ("u0u1u2u3","u3u2u1u0","u0u1u3u2","u1u0u2u3"):
        amb="/tmp/abc_C_%s.amb"%order; write_md380_amb(subs,amb,order)
        c_raw=run_md380(amb,"/tmp/abc_C_%s.raw"%order)
        cc=envcorr(a_raw,c_raw)
        print("C md380 order=%s: %d samples corr=%.3f"%(order,len(c_raw),cc))
        if best is None or cc>best[1]: best=(order,cc)
    print("BEST md380 order=%s corr=%.3f"%best)
    # B: jMBE (72-bit on-air frame -> own FEC)
    write_jmbe_bits(subs,"/tmp/abc_B.bits")
    b_raw=run_jmbe("/tmp/abc_B.bits","/tmp/abc_B.raw")
    print("B jMBE: %d samples corr=%.3f"%(len(b_raw),envcorr(a_raw,b_raw)))
    # final WAVs (16 kHz) for listening
    write_md380_amb(subs,"/tmp/abc_C.amb",best[0]); c_raw=run_md380("/tmp/abc_C.amb","/tmp/abc_C.raw")
    out=os.path.expanduser("~/p25_vocoder_abc"); os.makedirs(out,exist_ok=True)
    write_wav(out+"/A_mbelib_uvq3.wav",a_raw)
    write_wav(out+"/B_jmbe.wav",b_raw)
    write_wav(out+"/C_md380emu_dvsi.wav",c_raw)
    print("WROTE %s/{A_mbelib_uvq3,B_jmbe,C_md380emu_dvsi}.wav"%out)
