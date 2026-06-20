// Standalone P25 Phase-2 AMBE+2 vocoder harness (runs on p340 against op25's prebuilt objects).
// flexdec does the hard part op25 cannot -- acquire/demod the B210 clone, track the superframe,
// and descramble each voice subframe (p25p2_audio.py emits a stream of 36-dibit AMBE subframes).
// This harness runs op25's process_vcw (Golay/m1 FEC) + mbelib AMBE+2 synthesis with the
// TIA-102.BABA error-rate gate (ER<=0.096) and frame-repeat, writing int16 8 kHz mono PCM.
// The patent-encumbered AMBE+2 codec is the one reuse point; everything upstream is from scratch.
//
// Build on p340:
//   LIB=~/op25/op25/gr-op25_repeater/lib
//   OBJ=~/op25/build/op25/gr-op25_repeater/lib/CMakeFiles/gnuradio-op25_repeater.dir
//   g++ -O2 -I$LIB -o /tmp/p25vocode p25p2_vocode.cc \
//     $OBJ/p25p2_vf.cc.o $OBJ/mbelib.c.o $OBJ/software_imbe_decoder.cc.o \
//     $OBJ/imbe_decoder.cc.o $OBJ/ambe.c.o $OBJ/golay2087.cc.o $OBJ/rs.cc.o \
//     ~/op25/build/op25/gr-op25_repeater/lib/imbe_vocoder/libimbe_vocoder.a -lm
//   /tmp/p25vocode subframes.bin out.raw [ER_threshold]
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include "p25p2_vf.h"
#include "software_imbe_decoder.h"
#include "mbelib.h"
#include "ambe.h"
int main(int argc,char**argv){
  double ERthr = (argc>3) ? atof(argv[3]) : 0.096;
  FILE*fi=fopen(argv[1],"rb"); FILE*fo=fopen(argv[2],"wb");
  uint32_t n=0; if(fread(&n,4,1,fi)!=1) return 1;
  p25p2_vf vf; software_imbe_decoder dec;
  mbe_parms cur,prev,enh; mbe_errs errs;
  mbe_initMbeParms(&cur,&prev,&enh);
  int mbe_err_cnt=0; long emitted=0,muted=0;
  for(uint32_t i=0;i<n;i++){
    uint8_t dib[36]; if(fread(dib,1,36,fi)!=36) break;
    int b[9],U[4]; vf.process_vcw(&errs,dib,b,U);
    int rc=mbe_dequantizeAmbe2250Parms(&cur,&prev,&errs,b);
    if(rc!=0){ if(++mbe_err_cnt<4){ mbe_useLastMbeParms(&cur,&prev); rc=0; } } else mbe_err_cnt=0;
    audio_samples*s=0;
    if(rc==0 && errs.ER<=ERthr){
      int K=12; if(cur.L<=36) K=int((cur.L+2.0f)/3.0f);
      dec.decode_tap(cur.L,K,cur.w0,&cur.Vl[1],&cur.Ml[1]); s=dec.audio(); emitted++;
    } else muted++;
    for(int k=0;k<160;k++){ int16_t v=0; if(s&&!s->empty()){ v=(int16_t)s->front(); s->pop_front(); } fwrite(&v,2,1,fo); }
    mbe_moveMbeParms(&cur,&prev); mbe_moveMbeParms(&cur,&enh);
  }
  fprintf(stderr,"vocoded %u subframes: %ld synth, %ld muted (ER<=%.3f), %.1fs PCM\n",n,emitted,muted,ERthr,n*0.02);
  return 0;
}
