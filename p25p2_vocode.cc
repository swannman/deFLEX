// P25 Phase-2 AMBE+2 voice synthesis: reads emit_baseband's 36-dibit subframe stream -> op25
// p25p2_vf.process_vcw (AMBE FEC) -> mbe_dequantizeAmbe2250Parms -> mbelib mbe_synthesizeSpeech
// (uvquality=3) -> 8 kHz PCM. ER-gate mutes frames with errs.ER>0.096.
//
// Synthesizer choice (validated by A/B 2026-06-21): mbelib mbe_synthesizeSpeech @ uvquality=3 beats
// op25's software_imbe_decoder.decode_tap (less "underwater"); uvq3 smoother than uvq64. This is the
// open-source ceiling -- genuine DVSI AMBE+2 quality needs a hardware dongle (ThumbDV/DV3000).
//
// Build (-> /tmp/p25vocode, what p25_live_proc.py VOCODE invokes; /tmp is ephemeral so rebuild on boot):
//   LIB=~/op25/op25/gr-op25_repeater/lib
//   OBJ=$(dirname $(find ~/op25/build -name mbelib.c.o | head -1))
//   g++ -O2 -I$LIB -o /tmp/p25vocode p25p2_vocode.cc \
//     $OBJ/p25p2_vf.cc.o $OBJ/mbelib.c.o $OBJ/ambe.c.o $OBJ/golay2087.cc.o $OBJ/rs.cc.o -lm
#include <cstdint>
#include "p25p2_vf.h"
#include "mbelib.h"
#include "ambe.h"
int main(int argc,char**argv){
  int uvq=3; if(argc>3){int u=atoi(argv[3]); if(u>=1&&u<=64) uvq=u;}
  FILE*fi=fopen(argv[1],"rb"); FILE*fo=fopen(argv[2],"wb");
  uint32_t n=0; if(fread(&n,4,1,fi)!=1) return 1;
  p25p2_vf vf; mbe_parms cur,prev,enh; mbe_errs errs; mbe_initMbeParms(&cur,&prev,&enh);
  int ecnt=0; long emit=0,mute=0; short out[160];
  for(uint32_t i=0;i<n;i++){
    uint8_t dib[36]; if(fread(dib,1,36,fi)!=36) break;
    int b[9],U[4]; vf.process_vcw(&errs,dib,b,U);
    int rc=mbe_dequantizeAmbe2250Parms(&cur,&prev,&errs,b);
    if(rc!=0){ if(++ecnt<4){ mbe_useLastMbeParms(&cur,&prev); rc=0; } } else ecnt=0;
    if(rc==0 && errs.ER<=0.096){ mbe_synthesizeSpeech(out,&cur,&prev,uvq); emit++; }
    else { mbe_synthesizeSilence(out); mute++; }
    fwrite(out,2,160,fo);
    mbe_moveMbeParms(&cur,&prev);
  }
  fprintf(stderr,"mbelib-synth (uvq=%d): %u subs, %ld synth %ld mute\n",uvq,n,emit,mute);
  return 0;
}
