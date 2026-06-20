// AMBE+2 vocoder round-trip: clean PCM (8 kHz int16) -> op25 AMBE encode (imbe_vocoder speech
// analysis + halfrate 49-bit quantization) -> decode_49bit -> b[9] -> mbe_dequantizeAmbe2250Parms
// -> mbe_synthesizeSpeech -> vocoded PCM. Passing a clean speech corpus through this imprints the
// EXACT AMBE+2 artifacts our live P25 decoder produces -> matched audio for training data.
//
// KEY FINDING (validated): clean vocoded speech transcribes near-perfectly with Whisper-medium --
// the codec is NOT the transcription killer. The killer is frame DROPOUTS (op25's repeat-last-<=3-
// then-mute on ER-gate failures), which the dataset generator injects on top of this round-trip and
// which reproduce our live garbling signature. So a vocoder-aware fine-tune should target erasure
// robustness, not codec robustness.
//
// Build on p340:
//   LIB=~/op25/op25/gr-op25_repeater/lib
//   OBJ=~/op25/build/op25/gr-op25_repeater/lib/CMakeFiles/gnuradio-op25_repeater.dir
//   g++ -O2 -I$LIB -o /tmp/p25_ambe_rt p25_ambe_rt.cc \
//     $OBJ/ambe_encoder.cc.o $OBJ/p25p2_vf.cc.o $OBJ/mbelib.c.o $OBJ/ambe.c.o \
//     $OBJ/software_imbe_decoder.cc.o $OBJ/imbe_decoder.cc.o $OBJ/golay2087.cc.o $OBJ/rs.cc.o \
//     ~/op25/build/op25/gr-op25_repeater/lib/imbe_vocoder/libimbe_vocoder.a -lm
//   /tmp/p25_ambe_rt in.s16 out.s16 [gain]
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cassert>
#include "mbelib.h"
#include "imbe_vocoder/imbe_vocoder.h"
#include "p25p2_vf.h"
#include "ambe_encoder.h"
#include "ambe.h"
#include "ysf_const.h"
int main(int argc,char**argv){
  FILE*fi=fopen(argv[1],"rb"),*fo=fopen(argv[2],"wb");
  if(!fi||!fo){fprintf(stderr,"open fail\n");return 1;}
  ambe_encoder enc; enc.set_49bit_mode();
  if(argc>3) enc.set_gain_adjust(atof(argv[3]));
  mbe_parms cur,prev,enh; mbe_errs errs; mbe_initMbeParms(&cur,&prev,&enh);
  int16_t in[160],out[160]; uint8_t cw[49]; int b[9]; long nf=0;
  while(fread(in,2,160,fi)==160){
    enc.encode(in,cw);
    decode_49bit(b,cw);
    mbe_dequantizeAmbe2250Parms(&cur,&prev,&errs,b);
    mbe_synthesizeSpeech(out,&cur,&prev,3);
    mbe_moveMbeParms(&cur,&prev);
    fwrite(out,2,160,fo); nf++;
  }
  fprintf(stderr,"round-tripped %ld frames (%.1fs)\n",nf,nf*0.02);
  return 0;
}
