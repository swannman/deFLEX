// jMBE A/B/C harness: read the 72-bit-per-frame stream produced by p25_vocoder_abc.write_jmbe_bits
// (uint32 LE frame count, then 72 bytes of 0/1 per frame), synthesize each AMBE+2 frame via DSheirer's
// jMBE "AMBE 3600 x 2450" codec, and write 8 kHz signed-16 LE PCM. jMBE does its own Golay24/23 FEC.
import jmbe.codec.ambe.AMBEAudioCodec;
import java.io.*;

public class JmbeBench {
    public static void main(String[] a) throws Exception {
        DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(a[0])));
        DataOutputStream out = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(a[1])));
        int n = Integer.reverseBytes(in.readInt());           // LE count
        AMBEAudioCodec codec = new AMBEAudioCodec();
        int total = 0;
        for (int f = 0; f < n; f++) {
            byte[] bits = new byte[72];
            in.readFully(bits);
            byte[] frame = new byte[9];                        // 72 bits, MSB-first per byte
            for (int i = 0; i < 72; i++)
                if (bits[i] != 0) frame[i / 8] |= (1 << (7 - (i % 8)));
            float[] audio = codec.getAudio(frame);
            for (float s : audio) {
                int v = Math.round(s * 32767f);
                if (v > 32767) v = 32767; if (v < -32768) v = -32768;
                out.writeByte(v & 0xFF); out.writeByte((v >> 8) & 0xFF);   // LE int16
                total++;
            }
        }
        out.close();
        System.err.println("jMBE: " + n + " frames -> " + total + " samples (" + (total / 8000.0) + "s)");
    }
}
