// p25_md380_native -- native x86 host for the GENUINE DVSI AMBE+2 decoder, no qemu.
//
// md380-emu runs the whole harness as an ARM static binary under qemu-arm-static. This does the same
// thing in-process: a native x86_64 program that uses libunicorn to emulate ONLY the ARM CPU while it
// executes the DVSI `ambe_decode_wav` routine inside the MD380 D002.032 firmware. Same firmware bytes,
// same core SRAM dump, same call convention -> bit-identical output to md380-emu, but as a self-contained
// native binary (drop-in for /tmp/p25vocode: `p25_md380_native in.amb out.raw [firmware.img core.img]`).
//
// The vocoder itself is proprietary ARM machine code; we cannot turn it into native C source. "Native"
// here means the HOST is native C -- the ARM instruction stream is still interpreted, by libunicorn
// in-process instead of by an external qemu process. Build:
//   gcc -O2 -o p25_md380_native p25_md380_native.c $(pkg-config --cflags --libs unicorn)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unicorn/unicorn.h>

// ---- D002.032 memory map (mirrors md380tools/emulator) ----
#define FW_BASE   0x0800C000UL
#define FW_LEN    0xF2C00UL                 // length of unwrapped/D002.032.img
#define SRAM_BASE 0x20000000UL              // d02032-core.img loads here (0x20000 bytes)
#define SRAM_LEN  0x20000UL
#define TCRAM_BASE 0x10000000UL
#define TCRAM_LEN  0x20000UL
#define STACK_BASE 0x70000000UL
#define STACK_LEN  0x100000UL
#define STACK_SP   0x70080000UL             // 8-byte aligned, room above and below
#define STOP_BASE  0xF0000000UL             // return-to sentinel (BX LR lands here -> emu stops)
#define STOP_LEN   0x1000UL

// ---- D002.032 symbol addresses (arm-linux-gnueabi-nm md380-emu) ----
#define FN_DECODE  0x08051249UL             // ambe_decode_wav (Thumb: bit0 set)
#define AMBE_IN    0x20011c8eUL             // 49 shorts (0/1), MSBit-first
#define OUT0       0x20011aa8UL             // 80 shorts
#define OUT1       0x20011b48UL             // 80 shorts
#define MYSTERY    0x20011224UL             // opaque state struct ptr passed as arg7

static uc_engine *uc;
static int trace = 0;

static void code_hook(uc_engine *u, uint64_t addr, uint32_t size, void *ud) {
    if (trace) {
        uint8_t buf[4] = {0}; uc_mem_read(u, addr, buf, size < 4 ? size : 4);
        fprintf(stderr, "  %08llx (%u): %02x%02x\n", (unsigned long long)addr, size, buf[1], buf[0]);
    }
}

static uint8_t *slurp(const char *path, size_t want, size_t *got) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *buf = calloc(1, want > (size_t)sz ? want : (size_t)sz);
    if (fread(buf, 1, sz, f) != (size_t)sz) { fprintf(stderr, "short read %s\n", path); exit(1); }
    fclose(f); if (got) *got = sz; return buf;
}

static void map(uint64_t base, uint64_t len, uint32_t perms) {
    uint64_t a = base & ~0xFFFUL, end = (base + len + 0xFFF) & ~0xFFFUL;
    uc_err e = uc_mem_map(uc, a, end - a, perms);
    if (e) { fprintf(stderr, "uc_mem_map %lx: %s\n", (unsigned long)base, uc_strerror(e)); exit(1); }
}

// Run one ambe_decode_wav(out, 80, AMBE_IN, 0, 0, half, &MYSTERY); read 80 shorts from `out`.
static void decode_half(uint64_t out_addr, uint32_t half, int16_t *dst) {
    uint32_t cpsr = 0x30; uc_reg_write(uc, UC_ARM_REG_CPSR, &cpsr);  // user mode + Thumb BEFORE setting SP (banked)
    uint32_t r0 = (uint32_t)out_addr, r1 = 80, r2 = AMBE_IN, r3 = 0;
    uc_reg_write(uc, UC_ARM_REG_R0, &r0);
    uc_reg_write(uc, UC_ARM_REG_R1, &r1);
    uc_reg_write(uc, UC_ARM_REG_R2, &r2);
    uc_reg_write(uc, UC_ARM_REG_R3, &r3);
    uint32_t sp = STACK_SP;
    uint32_t st0 = 0, st1 = half, st2 = MYSTERY;            // stacked args 5,6,7
    uc_mem_write(uc, sp + 0, &st0, 4);
    uc_mem_write(uc, sp + 4, &st1, 4);
    uc_mem_write(uc, sp + 8, &st2, 4);
    uc_reg_write(uc, UC_ARM_REG_SP, &sp);
    uint32_t lr = STOP_BASE | 1;                            // return (Thumb) -> sentinel
    uc_reg_write(uc, UC_ARM_REG_LR, &lr);
    uc_err e = uc_emu_start(uc, FN_DECODE | 1UL, STOP_BASE, 0, 50000000);  // odd addr -> Thumb entry
    if (e) {
        uint32_t pc = 0; uc_reg_read(uc, UC_ARM_REG_PC, &pc);
        fprintf(stderr, "uc_emu_start err @pc=%08x: %s\n", pc, uc_strerror(e)); exit(1);
    }
    uc_mem_read(uc, out_addr, dst, 80 * sizeof(int16_t));
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s in.amb out.raw [firmware.img core.img]\n", argv[0]); return 1; }
    trace = getenv("P25_TRACE") ? 1 : 0;
    const char *fw  = argc > 3 ? argv[3] : "/home/swannman/md380tools/firmware/unwrapped/D002.032.img";
    const char *core= argc > 4 ? argv[4] : "/home/swannman/md380tools/cores/d02032-core.img";

    uc_err e = uc_open(UC_ARCH_ARM, UC_MODE_THUMB, &uc);
    if (e) { fprintf(stderr, "uc_open: %s\n", uc_strerror(e)); return 1; }
    uc_ctl_set_cpu_model(uc, UC_CPU_ARM_CORTEX_A15);         // ARMv7-A: Thumb-2 + DSP
    uint32_t cpacr = 0x00F00000; uc_reg_write(uc, UC_ARM_REG_C1_C0_2, &cpacr); // cp10/cp11 full access
    uint32_t fpexc = 0x40000000; uc_reg_write(uc, UC_ARM_REG_FPEXC, &fpexc);   // VFP enable
    if (getenv("P25_TRACE")) { uc_hook hh; uc_hook_add(uc, &hh, UC_HOOK_CODE, (void*)code_hook, NULL, 1, 0); }
    map(FW_BASE, FW_LEN, UC_PROT_ALL);
    map(SRAM_BASE, SRAM_LEN, UC_PROT_READ | UC_PROT_WRITE);
    map(TCRAM_BASE, TCRAM_LEN, UC_PROT_READ | UC_PROT_WRITE);
    map(STACK_BASE, STACK_LEN, UC_PROT_READ | UC_PROT_WRITE);
    map(STOP_BASE, STOP_LEN, UC_PROT_READ | UC_PROT_EXEC);

    size_t got;
    uint8_t *fwbuf = slurp(fw, FW_LEN, &got);   uc_mem_write(uc, FW_BASE, fwbuf, got);
    uint8_t *cbuf  = slurp(core, SRAM_LEN, &got); uc_mem_write(uc, SRAM_BASE, cbuf, got);

    FILE *fi = fopen(argv[1], "rb"), *fo = fopen(argv[2], "wb");
    if (!fi || !fo) { fprintf(stderr, "I/O open failed\n"); return 1; }
    uint8_t hdr[4]; if (fread(hdr, 1, 4, fi) != 4) { fprintf(stderr, "no header\n"); return 1; }

    uint8_t packed[8]; long frames = 0;
    while (fread(packed, 1, 8, fi) == 8) {
        frames++;
        int16_t bits[49];                                   // unpack 49 bits -> shorts, MSBit-first
        int k = 0;
        for (int i = 1; i < 7; i++) for (int j = 0; j < 8; j++) bits[k++] = (packed[i] >> (7 - j)) & 1;
        bits[k++] = packed[7] & 1;
        uc_mem_write(uc, AMBE_IN, bits, sizeof(bits));
        int16_t h0[80], h1[80];
        decode_half(OUT0, 0, h0);
        decode_half(OUT1, 1, h1);
        fwrite(h0, sizeof(int16_t), 80, fo);
        fwrite(h1, sizeof(int16_t), 80, fo);
    }
    fclose(fi); fclose(fo); uc_close(uc);
    fprintf(stderr, "p25_md380_native: %ld frames (%.1fs) -> %s\n", frames, frames * 0.02, argv[2]);
    return 0;
}
