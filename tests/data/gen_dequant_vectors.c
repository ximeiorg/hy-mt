/* Reference dequantisation harness: Q6_K (ggml type 14) and Q2_0C (type 40).
 *
 * Regenerate `dequant_vectors.txt` (used by src/gguf/dequant.rs tests) with
 *
 *     gcc -O1 -o gen_dequant_vectors gen_dequant_vectors.c
 *     ./gen_dequant_vectors > dequant_vectors.txt
 *
 * Extracted from llama.cpp ggml-quants.c (Q6_K) and PR #19357 (Q2_0C).
 * Prints, for each synthetic block, the block bytes as hex and all dequantised
 * values with %.9g so the Rust port can be checked. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) { f = sign; }
        else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

#define QK_K 256
typedef struct { uint8_t ql[QK_K/2]; uint8_t qh[QK_K/4]; int8_t scales[QK_K/16]; uint16_t d; } block_q6_K;

#define QKQ2_0C 512
typedef struct { uint16_t d; uint8_t qs[QKQ2_0C/4]; } block_q2_0c;

static void dequantize_row_q6_K(const block_q6_K * x, float * y) {
    const float d = fp16_to_fp32(x->d);
    const uint8_t * ql = x->ql;
    const uint8_t * qh = x->qh;
    const int8_t  * sc = x->scales;
    for (int n = 0; n < QK_K; n += 128) {
        for (int l = 0; l < 32; ++l) {
            int is = l/16;
            const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t)((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l +  0] = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        y  += 128; ql += 64; qh += 32; sc += 8;
    }
}

static const int32_t q2_0c_map[4] = { -3, -1, 1, 3 };

static void dequantize_row_q2_0c(const block_q2_0c * x, float * y) {
    const float d = fp16_to_fp32(x->d);
    for (size_t j = 0; j < QKQ2_0C; j += 4) {
        const uint8_t b = x->qs[j/4];
        y[j + 0] = (float)q2_0c_map[(b >> 0) & 3] * d;
        y[j + 1] = (float)q2_0c_map[(b >> 2) & 3] * d;
        y[j + 2] = (float)q2_0c_map[(b >> 4) & 3] * d;
        y[j + 3] = (float)q2_0c_map[(b >> 6) & 3] * d;
    }
}

static uint32_t rng_state = 0x12345678u;
static uint32_t rng(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static void print_block(const uint8_t * b, size_t n) {
    for (size_t i = 0; i < n; ++i) printf("%02x", b[i]);
}

int main(void) {
    /* Q6_K: 3 blocks. Force a non-trivial half scale by patching d. */
    for (int k = 0; k < 3; ++k) {
        block_q6_K blk;
        for (size_t i = 0; i < sizeof(blk); ++i) ((uint8_t*)&blk)[i] = (uint8_t)rng();
        blk.d = (uint16_t)(0x2000u | (rng() & 0x0FFFu)); /* finite fp16 */
        float y[QK_K];
        dequantize_row_q6_K(&blk, y);
        printf("Q6K ");
        print_block((const uint8_t*)&blk, sizeof(blk));
        printf(" |");
        for (int i = 0; i < QK_K; ++i) printf(" %.9g", y[i]);
        printf("\n");
    }
    /* Q2_0C: 3 blocks. */
    for (int k = 0; k < 3; ++k) {
        block_q2_0c blk;
        for (size_t i = 0; i < sizeof(blk); ++i) ((uint8_t*)&blk)[i] = (uint8_t)rng();
        blk.d = (uint16_t)(0x2400u | (rng() & 0x03FFu));
        float y[QKQ2_0C];
        dequantize_row_q2_0c(&blk, y);
        printf("Q2C ");
        print_block((const uint8_t*)&blk, sizeof(blk));
        printf(" |");
        for (int i = 0; i < QKQ2_0C; ++i) printf(" %.9g", y[i]);
        printf("\n");
    }
    return 0;
}
