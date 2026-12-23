/* Gram matrices and Cholesky factorizations in which EVERY operation is rounded to fp16 or bfloat16.
 *
 * fp16:     with -mavx512fp16 the hardware fused multiply-add is used. Otherwise the same result is computed
 *           with AVX2 and F16C: a*b is exact in fp32, the rounding error of a*b + s is obtained by TwoSum
 *           and used to round the sum to odd, and rounding this to fp16 then equals one single rounding
 *           (24 >= 11 + 2 digits). Gradual underflow is included. Without AVX2, 80-bit arithmetic is used.
 * bfloat16: an fp32 fused multiply-add whose result is rounded to bfloat16 (values are held in float).
 *
 * Needs an x86-64 compiler with _Float16 (GCC 12 or later). */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef _Float16 half;

/* s[j] = fl16(a * r[j] + s[j]) with a single rounding */
static inline void fma16_row(half a, const half *r, half *s, long w) {
    long j = 0;
#if defined(__AVX512FP16__)
    for (; j < w; j++) s[j] = __builtin_fmaf16(a, r[j], s[j]);
#else
#if defined(__AVX2__) && defined(__F16C__)
    const __m256 va = _mm256_set1_ps((float)a), zero = _mm256_setzero_ps();
    const __m256i one = _mm256_set1_epi32(1);
    for (; j + 8 <= w; j += 8) {
        __m256 p = _mm256_mul_ps(va, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r + j))));
        __m256 q = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(s + j)));
        __m256 t = _mm256_add_ps(p, q), bb = _mm256_sub_ps(t, p); /* TwoSum: p + q = t + e exactly */
        __m256 e = _mm256_add_ps(_mm256_sub_ps(p, _mm256_sub_ps(t, bb)), _mm256_sub_ps(q, bb));
        __m256i ti = _mm256_castps_si256(t);
        __m256i inexact = _mm256_castps_si256(_mm256_cmp_ps(e, zero, _CMP_NEQ_OQ));
        __m256i even = _mm256_cmpeq_epi32(_mm256_and_si256(ti, one), _mm256_setzero_si256());
        /* e and t of opposite sign: |t| is too large, step down by one unit; otherwise step up */
        __m256i step = _mm256_or_si256(_mm256_srai_epi32(_mm256_castps_si256(_mm256_xor_ps(e, t)), 31), one);
        ti = _mm256_add_epi32(ti, _mm256_and_si256(step, _mm256_and_si256(inexact, even)));
        _mm_storeu_si128((__m128i *)(s + j), _mm256_cvtps_ph(_mm256_castsi256_ps(ti), _MM_FROUND_TO_NEAREST_INT));
    }
#endif
    for (; j < w; j++) s[j] = (half)((long double)a * (long double)r[j] + (long double)s[j]);
#endif
}

/* round float to bfloat16, nearest, ties to even */
static inline float bf(float x) {
    uint32_t i;
    memcpy(&i, &x, 4);
    i = (i + 0x7fff + ((i >> 16) & 1)) & 0xffff0000u;
    memcpy(&x, &i, 4);
    return x;
}

int native_fp16(void) {
#ifdef __AVX512FP16__
    return 1;
#else
    return 0;
#endif
}

void round_b(float *x, long n) {
    for (long i = 0; i < n; i++) x[i] = bf(x[i]);
}

static inline void fma_b_row(float a, const float *r, float *s, long w) {
    for (long j = 0; j < w; j++) s[j] = bf(fmaf(a, r[j], s[j]));
}

#define TILE 512

/* G = A'A for a row-major m x n matrix. block > 0: rows are summed in blocks, then the block sums are
 * added one after another. block <= 0: one running total. */
#define GRAM(NAME, REAL, FMA_ROW, ROUND)                                                \
    void NAME(const REAL *A, REAL *G, long m, long n, long block) {                     \
        if (block <= 0) block = m;                                                      \
        _Pragma("omp parallel for schedule(dynamic,8)")                                 \
        for (long i = 0; i < n; i++) {                                                  \
            REAL s[TILE];                                                               \
            for (long t = 0; t < n; t += TILE) {                                        \
                long w = n - t < TILE ? n - t : TILE;                                   \
                REAL *g = G + i * n + t;                                                \
                memset(g, 0, w * sizeof(REAL));                                         \
                for (long k0 = 0; k0 < m; k0 += block) {                                \
                    long k1 = k0 + block < m ? k0 + block : m;                          \
                    memset(s, 0, sizeof s);                                             \
                    for (long k = k0; k < k1; k++) FMA_ROW(A[k * n + i], A + k * n + t, s, w); \
                    for (long j = 0; j < w; j++) g[j] = ROUND((float)g[j] + (float)s[j]);      \
                }                                                                       \
            }                                                                           \
        }                                                                               \
    }

GRAM(gram_h, half, fma16_row, (half))
GRAM(gram_b, float, fma_b_row, bf)

/* Upper Cholesky factor R'R = G in place, every operation rounded. Returns 0 or the failing pivot. */
long chol_h(half *G, long n) {
    for (long k = 0; k < n; k++) {
        half *rk = G + k * n;
        if (!(rk[k] > 0) || isinf((float)rk[k])) return k + 1;
        half d = (half)sqrtf((float)rk[k]);
        rk[k] = d;
        for (long j = k + 1; j < n; j++) rk[j] = rk[j] / d;
#pragma omp parallel for schedule(static) if (n - k > 256)
        for (long i = k + 1; i < n; i++) {
            fma16_row(-rk[i], rk + i, G + i * n + i, n - i);
        }
    }
    return 0;
}

long chol_b(float *G, long n) {
    for (long k = 0; k < n; k++) {
        float *rk = G + k * n;
        if (!(rk[k] > 0) || isinf(rk[k])) return k + 1;
        float d = bf(sqrtf(rk[k]));
        rk[k] = d;
        for (long j = k + 1; j < n; j++) rk[j] = bf(rk[j] / d);
#pragma omp parallel for schedule(static) if (n - k > 256)
        for (long i = k + 1; i < n; i++) {
            fma_b_row(-rk[i], rk + i, G + i * n + i, n - i);
        }
    }
    return 0;
}
