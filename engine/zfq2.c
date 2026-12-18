// zfq2.c - Qwen3 inference engine for zfq files (.zq2): entropy-coded int4 codes decoded on the fly.
// Tiers: zd = keep Huffman-coded weights (mmap, low RAM, can stream from SSD) and decode every token
//        i4 = unpack once to 4-bit nibbles in RAM (same codes, bit-identical math)
// Decoder: length-limited canonical Huffman, 12-bit multi-symbol table, 8 rows decoded interleaved,
//          64-bit bit buffer refilled once per 4 lookups. Matvec: int8 codes x int8 activations (per-32 scales), AVX2.
// build: gcc -O3 -march=native -fopenmp -o zfq2 zfq2.c -lm      (laptop: -march=znver2 or native)
// usage: zfq2 model.zq2 [--dequant out.f16] [-t threads] [--tier zd|i4|auto|stream] [--ram-mb N] [--bench pp,tg,reps] [--ppl tokens.bin ctx [--ref ref.zq2]] [--gen tokens.bin n]
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <immintrin.h>
#include <omp.h>
#include <pthread.h>
#define NS 16
#define HW 12
#define HM ((1u << HW) - 1)
#define G 8 // rows decoded together

static double now() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static inline uint64_t ld64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static inline float bf2f(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// ---------------- matrices ----------------
enum { K_ZQ = 1, K_BF16 = 2 };

typedef struct {
    int kind, rows, cols;
    const float *step, *ginv;
    const uint8_t *bits;
    uint64_t *off; // per-row bit offsets
    uint64_t TM[1 << HW];
    int nesc;
    uint32_t *erow;
    const uint32_t *epos;
    const int16_t *eval;
    float *evf; // escapes (CSR by row)
    uint8_t *nib;
    const uint16_t *bf;
    size_t bytes;
    uint64_t foff;
    int strm;
} Mat;

static void tables(Mat *m, const uint8_t *len) { // canonical code (LSB-first) -> 12-bit multi-symbol table
    uint32_t hc[NS];
    int ord[NS];
    for (int i = 0; i < NS; i++)
        ord[i] = i;
    for (int i = 0; i < NS; i++)
        for (int j = i + 1; j < NS; j++)
            if (len[ord[j]] < len[ord[i]] || (len[ord[j]] == len[ord[i]] && ord[j] < ord[i])) {
                int t = ord[i];
                ord[i] = ord[j];
                ord[j] = t;
            }
    uint32_t code = 0;
    int prev = 0;
    for (int k = 0; k < NS; k++) {
        int s = ord[k];
        if (!len[s]) {
            hc[s] = 0;
            continue;
        }
        code <<= (len[s] - prev);
        prev = len[s];
        uint32_t r = 0;
        for (int b = 0; b < len[s]; b++)
            if (code >> b & 1)
                r |= 1u << (len[s] - 1 - b);
        hc[s] = r;
        code++;
    }
    static uint16_t S1[1 << HW];
    for (int w = 0; w < (1 << HW); w++) {
        S1[w] = 0xffff;
        for (int s = 0; s < NS; s++) {
            if (!len[s])
                continue;
            uint32_t mk = (1u << len[s]) - 1;
            if ((w & mk) == hc[s]) {
                S1[w] = (uint16_t)((s - 8) & 0xff) | (len[s] << 8);
                break;
            }
        }
    }
    for (int w = 0; w < (1 << HW); w++) {
        int pos = 0, n = 0;
        uint64_t e = 0;
        while (n < 6) {
            uint16_t t = S1[w >> pos];
            int l = t >> 8;
            if (l > HW - pos)
                break;
            e |= (uint64_t)(t & 0xff) << (8 * n);
            n++;
            pos += l;
        }
        if (!n) {
            fprintf(stderr, "bad code table\n");
            exit(1);
        }
        m->TM[w] = e | (uint64_t)n << 48 | (uint64_t)pos << 56;
    }
}

// decode rows [g,g+G) into tile (stride st). Huffman, G rows interleaved, bit buffer refilled every 4 lookups
static void dec_zq(const Mat *m, int g, int8_t *tile, int st) {
    const int C = m->cols;
    const uint8_t *hb = m->bits;
    const uint64_t *TM = m->TM;
    uint64_t p[G], b[G];
    int8_t *o[G], *e[G];
    for (int k = 0; k < G; k++) {
        p[k] = m->off[g + k];
        o[k] = tile + (long)k * st;
        e[k] = o[k] + C;
    }
    for (;;) {
        int ok = 1;
        for (int k = 0; k < G; k++)
            ok &= (o[k] + 24 < e[k]);
        if (!ok)
            break;
        for (int k = 0; k < G; k++)
            b[k] = ld64(hb + (p[k] >> 3)) >> (p[k] & 7);
        for (int u = 0; u < 4; u++)
            for (int k = 0; k < G; k++) {
                uint64_t t = TM[b[k] & HM];
                memcpy(o[k], &t, 8);
                o[k] += (t >> 48) & 0xff;
                uint64_t n = t >> 56;
                b[k] >>= n;
                p[k] += n;
            }
    }
    for (int k = 0; k < G; k++)
        while (o[k] < e[k]) {
            uint64_t t = TM[(ld64(hb + (p[k] >> 3)) >> (p[k] & 7)) & HM];
            memcpy(o[k], &t, 8);
            o[k] += (t >> 48) & 0xff;
            p[k] += t >> 56;
        }
}

static inline int gbit(const uint8_t *b, uint64_t *p) {
    int v = (b[*p >> 3] >> (*p & 7)) & 1;
    (*p)++;
    return v;
}

static void dec_row(const Mat *m, int r, int8_t *o) {
    uint64_t p = m->off[r];
    int8_t *e = o + m->cols;
    while (o < e) {
        uint64_t t = m->TM[(ld64(m->bits + (p >> 3)) >> (p & 7)) & HM];
        memcpy(o, &t, 8);
        o += (t >> 48) & 0xff;
        p += t >> 56;
    }
}

// nibble layout per 64-block: byte j = w[j] | w[j+32]<<4, value = code+8
static void dec_i4(const Mat *m, int g, int8_t *tile, int st) {
    const int C = m->cols;
    const __m256i mk = _mm256_set1_epi8(15), o8 = _mm256_set1_epi8(8);
    for (int k = 0; k < G; k++) {
        const uint8_t *s = m->nib + (long)(g + k) * (C / 2);
        int8_t *o = tile + (long)k * st;
        for (int c = 0; c < C; c += 64) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(s + c / 2));
            _mm256_storeu_si256((__m256i *)(o + c), _mm256_sub_epi8(_mm256_and_si256(v, mk), o8));
            _mm256_storeu_si256((__m256i *)(o + c + 32),
                                _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(v, 4), mk), o8));
        }
    }
}

static void to_i4(Mat *m) {
    int C = m->cols, st = C + 64;
    m->nib = aligned_alloc(64, ((size_t)m->rows * C / 2 + 63) / 64 * 64);
#pragma omp parallel
    {
        int8_t *t = aligned_alloc(64, (size_t)G * st);
#pragma omp for schedule(dynamic, 64)
        for (int g = 0; g < m->rows; g += G) {
            dec_zq(m, g, t, st);
            for (int k = 0; k < G; k++) {
                uint8_t *d = m->nib + (long)(g + k) * (C / 2);
                const int8_t *s = t + (long)k * st;
                for (int c = 0; c < C; c += 64)
                    for (int j = 0; j < 32; j++)
                        d[c / 2 + j] = (uint8_t)((s[c + j] + 8) | ((s[c + j + 32] + 8) << 4));
            }
        }
        free(t);
    }
}

// ---------------- activations: x*ginv, int8 per-32 blocks ----------------
typedef struct {
    int8_t *q;
    float *s;
    float *f;
    float corr;
} QX;

static void quantx(const float *x, const float *ginv, int n, QX *X) {
    float cr = 0;
    for (int b = 0; b < n; b += 32) {
        float mx = 0;
        for (int i = 0; i < 32; i++) {
            float v = x[b + i] * (ginv ? ginv[b + i] : 1);
            X->f[b + i] = v;
            mx = fmaxf(mx, fabsf(v));
        }
        float s = mx / 127.f, is = s > 0 ? 1 / s : 0;
        X->s[b / 32] = s;
        int sq = 0;
        for (int i = 0; i < 32; i++) {
            X->q[b + i] = (int8_t)lrintf(X->f[b + i] * is);
            sq += X->q[b + i];
        }
        cr += 8.f * s * sq;
    }
    X->corr = cr;
}

static inline __m256 dblk(__m256i a, __m256i x) {
    __m256i p = _mm256_maddubs_epi16(_mm256_abs_epi8(a), _mm256_sign_epi8(x, a));
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(p, _mm256_set1_epi16(1)));
}

static inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static void dot8(const int8_t *tile, int st, const QX *X, int C, float *out) {
    __m256 a[G];
    for (int k = 0; k < G; k++)
        a[k] = _mm256_setzero_ps();
    for (int c = 0; c < C; c += 32) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(X->q + c));
        __m256 s = _mm256_set1_ps(X->s[c / 32]);
        for (int k = 0; k < G; k++)
            a[k] = _mm256_fmadd_ps(dblk(_mm256_loadu_si256((const __m256i *)(tile + (long)k * st + c)), x), s,
                                   a[k]);
    }
    for (int k = 0; k < G; k++)
        out[k] = hsum(a[k]);
}
#ifdef VNNI
static void dot8x2(const int8_t *tile, int st, const QX *X0, const QX *X1, int C, float *o0, float *o1) {
    __m256 a[G], b[G];
    const __m256i e8 = _mm256_set1_epi8(8);
    for (int k = 0; k < G; k++) {
        a[k] = _mm256_setzero_ps();
        b[k] = _mm256_setzero_ps();
    }
    for (int c = 0; c < C; c += 32) {
        __m256i x0 = _mm256_loadu_si256((const __m256i *)(X0->q + c)),
                x1 = _mm256_loadu_si256((const __m256i *)(X1->q + c));
        __m256 s0 = _mm256_set1_ps(X0->s[c / 32]), s1 = _mm256_set1_ps(X1->s[c / 32]);
        for (int k = 0; k < G; k++) {
            __m256i w = _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(tile + (long)k * st + c)), e8);
            a[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(_mm256_setzero_si256(), w, x0)), s0,
                                   a[k]);
            b[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(_mm256_setzero_si256(), w, x1)), s1,
                                   b[k]);
        }
    }
    for (int k = 0; k < G; k++) {
        o0[k] = hsum(a[k]) - X0->corr;
        o1[k] = hsum(b[k]) - X1->corr;
    }
}
#endif
#ifdef V512
static inline float hsum512(__m512 v) {
    return _mm512_reduce_add_ps(v);
}

static void dot8x2z(const int8_t *tile, int st, const QX *X0, const QX *X1, int C, float *o0, float *o1) {
    __m512 a[G], b[G];
    const __m512i e8 = _mm512_set1_epi8(8);
    for (int k = 0; k < G; k++) {
        a[k] = _mm512_setzero_ps();
        b[k] = _mm512_setzero_ps();
    }
    int c = 0;
    for (; c + 64 <= C; c += 64) {
        __m512i x0 = _mm512_loadu_si512(X0->q + c), x1 = _mm512_loadu_si512(X1->q + c);
        __m512 s0 = _mm512_insertf32x8(_mm512_set1_ps(X0->s[c / 32]), _mm256_set1_ps(X0->s[c / 32 + 1]), 1),
               s1 = _mm512_insertf32x8(_mm512_set1_ps(X1->s[c / 32]), _mm256_set1_ps(X1->s[c / 32 + 1]), 1);
        for (int k = 0; k < G; k++) {
            __m512i w = _mm512_add_epi8(_mm512_loadu_si512(tile + (long)k * st + c), e8);
            a[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w, x0)), s0,
                                   a[k]);
            b[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w, x1)), s1,
                                   b[k]);
        }
    }
    for (int k = 0; k < G; k++) {
        o0[k] = hsum512(a[k]) - X0->corr;
        o1[k] = hsum512(b[k]) - X1->corr;
    }
    for (; c < C; c += 32) {
        __m256i x0 = _mm256_loadu_si256((const __m256i *)(X0->q + c)),
                x1 = _mm256_loadu_si256((const __m256i *)(X1->q + c));
        for (int k = 0; k < G; k++) {
            __m256i w = _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(tile + (long)k * st + c)),
                                        _mm256_set1_epi8(8));
            o0[k] +=
                hsum(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(_mm256_setzero_si256(), w, x0))) * X0->s[c / 32];
            o1[k] +=
                hsum(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(_mm256_setzero_si256(), w, x1))) * X1->s[c / 32];
        }
    }
}

#define dot8x2 dot8x2z
#endif
static int dec1 = 0, prefetch = 1; // ablation: decode rows one at a time (old single-stream style)

// y[t][rows] = W x[t] for T tokens (decode each 8-row group once, reuse for all T)
// escape correction: sum over a row's escapes of (value+8) * x[col] (the tile holds -8 there); x = scaled float activations
static inline float escdot(const uint32_t *ep, const float *ev, int n, const float *x) {
#ifdef V512
    __m512 a = _mm512_setzero_ps();
    int e = 0;
    for (; e + 16 <= n; e += 16)
        a = _mm512_fmadd_ps(_mm512_loadu_ps(ev + e), _mm512_i32gather_ps(_mm512_loadu_si512(ep + e), x, 4),
                            a);
    if (e < n) {
        __mmask16 k = (__mmask16)((1u << (n - e)) - 1);
        a = _mm512_fmadd_ps(
            _mm512_maskz_loadu_ps(k, ev + e),
            _mm512_mask_i32gather_ps(_mm512_setzero_ps(), k, _mm512_maskz_loadu_epi32(k, ep + e), x, 4), a);
    }
    return _mm512_reduce_add_ps(a);
#else
    float a = 0;
    for (int e = 0; e < n; e++)
        a += ev[e] * x[ep[e]];
    return a;
#endif
}

static double tmm = 0;
static void matmul0(const Mat *m, QX *X, int T, float *y, int ystride);

static void matmul(const Mat *m, QX *X, int T, float *y, int ystride) {
    double a = now();
    matmul0(m, X, T, y, ystride);
    tmm += now() - a;
}

static void matmul0(const Mat *m, QX *X, int T, float *y, int ystride) {
    const int C = m->cols, R = m->rows, st = C + 64;
    if (m->kind == K_BF16) {
#pragma omp parallel for schedule(static)
        for (int r = 0; r < R; r++) {
            const uint16_t *w = m->bf + (size_t)r * C;
            for (int t = 0; t < T; t++) {
                __m256 a = _mm256_setzero_ps();
                const float *x = X[t].f;
                for (int c = 0; c < C; c += 8) {
                    __m256i h = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w + c)));
                    a = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(h, 16)), _mm256_loadu_ps(x + c),
                                        a);
                }
                y[(size_t)t * ystride + r] = hsum(a);
            }
        }
        return;
    }
#pragma omp parallel
    {
        int8_t *tile = aligned_alloc(64, (size_t)G * st + 64);
#pragma omp for schedule(static)
        for (int g = 0; g < R; g += G) {
            if (m->nib)
                dec_i4(m, g, tile, st);
            else if (dec1) {
                for (int k = 0; k < G; k++)
                    dec_row(m, g + k, tile + (long)k * st);
            } else
                dec_zq(m, g, tile, st);
            for (int t = 0; t < T;) {
                float o[2][G];
                int nt = 1;
#ifdef VNNI
                if (t + 1 < T) {
                    dot8x2(tile, st, &X[t], &X[t + 1], C, o[0], o[1]);
                    nt = 2;
                } else
#endif
                    dot8(tile, st, &X[t], C, o[0]);
                for (int u = 0; u < nt; u++, t++)
                    for (int k = 0; k < G; k++) {
                        int r = g + k;
                        uint32_t e0 = m->erow[r];
                        float v =
                            o[u][k] + escdot(m->epos + e0, m->evf + e0, (int)(m->erow[r + 1] - e0), X[t].f);
                        y[(size_t)t * ystride + r] = v * m->step[r];
                    }
            }
        }
        free(tile);
    }
}

static void embed_row(const Mat *m, int r, float *x) {
    int C = m->cols;
    if (m->kind == K_BF16) {
        for (int c = 0; c < C; c++)
            x[c] = bf2f(m->bf[(size_t)r * C + c]);
        return;
    }
    int8_t b[C + 64];
    if (m->nib) {
        for (int c = 0; c < C; c += 64)
            for (int j = 0; j < 32; j++) {
                uint8_t v = m->nib[(size_t)r * (C / 2) + c / 2 + j];
                b[c + j] = (v & 15) - 8;
                b[c + j + 32] = (v >> 4) - 8;
            }
    } else
        dec_row(m, r, b);
    for (int c = 0; c < C; c++)
        x[c] = b[c] * m->step[r] * m->ginv[c];
    for (uint32_t e = m->erow[r]; e < m->erow[r + 1]; e++)
        x[m->epos[e]] = m->eval[e] * m->step[r] * m->ginv[m->epos[e]];
}

// ---------------- model ----------------
typedef struct {
    int H, NL, NH, NKV, HD, DI, V, tied;
    float eps, theta;
    float *nrm;
    Mat *M;
    int nmat;
    const uint8_t *map;
    size_t fsize;
    float *kc, *vc;
    int ctx;
} Model;

static Model *load(const char *path, int ctx) {
    Model *md = calloc(1, sizeof(Model));
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        perror(path);
        exit(1);
    }
    struct stat sb;
    fstat(fd, &sb);
    md->fsize = sb.st_size;
    const uint8_t *p = mmap(0, sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
    md->map = p;
    if (memcmp(p, "ZQ2", 4)) {
        fprintf(stderr, "not a .zq2\n");
        exit(1);
    }
    const int32_t *h = (const int32_t *)(p + 8);
    md->H = h[0];
    md->NL = h[1];
    md->NH = h[2];
    md->NKV = h[3];
    md->HD = h[4];
    md->DI = h[5];
    md->V = h[6];
    md->tied = h[7];
    memcpy(&md->eps, h + 8, 4);
    memcpy(&md->theta, h + 9, 4);
    md->nmat = h[10];
    size_t nn = (size_t)md->NL * (2 * md->H + 2 * md->HD) + md->H;
    md->nrm = (float *)(p + 64);
    const uint64_t *tab = (const uint64_t *)(p + 64 + nn * 4);
    md->M = calloc(md->nmat, sizeof(Mat));
    for (int i = 0; i < md->nmat; i++) {
        Mat *m = &md->M[i];
        uint64_t off = tab[3 * i], sz = tab[3 * i + 1];
        uint32_t kr = tab[3 * i + 2] & 0xffffffff;
        m->kind = kr;
        m->bytes = sz;
        const uint8_t *q = p + off;
        m->foff = off;
        const int32_t *mh = (const int32_t *)q;
        m->rows = mh[0];
        m->cols = mh[1];
        if (m->kind == K_BF16) {
            m->bf = (const uint16_t *)(q + 16);
            continue;
        }
        const uint8_t *len = q + 8;
        m->nesc = mh[6];
        const uint8_t *z = q + 32;
        m->step = (const float *)z;
        z += 4 * (size_t)m->rows;
        m->ginv = (const float *)z;
        z += 4 * (size_t)m->cols;
        int cmp = mh[7] & 1, egk = (mh[7] >> 8) & 255;
        const uint8_t *eb = 0;
        if (cmp) {
            uint32_t nb = *(const uint32_t *)z;
            eb = z + 4;
            z += 4 + nb;
        } else {
            m->epos = (const uint32_t *)z;
            z += 4 * (size_t)m->nesc;
            m->eval = (const int16_t *)z;
            z += 2 * (size_t)m->nesc;
        }
        z = (const uint8_t *)(((uintptr_t)z + 7) & ~7ull);
        const uint16_t *rb = (const uint16_t *)z;
        z += 2 * (size_t)m->rows;
        z = (const uint8_t *)(((uintptr_t)z + 7) & ~7ull);
        m->bits = z;
        m->off = malloc(8 * ((size_t)m->rows + 1));
        uint64_t pos = 0;
        for (int r = 0; r < m->rows; r++) {
            if (r % G == 0)
                pos = (pos + 7) & ~7ull;
            m->off[r] = pos;
            pos += rb[r];
        }
        m->off[m->rows] = pos;
        m->step = memcpy(malloc(4L * m->rows), m->step, 4L * m->rows);
        m->ginv = memcpy(malloc(4L * m->cols), m->ginv, 4L * m->cols);
        m->foff = off + (uint64_t)(m->bits - q);
        tables(m, len);
        m->erow = calloc(m->rows + 1, 4);
        if (cmp) { // positions = ESC symbols in the Huffman stream (decoded once); values from the Exp-Golomb bitstream in the same order
            uint32_t *ep = malloc(4 * (size_t)m->nesc + 4);
            int16_t *ev = malloc(2 * (size_t)m->nesc + 2);
            int8_t *b = malloc(m->cols + 64);
            int ne = 0;
            uint64_t bp = 0;
            for (int r = 0; r < m->rows; r++) {
                dec_row(m, r, b);
                for (int c = 0; c < m->cols; c++)
                    if (b[c] == -8) {
                        int sg = gbit(eb, &bp);
                        int zc = 0;
                        while (!gbit(eb, &bp))
                            zc++;
                        uint32_t x = 1;
                        for (int i = 0; i < zc + egk; i++)
                            x = (x << 1) | gbit(eb, &bp);
                        if (ne >= m->nesc) {
                            fprintf(stderr, "escape count mismatch\n");
                            exit(1);
                        }
                        ep[ne] = c;
                        ev[ne] = (int16_t)((sg ? -1 : 1) * (int)(x - (1u << egk) + 8));
                        ne++;
                    }
                m->erow[r + 1] = ne;
            }
            if (ne != m->nesc) {
                fprintf(stderr, "escape count mismatch %d %d\n", ne, m->nesc);
                exit(1);
            }
            free(b);
            m->epos = ep;
            m->eval = ev;
        } else {
            for (int e = 0; e < m->nesc; e++)
                m->erow[m->epos[e] / m->cols + 1]++;
            for (int r = 0; r < m->rows; r++)
                m->erow[r + 1] += m->erow[r];
            uint32_t *ep = malloc(4 * (size_t)m->nesc + 4);
            for (int e = 0; e < m->nesc; e++)
                ep[e] = m->epos[e] % m->cols;
            m->epos = ep;
            m->eval = memcpy(malloc(2L * m->nesc + 2), m->eval, 2L * m->nesc);
        }
    }
    for (int i = 0; i < md->nmat; i++) {
        Mat *m = &md->M[i];
        if (m->kind == K_BF16)
            continue;
        m->evf = malloc(4L * m->nesc + 64);
        for (int e = 0; e < m->nesc; e++)
            m->evf[e] = (float)(m->eval[e] + 8);
    }
    if (getenv("ZQ_ESCSUM")) {
        double cs = 0;
        long ne = 0;
        for (int i = 0; i < md->nmat; i++) {
            Mat *m = &md->M[i];
            if (m->kind == K_BF16)
                continue;
            for (int r = 0; r < m->rows; r++)
                for (uint32_t e = m->erow[r]; e < m->erow[r + 1]; e++) {
                    cs += (double)m->eval[e] * ((double)r * m->cols + m->epos[e] + 1) * (i + 1);
                    ne++;
                }
        }
        fprintf(stderr, "escsum %ld %.17g\n", ne, cs);
    }
    md->nrm = memcpy(malloc(nn * 4), md->nrm, nn * 4);
    md->ctx = ctx;
    size_t kv = (size_t)md->NL * ctx * md->NKV * md->HD;
    md->kc = calloc(kv, 4);
    md->vc = calloc(kv, 4);
    return md;
}

// ---------------- stream tier: pin some layers in RAM, read the others from disk with O_DIRECT, K layers ahead ----------------
typedef struct {
    int on, K, ns, *lay;
    int fd;
    uint8_t **slot;
    size_t slotsz;
    long produced, consumed;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    Model *md;
    double iowait, iosec;
    size_t iobytes;
} Stream;

static Stream S;

static void span(Model *md, int L, uint64_t *a, uint64_t *b) {
    Mat *f = &md->M[7 * L], *l = &md->M[7 * L + 6];
    *a = f->foff & ~4095ull;
    *b = (l->foff + l->off[l->rows] / 8 + 16 + 4095) & ~4095ull;
}

static void *io_main(void *arg) {
    (void)arg;
    for (long s = 0;; s++) {
        pthread_mutex_lock(&S.mu);
        while (s >= S.consumed + S.K)
            pthread_cond_wait(&S.cv, &S.mu);
        pthread_mutex_unlock(&S.mu);
        int L = S.lay[s % S.ns];
        uint64_t a, b;
        span(S.md, L, &a, &b);
        uint8_t *buf = S.slot[s % S.K];
        double t = now();
        size_t got = 0;
        while (got < b - a) {
            ssize_t r =
                pread(S.fd, buf + got, (b - a - got) > (8u << 20) ? (8u << 20) : (b - a - got), a + got);
            if (r <= 0) {
                perror("pread");
                exit(1);
            }
            got += r;
        }
        pthread_mutex_lock(&S.mu);
        S.iosec += now() - t;
        S.iobytes += got;
        S.produced = s + 1;
        pthread_cond_broadcast(&S.cv);
        pthread_mutex_unlock(&S.mu);
    }
    return 0;
}

static long cur_seq = 0;

static void stream_acquire(Model *md, int L) {
    if (!S.on || !md->M[7 * L].strm)
        return;
    double t = now();
    pthread_mutex_lock(&S.mu);
    while (cur_seq >= S.produced)
        pthread_cond_wait(&S.cv, &S.mu);
    pthread_mutex_unlock(&S.mu);
    S.iowait += now() - t;
    uint64_t a, b;
    span(md, L, &a, &b);
    uint8_t *buf = S.slot[cur_seq % S.K];
    for (int j = 0; j < 7; j++) {
        Mat *m = &md->M[7 * L + j];
        m->bits = buf + (m->foff - a);
    }
}

static void stream_release(Model *md, int L) {
    if (!S.on || !md->M[7 * L].strm)
        return;
    pthread_mutex_lock(&S.mu);
    S.consumed = ++cur_seq;
    pthread_cond_broadcast(&S.cv);
    pthread_mutex_unlock(&S.mu);
}

static void pin(Mat *m, int fd) {
    size_t n = m->off[m->rows] / 8 + 16;
    uint8_t *d = aligned_alloc(64, (n + 63) & ~63ul);
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, d + got, n - got, m->foff + got);
        if (r <= 0) {
            perror("pread");
            exit(1);
        }
        got += r;
    }
    m->bits = d;
}

// budget: everything except streamed layers must fit in ram_mb; head/emb always pinned (used every token, twice when tied)
static void stream_setup(Model *md, const char *path, long ram_mb, int K) {
    S.md = md;
    S.K = K;
    pthread_mutex_init(&S.mu, 0);
    pthread_cond_init(&S.cv, 0);
    int fd = open(path, O_RDONLY);
    size_t lb[512], mx = 0, fixed = 0;
    for (int i = 7 * md->NL; i < md->nmat; i++) {
        pin(&md->M[i], fd);
        fixed += md->M[i].off[md->M[i].rows] / 8;
    }
    for (int L = 0; L < md->NL; L++) {
        uint64_t a, b;
        span(md, L, &a, &b);
        lb[L] = b - a;
        if (lb[L] > mx)
            mx = lb[L];
    }
    double base = fixed / 1e6 + K * mx / 1e6 + (double)2 * md->NL * md->ctx * md->NKV * md->HD * 4 / 1e6 +
                  60; // + KV cache + ~60 MB code/buffers/metadata
    int npin = 0;
    double used = base;
    for (int L = 0; L < md->NL; L++)
        if (used + lb[L] / 1e6 <= ram_mb) {
            used += lb[L] / 1e6;
            npin++;
        }
    // spread pinned layers evenly so disk reads overlap compute all the time
    S.lay = malloc(4 * md->NL);
    S.ns = 0;
    for (int L = 0; L < md->NL; L++) {
        int p = ((L + 1) * npin) / md->NL - (L * npin) / md->NL;
        for (int j = 0; j < 7; j++)
            md->M[7 * L + j].strm = !p;
        if (p) {
            for (int j = 0; j < 7; j++)
                pin(&md->M[7 * L + j], fd);
        } else
            S.lay[S.ns++] = L;
    }
    close(fd);
    madvise((void *)md->map, md->fsize, MADV_DONTNEED);
    {
        int f2 = open(path, O_RDONLY);
        posix_fadvise(f2, 0, 0, POSIX_FADV_DONTNEED);
        close(f2);
    }
    fprintf(
        stderr,
        "stream: %d/%d layers pinned, %d streamed (%.0f MB/token), %d slots x %.1f MB, planned RAM %.0f MB\n",
        npin, md->NL, S.ns, S.ns * mx / 1e6, K, mx / 1e6, used);
    if (!S.ns)
        return;
    S.fd = open(path, O_RDONLY | O_DIRECT);
    if (S.fd < 0) {
        perror("O_DIRECT");
        S.fd = open(path, O_RDONLY);
    }
    S.slot = malloc(sizeof(void *) * K);
    for (int k = 0; k < K; k++) {
        S.slot[k] = aligned_alloc(4096, mx);
        memset(S.slot[k], 0, mx);
    }
    S.on = 1;
    pthread_t th;
    pthread_create(&th, 0, io_main, 0);
}

static void madv(const Model *md, const Mat *m,
                 int adv) { // advise the page cache about one matrix's bitstream, clamped to the file mapping
    uintptr_t a = (uintptr_t)m->bits & ~4095ull, e = (uintptr_t)m->bits + m->off[m->rows] / 8 + 16,
              me = (uintptr_t)md->map + md->fsize;
    if (e > me)
        e = me;
    if (a < (uintptr_t)md->map || a >= e)
        return;
    madvise((void *)a, e - a, adv);
}

static void rmsnorm(float *o, const float *x, const float *w, int n, float eps) {
    double s = 0;
    for (int i = 0; i < n; i++)
        s += (double)x[i] * x[i];
    float r = 1.f / sqrtf(s / n + eps);
    for (int i = 0; i < n; i++)
        o[i] = x[i] * r * w[i];
}

static void rope(float *v, int pos, int hd, float theta) {
    int h = hd / 2;
    for (int i = 0; i < h; i++) {
        float f = pos * powf(theta, -2.f * i / hd), c = cosf(f), s = sinf(f), a = v[i], b = v[i + h];
        v[i] = a * c - b * s;
        v[i + h] = a * s + b * c;
    }
}

typedef struct {
    QX *X;
    float *xb, *q, *k, *v, *att, *hb, *hb2, *x;
    int cap;
} Buf;

static QX *mkqx(int T, int n) {
    QX *X = malloc(sizeof(QX) * T);
    for (int t = 0; t < T; t++) {
        X[t].q = aligned_alloc(64, n + 64);
        X[t].s = malloc(4 * (n / 32 + 1));
        X[t].f = aligned_alloc(64, 4 * n + 64);
    }
    return X;
}

// forward T tokens at positions pos..pos+T-1; logits for the last token (or all if all_logits)
static int same_g(const Mat *a, const Mat *b) {
    if (a->cols != b->cols)
        return 0;
    if (!a->ginv || !b->ginv)
        return a->ginv == b->ginv;
    return a->ginv == b->ginv || !memcmp(a->ginv, b->ginv, 4L * a->cols);
}

static void forward(Model *md, Buf *B, const int *tok, int T, int pos, float *logits, int all_logits) {
    const int H = md->H, HD = md->HD, NH = md->NH, NKV = md->NKV, DI = md->DI, QD = NH * HD, KD = NKV * HD;
    float *x = B->x;
    Mat *E = &md->M[md->nmat - (md->tied ? 1 : 2)], *HEAD = &md->M[md->nmat - 1];
    for (int t = 0; t < T; t++)
        embed_row(E, tok[t], x + (size_t)t * H);
    for (int L = 0; L < md->NL; L++) {
        const float *nr = md->nrm + (size_t)L * (2 * H + 2 * HD);
        Mat *W = &md->M[7 * L];
        if (prefetch && !S.on && L + 1 < md->NL)
            for (int j = 0; j < 7; j++) {
                Mat *m = &md->M[7 * (L + 1) + j];
                if (m->kind == K_ZQ && !m->nib)
                    madv(md, m, MADV_WILLNEED);
            }
        stream_acquire(md, L);
        _Pragma("omp parallel for") for (int t = 0; t < T; t++) {
            rmsnorm(B->xb + (size_t)t * H, x + (size_t)t * H, nr, H, md->eps);
            quantx(B->xb + (size_t)t * H, W[0].ginv, H, &B->X[t]);
        }
        matmul(&W[0], B->X, T, B->q, QD);
        // k,v share the input; re-quantize it only if their column gains differ from q's (zq2.py shares them; other writers may not)
        for (int j = 1; j < 3; j++) {
            if (!same_g(&W[j], &W[0])) {
                _Pragma("omp parallel for") for (int t = 0; t < T; t++) {
                    rmsnorm(B->xb + (size_t)t * H, x + (size_t)t * H, nr, H, md->eps);
                    quantx(B->xb + (size_t)t * H, W[j].ginv, H, &B->X[t]);
                }
            }
            matmul(&W[j], B->X, T, j == 1 ? B->k : B->v, KD);
        }
        float *kc = md->kc + (size_t)L * md->ctx * KD, *vc = md->vc + (size_t)L * md->ctx * KD;
#pragma omp parallel for schedule(static)
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH; h++) {
                float *q = B->q + (size_t)t * QD + h * HD;
                rmsnorm(q, q, nr + H, HD, md->eps);
                rope(q, pos + t, HD, md->theta);
            }
            for (int h = 0; h < NKV; h++) {
                float *k = B->k + (size_t)t * KD + h * HD;
                rmsnorm(k, k, nr + H + HD, HD, md->eps);
                rope(k, pos + t, HD, md->theta);
            }
            memcpy(kc + (size_t)(pos + t) * KD, B->k + (size_t)t * KD, 4 * KD);
            memcpy(vc + (size_t)(pos + t) * KD, B->v + (size_t)t * KD, 4 * KD);
        }
#pragma omp parallel for collapse(2) schedule(static)
        for (int t = 0; t < T; t++)
            for (int h = 0; h < NH; h++) {
                int kvh = h / (NH / NKV), n = pos + t + 1;
                float *q = B->q + (size_t)t * QD + h * HD, *a = B->att + ((size_t)t * NH + h) * md->ctx,
                      mx = -1e30f, s = 0, sc = 1.f / sqrtf(HD);
                for (int j = 0; j < n; j++) {
                    const float *k = kc + (size_t)j * KD + kvh * HD;
                    float d = 0;
                    for (int i = 0; i < HD; i++)
                        d += q[i] * k[i];
                    a[j] = d * sc;
                    if (a[j] > mx)
                        mx = a[j];
                }
                for (int j = 0; j < n; j++) {
                    a[j] = expf(a[j] - mx);
                    s += a[j];
                }
                float *o = B->hb + (size_t)t * QD + h * HD;
                for (int i = 0; i < HD; i++)
                    o[i] = 0;
                for (int j = 0; j < n; j++) {
                    const float *v = vc + (size_t)j * KD + kvh * HD;
                    float w = a[j] / s;
                    for (int i = 0; i < HD; i++)
                        o[i] += w * v[i];
                }
            }
        _Pragma("omp parallel for") for (int t = 0; t < T; t++)
            quantx(B->hb + (size_t)t * QD, W[3].ginv, QD, &B->X[t]);
        matmul(&W[3], B->X, T, B->xb, H);
        _Pragma("omp parallel for") for (size_t i = 0; i < (size_t)T * H; i++) x[i] += B->xb[i];
        _Pragma("omp parallel for") for (int t = 0; t < T; t++) {
            rmsnorm(B->xb + (size_t)t * H, x + (size_t)t * H, nr + H + 2 * HD, H, md->eps);
            quantx(B->xb + (size_t)t * H, W[4].ginv, H, &B->X[t]);
        }
        matmul(&W[4], B->X, T, B->hb, DI);
        if (!same_g(&W[5], &W[4])) {
            _Pragma("omp parallel for") for (int t = 0; t < T; t++) {
                rmsnorm(B->xb + (size_t)t * H, x + (size_t)t * H, nr + H + 2 * HD, H, md->eps);
                quantx(B->xb + (size_t)t * H, W[5].ginv, H, &B->X[t]);
            }
        }
        matmul(&W[5], B->X, T, B->hb2, DI);
        _Pragma("omp parallel for") for (size_t i = 0; i < (size_t)T * DI; i++) {
            float g = B->hb[i];
            B->hb[i] = g / (1.f + expf(-g)) * B->hb2[i];
        }
        _Pragma("omp parallel for") for (int t = 0; t < T; t++)
            quantx(B->hb + (size_t)t * DI, W[6].ginv, DI, &B->X[t]);
        matmul(&W[6], B->X, T, B->xb, H);
        stream_release(md, L);
        _Pragma("omp parallel for") for (size_t i = 0; i < (size_t)T * H; i++) x[i] += B->xb[i];
    }
    const float *fn = md->nrm + (size_t)md->NL * (2 * H + 2 * HD);
    int t0 = all_logits ? 0 : T - 1;
    _Pragma("omp parallel for") for (int t = t0; t < T; t++) {
        rmsnorm(B->xb + (size_t)t * H, x + (size_t)t * H, fn, H, md->eps);
        quantx(B->xb + (size_t)t * H, HEAD->ginv, H, &B->X[t - t0]);
    }
    matmul(HEAD, B->X, T - t0, logits, md->V);
}

static Buf *mkbuf(Model *md, int T) {
    Buf *B = calloc(1, sizeof(Buf));
    int H = md->H, QD = md->NH * md->HD, mx = H > QD ? H : QD;
    mx = mx > md->DI ? mx : md->DI;
    B->cap = T;
    B->X = mkqx(T, mx);
    B->x = malloc(4L * T * H);
    B->xb = malloc(4L * T * mx);
    B->q = malloc(4L * T * QD);
    B->k = malloc(4L * T * md->NKV * md->HD);
    B->v = malloc(4L * T * md->NKV * md->HD);
    B->att = malloc(4L * T * md->NH * md->ctx);
    B->hb = malloc(4L * T * mx);
    B->hb2 = malloc(4L * T * md->DI);
    return B;
}

static int argmax(const float *v, int n) {
    int b = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[b])
            b = i;
    return b;
}

static int *readtok(const char *f, int *n) {
    FILE *F = fopen(f, "rb");
    if (!F) {
        perror(f);
        exit(1);
    }
    fseek(F, 0, SEEK_END);
    *n = ftell(F) / 4;
    rewind(F);
    int *t = malloc(4L * *n);
    if (fread(t, 4, *n, F) != (size_t)*n)
        exit(1);
    fclose(F);
    return t;
}

static int cmpd(const void *a, const void *b) {
    double x = *(double *)a, y = *(double *)b;
    return x < y ? -1 : x > y;
}

static long rss_mb() {
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
    return u.ru_maxrss / 1024;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: see header\n");
        return 1;
    }
    const char *tier = "zd", *ppl = 0, *ref = 0, *gen = 0;
    int nt = 0, pp = 64, tg = 64, reps = 5, ctx = 512, ngen = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-t"))
            nt = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tier"))
            tier = argv[++i];
        else if (!strcmp(argv[i], "--bench")) {
            sscanf(argv[++i], "%d,%d,%d", &pp, &tg, &reps);
        } else if (!strcmp(argv[i], "--ppl")) {
            ppl = argv[++i];
            ctx = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--ref"))
            ref = argv[++i];
        else if (!strcmp(argv[i], "--gen")) {
            gen = argv[++i];
            ngen = atoi(argv[++i]);
        }
    }
    if (getenv("ZFQ_DEC1"))
        dec1 = 1;
    if (getenv("ZFQ_NOPREFETCH"))
        prefetch = 0;
    if (nt > 0)
        omp_set_num_threads(nt);
    nt = omp_get_max_threads();
    int needctx = ppl ? ctx : (gen ? 2048 : pp + tg + 8);
    Model *md = load(argv[1], needctx);
    double t0 = now();
    long ram_mb = 0;
    for (int i = 2; i < argc; i++)
        if (!strcmp(argv[i], "--ram-mb"))
            ram_mb = atol(argv[i + 1]);
    if (!strcmp(tier, "i4") ||
        !strcmp(
            tier,
            "auto")) { // auto: unpack layer matrices (cheapest extra RAM per weight first = all equal) while the budget allows
        double used = md->fsize / 1e6;
        int nun = 0;
        for (int i = 0; i < md->nmat; i++) {
            Mat *m = &md->M[i];
            if (m->kind != K_ZQ)
                continue;
            double extra = (double)m->rows * m->cols / 2 / 1e6 - m->bytes / 1e6;
            if (!strcmp(tier, "auto") && used + extra > ram_mb)
                continue;
            to_i4(m);
            used += extra;
            nun++;
            madv(md, m, MADV_DONTNEED);
        }
        fprintf(stderr, "unpacked %d matrices to 4-bit, planned RAM %.0f MB\n", nun, used);
    }
    if (!strcmp(tier, "stream")) {
        int K = getenv("ZFQ_SLOTS") ? atoi(getenv("ZFQ_SLOTS")) : 3;
        stream_setup(md, argv[1], ram_mb ? ram_mb : 400, K);
    }
    size_t wb = 0;
    for (int i = 0; i < md->nmat; i++)
        wb += md->M[i].bytes;
    fprintf(stderr,
            "model %s: H=%d L=%d V=%d file %.3f GB weights %.3f GB tier %s threads %d (unpack %.1fs)\n",
            argv[1], md->H, md->NL, md->V, md->fsize / 1e9, wb / 1e9, tier, nt, now() - t0);
    for (int i = 2; i < argc; i++)
        if (!strcmp(argv[i], "--dump")) {
            int mi = atoi(argv[i + 1]), r = atoi(argv[i + 2]);
            Mat *m = &md->M[mi];
            int8_t b[m->cols + 64];
            int8_t *t = aligned_alloc(64, (size_t)G * (m->cols + 64));
            dec_zq(m, r / G * G, t, m->cols + 64);
            dec_row(m, r, b);
            int same = !memcmp(b, t + (long)(r % G) * (m->cols + 64), m->cols);
            for (int c = 0; c < m->cols; c++)
                printf("%d ", b[c]);
            printf("\n%s\n", same ? "interleaved==single" : "MISMATCH");
            return 0;
        }
    for (int i = 2; i < argc; i++)
        if (!strcmp(argv[i], "--dequant")) {
            FILE *F = fopen(argv[i + 1], "wb");
            if (!F) {
                perror(argv[i + 1]);
                return 1;
            }
            for (int mi = 0; mi < md->nmat; mi++) {
                Mat *m = &md->M[mi];
                float *x = malloc(4L * m->cols + 256);
                uint16_t *h = malloc(2L * m->cols + 64);
                for (int r = 0; r < m->rows; r++) {
                    embed_row(m, r, x);
                    for (int c = 0; c < m->cols; c++)
                        h[c] = _cvtss_sh(x[c], 0);
                    if (fwrite(h, 2, m->cols, F) != (size_t)m->cols) {
                        perror("write");
                        return 1;
                    }
                }
                free(x);
                free(h);
            }
            fclose(F);
            fprintf(stderr, "dequant: %d matrices -> %s\n", md->nmat, argv[i + 1]);
            return 0;
        }
    if (argc > 2 && !strcmp(argv[2], "--matbench")) {
        int ids[8] = {0, 1, 2, 3, 4, 5, 6, md->nmat - 1};
        QX *X = mkqx(1, md->DI > md->H ? md->DI : md->H);
        float *y = malloc(4L * md->V);
        for (int c = 0; c < md->DI; c++) {
            X->q[c] = (int8_t)(c * 37 % 255 - 127);
            X->f[c] = X->q[c] * 0.01f;
        }
        for (int b = 0; b < md->DI / 32; b++)
            X->s[b] = 0.01f;
        for (int j = 0; j < 8; j++) {
            Mat *m = &md->M[ids[j]];
            double best[3] = {1e9, 1e9, 1e9};
            for (int rep = 0; rep < 7; rep++)
                for (int v = 0; v < 3; v++) {
                    if (v == 2 && !m->nib)
                        to_i4(m);
                    uint8_t *nb = m->nib;
                    if (v < 2)
                        m->nib = 0;
                    dec1 = (v == 1);
                    double a = now();
                    matmul(m, X, 1, y, m->rows);
                    double d = (now() - a) * 1e9 / ((double)m->rows * m->cols);
                    if (d < best[v])
                        best[v] = d;
                    m->nib = nb;
                }
            dec1 = 0;
            printf("mat %d %dx%d  zd %.3f  zd-1row %.3f  i4 %.3f ns/w (best of 7, %d threads)\n", ids[j],
                   m->rows, m->cols, best[0], best[1], best[2], nt);
            free(m->nib);
            m->nib = 0;
        }
        return 0;
    }
    float *logits = malloc(4L * md->V * (ppl ? ctx : 1));
    if (ppl) {
        int n;
        int *tk = readtok(ppl, &n);
        Model *rm = ref ? load(ref, ctx) : 0;
        float *rl = ref ? malloc(4L * md->V * ctx) : 0;
        Buf *B = mkbuf(md, ctx), *RB = ref ? mkbuf(rm, ctx) : 0;
        double nll = 0, kl = 0, rnll = 0;
        long cnt = 0, same = 0;
        int nch = n / ctx;
        double *kls = malloc(8L * nch * ctx / 2 + 8);
        long nk = 0;
        for (int ch = 0; ch < nch; ch++) {
            const int *t = tk + (size_t)ch * ctx;
            forward(md, B, t, ctx, 0, logits, 1);
            if (ref)
                forward(rm, RB, t, ctx, 0, rl, 1);
            for (int j = ctx / 2; j < ctx - 1; j++) {
                float *l = logits + (size_t)j * md->V;
                float mx = -1e30f;
                for (int v = 0; v < md->V; v++)
                    mx = fmaxf(mx, l[v]);
                double s = 0;
                for (int v = 0; v < md->V; v++)
                    s += exp(l[v] - mx);
                double lse = mx + log(s);
                nll += lse - l[t[j + 1]];
                cnt++;
                if (ref) {
                    float *r = rl + (size_t)j * md->V;
                    float rmx = -1e30f;
                    for (int v = 0; v < md->V; v++)
                        rmx = fmaxf(rmx, r[v]);
                    double rs = 0;
                    for (int v = 0; v < md->V; v++)
                        rs += exp(r[v] - rmx);
                    double rlse = rmx + log(rs), k = 0;
                    for (int v = 0; v < md->V; v++) {
                        double pr = exp(r[v] - rlse);
                        if (pr > 1e-12)
                            k += pr * ((r[v] - rlse) - (l[v] - lse));
                    }
                    kl += k;
                    kls[nk++] = k;
                    rnll += rlse - r[t[j + 1]];
                    same += argmax(l, md->V) == argmax(r, md->V);
                }
            }
            fprintf(stderr, "chunk %d/%d ppl %.4f%s\n", ch + 1, nch, exp(nll / cnt), ref ? "" : "");
        }
        printf("{\"ppl\":%.5f,\"tokens\":%ld", exp(nll / cnt), cnt);
        if (ref) {
            qsort(kls, nk, 8, cmpd);
            printf(",\"ref_ppl\":%.5f,\"kl_mean\":%.6f,\"kl_p99\":%.6f,\"top1_same\":%.4f", exp(rnll / cnt),
                   kl / cnt, kls[(long)(nk * 0.99)], (double)same / cnt);
        }
        printf(",\"file_GB\":%.4f}\n", md->fsize / 1e9);
        return 0;
    }
    if (gen) {
        int n;
        int *tk = readtok(gen, &n);
        Buf *B = mkbuf(md, n);
        forward(md, B, tk, n, 0, logits, 0);
        int pos = n, tok = argmax(logits, md->V);
        B = mkbuf(md, 1);
        for (int i = 0; i < ngen; i++) {
            printf("%d ", tok);
            fflush(stdout);
            forward(md, B, &tok, 1, pos++, logits, 0);
            tok = argmax(logits, md->V);
        }
        printf("\n");
        return 0;
    }
    // bench: pp tokens prompt, then tg tokens generated one by one; reps runs, medians
    Buf *BP = mkbuf(md, pp), *BT = mkbuf(md, 1);
    int *tok = malloc(4 * pp);
    for (int i = 0; i < pp; i++)
        tok[i] = (i * 7919 + 13) % md->V;
    double tp[64], tt[64];
    forward(md, BP, tok, pp, 0, logits, 0); // warm-up
    for (int r = 0; r < reps; r++) {
        double a = now();
        forward(md, BP, tok, pp, 0, logits, 0);
        tp[r] = pp / (now() - a);
        int tk = argmax(logits, md->V);
        a = now();
        for (int i = 0; i < tg; i++) {
            forward(md, BT, &tk, 1, pp + i, logits, 0);
            tk = argmax(logits, md->V);
        }
        tt[r] = tg / (now() - a);
    }
    {
        double a = now();
        tmm = 0;
        forward(md, BP, tok, pp, 0, logits, 0);
        fprintf(stderr, "prof: pp %d tokens %.3fs, matmul %.3fs\n", pp, now() - a, tmm);
    }
    {
        double a = now();
        tmm = 0;
        int tk = 1;
        for (int i = 0; i < 4; i++)
            forward(md, BT, &tk, 1, pp + i, logits, 0);
        fprintf(stderr, "prof: 4 tg tokens %.3fs, matmul %.3fs", now() - a, tmm);
        if (S.on)
            fprintf(stderr, ", io wait total %.2fs, disk %.0f MB/s", S.iowait, S.iobytes / 1e6 / S.iosec);
        fprintf(stderr, "\n");
    }
    qsort(tp, reps, 8, cmpd);
    qsort(tt, reps, 8, cmpd);
    printf("{\"tier\":\"%s\",\"threads\":%d,\"file_GB\":%.4f,\"peak_rss_MB\":%ld,\"pp%d\":[%.2f,%.2f,%.2f],"
           "\"tg%d\":[%.3f,%.3f,%.3f]}\n",
           tier, nt, md->fsize / 1e9, rss_mb(), pp, tp[0], tp[reps / 2], tp[reps - 1], tg, tt[0],
           tt[reps / 2], tt[reps - 1]);
    return 0;
}
