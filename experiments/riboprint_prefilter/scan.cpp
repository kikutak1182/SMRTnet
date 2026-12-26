// One query at a time. Compile without fast-math. Inputs are checked by index.py.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {
constexpr int D = 256;
// Bounds FP32 dot and interval evaluation error for the validated inputs.
constexpr float guard = 0.0001f;
using Hit = std::pair<float, int>;  // score, negative catalog row (smaller row wins ties)
using Better = std::greater<Hit>;

struct Top {
    std::vector<Hit> hits;
    int k;
    explicit Top(int k) : k(k) { hits.reserve(k); }
    float cutoff() const {
        return int(hits.size()) < k ? -std::numeric_limits<float>::infinity()
                                    : hits.front().first;
    }
    void add(float score, int id) {
        Hit item(score, -id);
        if (int(hits.size()) == k) {
            if (item <= hits.front()) return;
            std::pop_heap(hits.begin(), hits.end(), Better{});
            hits.back() = item;
        } else {
            hits.push_back(item);
        }
        std::push_heap(hits.begin(), hits.end(), Better{});
    }
};

inline float inner(const float* x, const float* q) {
#ifdef __AVX512F__
    __m512 a = _mm512_setzero_ps(), b = a, c = a, d = a;
    for (int j = 0; j < D; j += 64) {
        a = _mm512_fmadd_ps(_mm512_loadu_ps(x+j), _mm512_loadu_ps(q+j), a);
        b = _mm512_fmadd_ps(_mm512_loadu_ps(x+j+16), _mm512_loadu_ps(q+j+16), b);
        c = _mm512_fmadd_ps(_mm512_loadu_ps(x+j+32), _mm512_loadu_ps(q+j+32), c);
        d = _mm512_fmadd_ps(_mm512_loadu_ps(x+j+48), _mm512_loadu_ps(q+j+48), d);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a,b), _mm512_add_ps(c,d)));
#else
    float sum = 0;
    for (int j = 0; j < D; ++j) sum += x[j] * q[j];
    return sum;
#endif
}

// p is the D by D query transform. Null means identity.
struct Query {
    uint8_t code[D];
    float scale, tail, err, decoded;
    Query(const float* q, const double* p, int w) {
        double z[D] = {}, tail2 = 0;
        for (int j = 0; j < D; ++j) {
            double u = q[j];
            if (p) {
                for (int t = 0; t < D; ++t) z[t] += u * p[j*D+t];
            } else {
                z[j] = u;
            }
        }
        double mx = 0;
        for (int t = 0; t < w; ++t) {
            mx = std::max(mx, std::abs(z[t]));
        }
        for (int t = w; t < D; ++t) tail2 += z[t]*z[t];
        tail = std::sqrt(tail2);
        scale = std::max(mx / 127., 1.e-20);
        double e2 = 0, h2 = 0;
        for (int t = 0; t < w; ++t) {
            int v = int(std::nearbyint(z[t] / scale));
            code[t] = v + 128;
            double h = double(scale) * v, e = z[t] - h;
            e2 += e*e;
            h2 += h*h;
        }
        err = std::sqrt(e2);
        decoded = std::sqrt(h2);
    }
};

// Layout is [block of 16 rows, group of 4 coordinates, row, coordinate].
// stats contains scale, projection norm, residual norm, quantization error,
// and a correction for converting signed query bytes to unsigned.
void scan(int n, int w, const int8_t* x, const float* stats, const Query& q,
          Top& pilot, float* upper) {
    const int stride = ((n+15)/16)*16;
    for (int i = 0; i < n; i += 16, x += 16*w) {
        const float* a = stats + i;
        alignas(64) float score[16];
#ifdef __AVX512VNNI__
        __m512i sum = _mm512_setzero_si512();
        for (int j = 0; j < w; j += 4) {
            int word;
            std::memcpy(&word, q.code+j, 4);
            sum = _mm512_dpbusd_epi32(sum, _mm512_set1_epi32(word),
                                      _mm512_loadu_si512(x+16*j));
        }
        auto dot = _mm512_sub_ps(_mm512_cvtepi32_ps(sum), _mm512_loadu_ps(a+4*stride));
        auto s = _mm512_mul_ps(dot, _mm512_mul_ps(_mm512_loadu_ps(a), _mm512_set1_ps(q.scale)));
        if (upper) {
            auto bound = _mm512_add_ps(s, _mm512_set1_ps(guard));
            bound = _mm512_fmadd_ps(_mm512_loadu_ps(a+stride), _mm512_set1_ps(q.err), bound);
            bound = _mm512_fmadd_ps(_mm512_loadu_ps(a+2*stride), _mm512_set1_ps(q.tail), bound);
            bound = _mm512_fmadd_ps(_mm512_loadu_ps(a+3*stride), _mm512_set1_ps(q.decoded), bound);
            _mm512_storeu_ps(upper+i, bound);
        }
        // Blocks are visited in ID order. A later tie cannot improve the pilot.
        if (!_mm512_cmp_ps_mask(s, _mm512_set1_ps(pilot.cutoff()), _CMP_GT_OQ)) continue;
        _mm512_store_ps(score, s);
#else
        for (int t = 0; t < 16; ++t) {
            int sum = 0;
            for (int j = 0; j < w; j += 4)
                for (int h = 0; h < 4; ++h) sum += q.code[j+h] * x[16*j+4*t+h];
            score[t] = (sum - a[t+4*stride]) * (a[t]*q.scale);
            if (upper) upper[i+t] = score[t] + guard + a[t+stride]*q.err +
                a[t+2*stride]*q.tail + a[t+3*stride]*q.decoded;
        }
#endif
        for (int t = 0; t < 16 && i+t < n; ++t) pilot.add(score[t], i+t);
    }
}
}  // namespace

extern "C" int rp_vnni() {
#ifdef __AVX512VNNI__
    return 1;
#else
    return 0;
#endif
}

// budget = -1 for exhaustive, 0 for certified, or a fixed shortlist >= k.
// Return the number of full dots and optionally their row IDs for auditing.
extern "C" int rp_search(int n, int w, int k, int budget, const float* x,
                         const float* q, const double* p, const int8_t* codes,
                         const float* stats, float* scores, int32_t* ids,
                         int32_t* audit) {
    try {
        Top best(k);
        int count = 0;
        auto refine = [&](int i) {
            best.add(inner(x+size_t(i)*D, q), i);
            if (audit) audit[count] = i;
            ++count;
        };
        if (budget < 0) {
            for (int i = 0; i < n; ++i) refine(i);
        } else {
            Top pilot(budget ? budget : k);
            std::vector<float> upper(budget ? 0 : ((n+15)/16)*16);
            scan(n, w, codes, stats, Query(q, p, w), pilot, budget ? nullptr : upper.data());
            for (auto hit : pilot.hits) {
                int i = -hit.second;
                refine(i);
                if (!budget) upper[i] = -std::numeric_limits<float>::infinity();
            }
            if (!budget) {
                for (int i = 0; i < n; ++i)
                    if (upper[i] >= best.cutoff()) refine(i);
            }
        }
        std::sort_heap(best.hits.begin(), best.hits.end(), Better{});
        for (int i = 0; i < k; ++i) {
            scores[i] = best.hits[i].first;
            ids[i] = -best.hits[i].second;
        }
        return count;
    } catch (...) { return -1; }
}
