// tests/kernels/dense_ops_parity.cpp - the dense stack's element-wise kernels (basalt/kernels/dense_ops.hpp) and the block
// drafters' windowed attention (gqa_window_attn) against CPU references in double precision, at the Qwen3.8-27B widths
// (5120 hidden, 17408 FFN) and its DFlash 2 drafter's (32 x 128 query heads, 8 KV heads, a 2048-cell window, groups of
// 16 channels, 16 candidates of rank 256), and Inkling 2's DSpark window (24 x 128 query heads, 8 KV heads, a block's
// shared 1,024-position window).  Prints max abs / rel error per kernel.  Exit 77 without a GPU.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

std::mt19937 rng(11);
std::normal_distribution<float> nd(0.f, 1.f);
cudaStream_t S;
int fails = 0;

template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaStreamSynchronize(S);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
std::vector<float> randn(size_t n, float sd = 1.f) {
    std::vector<float> v(n);
    for (auto& x : v) x = sd * nd(rng);
    return v;
}
void report(const char* what, const std::vector<float>& got, const std::vector<double>& want, double tol) {
    double a = 0, r = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double e = std::fabs(got[i] - want[i]);
        a = std::max(a, e);
        r = std::max(r, e / std::max(std::fabs(want[i]), 1e-3));
    }
    std::printf("%-22s max abs %.3g rel %.3g%s\n", what, a, r, a > tol ? "  FAIL" : "");
    if (a > tol) ++fails;
}
uint16_t bf(float f) {   // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float fb(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    cudaStreamCreate(&S);
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    const int H = 5120, FF = 17408, T = 8;
    {   // rms_norm_rows into a strided output
        auto x = randn((size_t) T * H), w = randn(H, 0.2f);
        for (auto& v : w) v += 1.0f;
        float *dx = up(x), *dw = up(w), *dy = nullptr;
        cudaMalloc(&dy, (size_t) T * 2 * H * 4);
        basalt::kernels::rms_norm_rows(dx, dw, dy, T, H, 1e-6f, S, 2 * H);
        auto y = down(dy, (size_t) T * 2 * H);
        std::vector<float> got;
        std::vector<double> want;
        for (int t = 0; t < T; ++t) {
            double ss = 0;
            for (int c = 0; c < H; ++c) ss += (double) x[(size_t) t * H + c] * x[(size_t) t * H + c];
            const double inv = 1.0 / std::sqrt(ss / H + 1e-6);
            for (int c = 0; c < H; ++c) {
                got.push_back(y[(size_t) t * 2 * H + c]);
                want.push_back(x[(size_t) t * H + c] * inv * w[c]);
            }
        }
        report("rms_norm_rows", got, want, 1e-4);
    }
    {   // swiglu_scaled with NVFP4 tensor scales
        auto g = randn((size_t) T * FF, 3.f), u = randn((size_t) T * FF, 3.f);
        std::vector<float> sg = {0.37f}, su = {1.9f};
        float *dg = up(g), *du = up(u), *dsg = up(sg), *dsu = up(su), *dh = nullptr;
        cudaMalloc(&dh, (size_t) T * FF * 4);
        basalt::kernels::swiglu_scaled(dg, du, dsg, dsu, dh, T, FF, FF, S);
        auto h = down(dh, (size_t) T * FF);
        std::vector<double> want(h.size());
        for (size_t i = 0; i < h.size(); ++i) {
            const double a = (double) g[i] * sg[0], b = (double) u[i] * su[0];
            want[i] = a / (1 + std::exp(-a)) * b;
        }
        report("swiglu_scaled", h, want, 1e-4);
        // swiglu_bf16: bitwise swiglu_scaled(sg=null, su=null) then to_bf16
        float* dh1 = nullptr;
        uint16_t *dhb = nullptr, *dhb_ref = nullptr;
        cudaMalloc(&dh1, (size_t) T * FF * 4);
        cudaMalloc(&dhb, (size_t) T * FF * 2);
        cudaMalloc(&dhb_ref, (size_t) T * FF * 2);
        basalt::kernels::swiglu_scaled(dg, du, nullptr, nullptr, dh1, T, FF, FF, S);
        basalt::kernels::to_bf16(dh1, dhb_ref, (int64_t) T * FF, S);
        basalt::kernels::swiglu_bf16(dg, du, dhb, T, FF, FF, S);
        auto hb = down(dhb, (size_t) T * FF), hb_ref = down(dhb_ref, (size_t) T * FF);
        const bool swiglu_bit = std::memcmp(hb.data(), hb_ref.data(), hb.size() * 2) == 0;
        std::printf("swiglu_bf16             %s\n", swiglu_bit ? "bitwise" : "FAIL");
        if (!swiglu_bit) ++fails;
        cudaFree(dh1); cudaFree(dhb); cudaFree(dhb_ref);
    }
    {   // bf16_rows_dot (the GDN gates' and the selector's projections)
        const int N = 96;
        auto x = randn((size_t) T * H);
        std::vector<uint16_t> w((size_t) N * H);
        for (auto& v : w) v = bf(0.02f * nd(rng));
        float* dx = up(x);
        uint16_t* dw = up(w);
        float* dy = nullptr;
        cudaMalloc(&dy, (size_t) T * N * 4);
        basalt::kernels::bf16_rows_dot(dx, dw, dy, T, N, H, S);
        auto y = down(dy, (size_t) T * N);
        std::vector<double> want(y.size());
        for (int t = 0; t < T; ++t)
            for (int n = 0; n < N; ++n) {
                double a = 0;
                for (int k = 0; k < H; ++k) a += (double) x[(size_t) t * H + k] * fb(w[(size_t) n * H + k]);
                want[(size_t) t * N + n] = a;
            }
        report("bf16_rows_dot", y, want, 3e-4);   // tf32 tensor cores: two-term x, but the mma accumulates below fp32
    }
    if (cc_major >= 9) {   // gdn_gating_proj against bf16_rows_dot + gdn_gates and a double reference, a 2,048-row chunk and a ragged one
        const int HV = 48, N = 2 * HV;
        std::vector<uint16_t> w((size_t) N * H);
        for (auto& v : w) v = bf(0.02f * nd(rng));
        auto dt = randn(HV, 0.5f), sa = randn(HV, 0.3f);
        for (auto& v : sa) v = -std::exp(v);
        uint16_t* dw = up(w);
        float *ddt = up(dt), *dsa = up(sa);
        for (const int Tc : {2048, 37}) {
            auto x = randn((size_t) Tc * H);
            for (size_t i = 0; i < x.size(); i += 97) x[i] *= 8.f;   // a few large activations
            float *dx = up(x), *dg = nullptr, *db = nullptr, *dab = nullptr, *dg0 = nullptr, *db0 = nullptr;
            cudaMalloc(&dg, (size_t) Tc * HV * 4);
            cudaMalloc(&db, (size_t) Tc * HV * 4);
            cudaMalloc(&dg0, (size_t) Tc * HV * 4);
            cudaMalloc(&db0, (size_t) Tc * HV * 4);
            cudaMalloc(&dab, (size_t) Tc * N * 4);
            basalt::kernels::gdn_gating_proj(dx, dw, ddt, dsa, dg, db, Tc, HV, H, S);
            basalt::kernels::bf16_rows_dot(dx, dw, dab, Tc, N, H, S);
            basalt::kernels::gdn_gates(dab, ddt, dsa, dg0, db0, Tc, S);
            auto g = down(dg, (size_t) Tc * HV), b = down(db, (size_t) Tc * HV), g0 = down(dg0, (size_t) Tc * HV),
                 b0 = down(db0, (size_t) Tc * HV);
            std::vector<float> gg, bb, gg0, bb0;
            std::vector<double> wg, wb;
            for (int t = 0; t < Tc; t += (Tc > 100 ? 7 : 1))
                for (int h = 0; h < HV; ++h) {
                    double a = 0, bs = 0;
                    for (int k = 0; k < H; ++k) {
                        a += (double) x[(size_t) t * H + k] * fb(w[(size_t) h * H + k]);
                        bs += (double) x[(size_t) t * H + k] * fb(w[(size_t) (HV + h) * H + k]);
                    }
                    const double v = a + dt[h];
                    wg.push_back((v > 20 ? v : std::log1p(std::exp(v))) * sa[h]);
                    wb.push_back(1.0 / (1.0 + std::exp(-bs)));
                    gg.push_back(g[(size_t) t * HV + h]); bb.push_back(b[(size_t) t * HV + h]);
                    gg0.push_back(g0[(size_t) t * HV + h]); bb0.push_back(b0[(size_t) t * HV + h]);
                }
            std::printf("T = %d  new kernel:\n", Tc);
            report("  gdn_gating_proj g", gg, wg, 3e-4);
            report("  gdn_gating_proj beta", bb, wb, 3e-5);
            std::printf("T = %d  old bf16_rows_dot + gdn_gates:\n", Tc);
            report("  old g", gg0, wg, 3e-4);
            report("  old beta", bb0, wb, 3e-5);
            if (Tc == 2048) {   // microbench
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                const int R = 200;
                for (int pass = 0; pass < 2; ++pass) {
                    cudaEventRecord(e0, S);
                    for (int r = 0; r < R; ++r) {
                        if (pass == 0) {
                            basalt::kernels::bf16_rows_dot(dx, dw, dab, Tc, N, H, S);
                            basalt::kernels::gdn_gates(dab, ddt, dsa, dg0, db0, Tc, S);
                        } else basalt::kernels::gdn_gating_proj(dx, dw, ddt, dsa, dg, db, Tc, HV, H, S);
                    }
                    cudaEventRecord(e1, S);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    std::printf("  bench T=2048 %s: %.1f us per call\n", pass ? "gdn_gating_proj" : "bf16_rows_dot + gdn_gates", 1e3 * ms / R);
                }
            }
        }
    } else {
        std::printf("gdn_gating_proj        skipped (cc_major=%d < 9)\n", cc_major);
    }
    {   // gdn_conv at a 2,048-row chunk: timing and its bandwidth (the fp32 traffic bound: a float4 variant gained 8% and was dropped)
        const int C = 10240, Tc = 2048;
        auto q = randn((size_t) Tc * C), cw = randn((size_t) C * 4, 0.5f), hh = randn((size_t) C * 3);
        float *dq = up(q), *dcw = up(cw), *dh = up(hh), *dout = nullptr;
        cudaMalloc(&dout, (size_t) Tc * C * 4);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0, S);
        for (int r = 0; r < 100; ++r) basalt::kernels::gdn_conv(dh, dq, dcw, dout, Tc, S);
        cudaEventRecord(e1, S);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        std::printf("  bench gdn_conv T=2048: %.1f us per call, %.0f GB/s\n", 1e3 * ms / 100, 2.0 * Tc * C * 4 / (ms / 100 * 1e-3) / 1e9);
    }
    {   // dyn_conv2: base + dynamic two-tap convolution along the block, 16-channel groups
        const int G = 16, groups = H / G, LD = 4 * groups;
        auto x = randn((size_t) T * H), dyn = randn((size_t) T * LD, 0.3f), base = randn(2 * (size_t) H, 0.5f);
        float *dx = up(x), *dd = up(dyn), *db = up(base), *dy = nullptr;
        cudaMalloc(&dy, (size_t) T * H * 4);
        basalt::kernels::dyn_conv2(dx, dd + 2 * groups, LD, db, dy, T, H, G, S);   // the second half, as `finish` reads
        auto y = down(dy, (size_t) T * H);
        std::vector<double> want(y.size());
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < H; ++c) {
                const float* dr = &dyn[(size_t) t * LD + 2 * groups];
                double a = ((double) base[c] + dr[c / G]) * x[(size_t) t * H + c];
                if (t > 0) a += ((double) base[H + c] + dr[groups + c / G]) * x[(size_t) (t - 1) * H + c];
                want[(size_t) t * H + c] = a;
            }
        report("dyn_conv2", y, want, 1e-5);
        // dyn_conv2_add: bitwise dyn_conv2 + add_scaled(null)
        auto res = randn((size_t) T * H);
        float *dref = up(res), *dadd = up(res);
        basalt::kernels::add_scaled(dref, dy, nullptr, (int64_t) T * H, S);
        basalt::kernels::dyn_conv2_add(dx, dd + 2 * groups, LD, db, dadd, T, H, G, S);
        auto vref = down(dref, (size_t) T * H), vadd = down(dadd, (size_t) T * H);
        const bool add_bit = std::memcmp(vadd.data(), vref.data(), vadd.size() * 4) == 0;
        std::printf("dyn_conv2_add           %s\n", add_bit ? "bitwise" : "FAIL");
        if (!add_bit) ++fails;
        // dyn_conv2_bf16: bitwise dyn_conv2 + to_bf16
        uint16_t *dy16 = nullptr, *dref16 = nullptr;
        cudaMalloc(&dy16, (size_t) T * H * 2);
        cudaMalloc(&dref16, (size_t) T * H * 2);
        basalt::kernels::to_bf16(dy, dref16, (int64_t) T * H, S);
        basalt::kernels::dyn_conv2_bf16(dx, dd + 2 * groups, LD, db, dy16, T, H, G, S);
        auto y16 = down(dy16, (size_t) T * H), ref16 = down(dref16, (size_t) T * H);
        const bool bf16_bit = std::memcmp(y16.data(), ref16.data(), y16.size() * 2) == 0;
        std::printf("dyn_conv2_bf16          %s\n", bf16_bit ? "bitwise" : "FAIL");
        if (!bf16_bit) ++fails;
        cudaFree(dref); cudaFree(dadd); cudaFree(dy16); cudaFree(dref16);
    }
    {   // dyn_conv2 multi-block (block_T = 8 over 3 blocks = 24 rows): bitwise identical to 3 separate 8-row calls
        const int BT = 8, NB = 3, TB = BT * NB, G = 16, groups = H / G, LD = 4 * groups;
        auto x = randn((size_t) TB * H), dyn = randn((size_t) TB * LD, 0.3f), base = randn(2 * (size_t) H, 0.5f);
        auto res = randn((size_t) TB * H);
        float *dx = up(x), *dd = up(dyn), *db = up(base);
        float *dadd_all = up(res), *dadd_one = up(res);
        uint16_t *dy16_all = nullptr, *dy16_one = nullptr;
        cudaMalloc(&dy16_all, (size_t) TB * H * 2);
        cudaMalloc(&dy16_one, (size_t) TB * H * 2);
        basalt::kernels::dyn_conv2_add(dx, dd + 2 * groups, LD, db, dadd_all, TB, H, G, S, BT);
        basalt::kernels::dyn_conv2_bf16(dx, dd + 2 * groups, LD, db, dy16_all, TB, H, G, S, BT);
        for (int b = 0; b < NB; ++b) {
            basalt::kernels::dyn_conv2_add(dx + (size_t) b * BT * H, dd + (size_t) b * BT * LD + 2 * groups, LD, db,
                                           dadd_one + (size_t) b * BT * H, BT, H, G, S);
            basalt::kernels::dyn_conv2_bf16(dx + (size_t) b * BT * H, dd + (size_t) b * BT * LD + 2 * groups, LD, db,
                                            dy16_one + (size_t) b * BT * H, BT, H, G, S);
        }
        auto va = down(dadd_all, (size_t) TB * H), vo = down(dadd_one, (size_t) TB * H);
        auto b16a = down(dy16_all, (size_t) TB * H), b16o = down(dy16_one, (size_t) TB * H);
        const bool ok_add = std::memcmp(va.data(), vo.data(), va.size() * 4) == 0;
        const bool ok_bf16 = std::memcmp(b16a.data(), b16o.data(), b16a.size() * 2) == 0;
        std::printf("dyn_conv2 block_T=8     add:%s bf16:%s\n", ok_add ? "bitwise" : "FAIL", ok_bf16 ? "bitwise" : "FAIL");
        if (!ok_add || !ok_bf16) ++fails;
        cudaFree(dadd_all); cudaFree(dadd_one); cudaFree(dy16_all); cudaFree(dy16_one);
    }
    {   // candidate_path against the same walk on the CPU
        const int V = 4096, R = 256, K = 16, P = 7;
        std::vector<uint16_t> pred((size_t) V * R), succ((size_t) V * R);
        for (auto& v : pred) v = bf(0.3f * nd(rng));
        for (auto& v : succ) v = bf(0.3f * nd(rng));
        auto h = randn((size_t) P * R, 0.3f);
        std::vector<float> lp((size_t) P * basalt::kernels::kLogprobStride, 0.f);
        for (int p = 0; p < P; ++p)
            for (int k = 0; k < K; ++k) {
                int32_t id = (int32_t) (rng() % V);
                std::memcpy(&lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], &id, 4);
                lp[(size_t) p * basalt::kernels::kLogprobStride + 3 + 2 * k] = -0.3f * k + 0.1f * nd(rng);
            }
        const int32_t anchor = 17;
        float *dlp = up(lp), *dh = up(h), *dconf = nullptr;
        uint16_t *dp = up(pred), *ds = up(succ);
        int32_t *da = up(std::vector<int32_t>{anchor}), *dids = nullptr;
        cudaMalloc(&dids, P * 4);
        cudaMalloc(&dconf, P * 4);
        basalt::kernels::candidate_path(dlp, basalt::kernels::kLogprobStride, K, dh, dp, ds, R, da, P, dids, dconf, {}, S);
        auto ids = down(dids, P);
        auto conf = down(dconf, P);
        int32_t prev = anchor;
        int differ = 0;
        std::vector<float> gc;
        std::vector<double> wc;
        for (int p = 0; p < P; ++p) {
            double best = -1e300, z = 0;
            int bk = 0;
            std::vector<double> sc(K);
            for (int k = 0; k < K; ++k) {
                int32_t c;
                std::memcpy(&c, &lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], 4);
                double d = 0;
                for (int r = 0; r < R; ++r) d += (double) fb(pred[(size_t) prev * R + r]) * h[(size_t) p * R + r] * fb(succ[(size_t) c * R + r]);
                sc[(size_t) k] = lp[(size_t) p * basalt::kernels::kLogprobStride + 3 + 2 * k] + d;
                if (sc[(size_t) k] > best) { best = sc[(size_t) k]; bk = k; }
            }
            for (double v : sc) z += std::exp(v - best);
            std::memcpy(&prev, &lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * bk], 4);
            differ += prev != ids[(size_t) p];
            prev = ids[(size_t) p];   // follow the GPU's path so one tie does not cascade
            gc.push_back(conf[(size_t) p]);
            wc.push_back(1.0 / z);
        }
        std::printf("candidate_path          picks differing from the CPU walk: %d of %d\n", differ, P);
        if (differ) ++fails;
        report("candidate_path conf", gc, wc, 1e-4);
        // the walk over precomputed pair scores against the walk alone: ids, conf and the draw's q bit for bit, argmax
        // and sampled, at both candidate counts, with missing candidates and a row of none
        {
            float* dpairs = nullptr;
            cudaMalloc(&dpairs, basalt::kernels::candidate_path_pair_floats(P, K) * 4);
            int32_t* dq_ids = nullptr;
            float* dq_p = nullptr;
            cudaMalloc(&dq_ids, (size_t) P * K * 4);
            cudaMalloc(&dq_p, (size_t) P * K * 4);
            int bad = 0, cases = 0;
            for (int top : {K, 16})
                for (int holes = 0; holes < 2; ++holes)
                    for (float temp : {0.0f, 0.8f}) {
                        std::vector<float> lp2 = lp;
                        if (holes) {   // a few missing candidates, row 3 without any
                            const int32_t none = -1;
                            for (int p = 0; p < P; ++p)
                                for (int k = 0; k < top; ++k)
                                    if (p == 3 || (k * 7 + p) % 5 == 0)
                                        std::memcpy(&lp2[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], &none, 4);
                        }
                        float* dlp2 = up(lp2);
                        basalt::kernels::CandidateDraw dr;
                        dr.temperature = temp;
                        dr.seed = 1234;
                        dr.pos0 = 99;
                        dr.q_ids = dq_ids;
                        dr.q_p = dq_p;
                        std::vector<int32_t> ri[2], rq[2];
                        std::vector<float> rc[2], rp[2];
                        for (int f = 0; f < 2; ++f) {
                            cudaMemset(dids, 0xff, P * 4);
                            cudaMemset(dconf, 0xff, P * 4);
                            cudaMemset(dq_ids, 0xff, (size_t) P * K * 4);
                            cudaMemset(dq_p, 0xff, (size_t) P * K * 4);
                            basalt::kernels::candidate_path(dlp2, basalt::kernels::kLogprobStride, top, dh, dp, ds, R, da, P,
                                                            dids, dconf, dr, S, f ? dpairs : nullptr);
                            ri[f] = down(dids, P);
                            rc[f] = down(dconf, P);
                            rq[f] = down(dq_ids, (size_t) P * top);
                            rp[f] = down(dq_p, (size_t) P * top);
                        }
                        const bool d = ri[0] != ri[1] || std::memcmp(rc[0].data(), rc[1].data(), P * 4) != 0 ||
                                       rq[0] != rq[1] || std::memcmp(rp[0].data(), rp[1].data(), rp[0].size() * 4) != 0;
                        if (d) std::printf("candidate_path pairs    top %d holes %d temperature %.1f: FAIL\n", top, holes, temp);
                        bad += d;
                        ++cases;
                        cudaFree(dlp2);
                    }
            std::printf("candidate_path pairs    cases differing from the walk alone: %d of %d\n", bad, cases);
            if (bad) ++fails;
            {   // more positions than a grid's height: with a pair buffer it takes the walk alone, the same picks
                const int LP = 65536, LT = 1, LR = 32;
                std::vector<float> lpl((size_t) LP * basalt::kernels::kLogprobStride, 0.f);
                for (int p = 0; p < LP; ++p) {
                    const int32_t id = (int32_t) (rng() % V);
                    std::memcpy(&lpl[(size_t) p * basalt::kernels::kLogprobStride + 2], &id, 4);
                    lpl[(size_t) p * basalt::kernels::kLogprobStride + 3] = 0.1f * nd(rng);
                }
                auto hl = randn((size_t) LP * LR, 0.3f);
                float *dlpl = up(lpl), *dhl = up(hl), *dcl = nullptr, *dpl = nullptr;
                int32_t* dil = nullptr;
                cudaMalloc(&dcl, (size_t) LP * 4);
                cudaMalloc(&dil, (size_t) LP * 4);
                cudaMalloc(&dpl, basalt::kernels::candidate_path_pair_floats(LP, LT) * 4);
                std::vector<int32_t> li[2];
                for (int f = 0; f < 2; ++f) {
                    cudaMemset(dil, 0xff, (size_t) LP * 4);
                    basalt::kernels::candidate_path(dlpl, basalt::kernels::kLogprobStride, LT, dhl, dp, ds, LR, da, LP, dil,
                                                    dcl, {}, S, f ? dpl : nullptr);
                    li[f] = down(dil, LP);
                }
                const bool d = cudaGetLastError() != cudaSuccess || li[0] != li[1];
                std::printf("candidate_path pairs    %d positions (past the grid height): %s\n", LP, d ? "FAIL" : "same picks");
                if (d) ++fails;
                cudaFree(dlpl);
                cudaFree(dhl);
                cudaFree(dcl);
                cudaFree(dil);
                cudaFree(dpl);
            }
            cudaFree(dq_ids);
            cudaFree(dq_p);
            cudaFree(dpairs);
        }
    }
    // gqa_window_attn: the DFlash 2 drafter's shape (8 non-causal rows over a 2048-cell window, each row its own), then
    // Inkling 2's DSpark (24 query heads, every row of the block in the anchor's 1,024-position window); both caches wrap
    struct WinCase {
        const char* name;
        int NH, W, CAP;
        int64_t pos;
        bool block;
    };
    for (const WinCase& wc : {WinCase{"gqa_window_attn", 32, 2048, 2048 + 256, 5000, false},
                              WinCase{"gqa_window_attn block", 24, 1025, 1088, 3000, true}}) {
        const int NH = wc.NH, NKV = 8, HD = 128, W = wc.W, CAP = wc.CAP, B = 8;
        const int64_t pos = wc.pos;
        std::vector<uint16_t> kc((size_t) CAP * NKV * HD), vc(kc.size());
        for (auto& v : kc) v = basalt::kernels::f16_from_f32(nd(rng));
        for (auto& v : vc) v = basalt::kernels::f16_from_f32(nd(rng));
        auto q = randn((size_t) B * NH * HD);
        float* dq = up(q);
        uint16_t *dk = up(kc), *dv = up(vc);
        float *dout = nullptr, *dscr = nullptr;
        cudaMalloc(&dout, (size_t) B * NH * HD * 4);
        cudaMalloc(&dscr, basalt::kernels::gqa_decode_scratch_floats(CAP, B, NH, HD) * 4);
        basalt::kernels::gqa_window_attn(dq, dk, dv, NH, NKV, HD, pos, B, pos + B, W, CAP, dscr, CAP, dout, S, wc.block);
        auto out = down(dout, (size_t) B * NH * HD);
        std::vector<double> want(out.size());
        for (int t = 0; t < B; ++t)
            for (int h = 0; h < NH; ++h) {
                const int kvh = h / (NH / NKV);
                const int64_t lo = pos + (wc.block ? 0 : t) - W + 1, hi = pos + B;
                std::vector<double> s;
                double mx = -1e300;
                for (int64_t p = lo; p < hi; ++p) {
                    double d = 0;
                    for (int i = 0; i < HD; ++i)
                        d += (double) q[((size_t) t * NH + h) * HD + i] * basalt::kernels::f32_from_f16(kc[(((size_t) (p % CAP)) * NKV + kvh) * HD + i]);
                    s.push_back(d / std::sqrt((double) HD));
                    mx = std::max(mx, s.back());
                }
                double l = 0;
                for (auto& v : s) { v = std::exp(v - mx); l += v; }
                for (int i = 0; i < HD; ++i) {
                    double a = 0;
                    for (size_t j = 0; j < s.size(); ++j)
                        a += s[j] * basalt::kernels::f32_from_f16(vc[(((size_t) ((lo + (int64_t) j) % CAP)) * NKV + kvh) * HD + i]);
                    want[((size_t) t * NH + h) * HD + i] = a / l;
                }
            }
        report(wc.name, out, want, 2e-4);
        cudaFree(dq);
        cudaFree(dk);
        cudaFree(dv);
        cudaFree(dout);
        cudaFree(dscr);
    }
    {   // f32_rows_dot: K % 32 != 0 fallback (K = 48, K % 16 == 0) and T = 1023, 1024, 3072 dispatch boundaries
        for (const int TR : {65, 1024}) {
            const int NR = 67, KR = 48;
            auto x = randn((size_t) TR * KR), w = randn((size_t) NR * KR, 0.2f);
            float *dx = up(x), *dw = up(w), *dy = nullptr;
            cudaMalloc(&dy, (size_t) TR * NR * 4);
            basalt::kernels::f32_rows_dot(dx, dw, dy, TR, NR, KR, S);
            auto y = down(dy, (size_t) TR * NR);
            std::vector<double> want(y.size());
            for (int r = 0; r < TR; ++r)
                for (int n = 0; n < NR; ++n) {
                    double acc = 0;
                    for (int k = 0; k < KR; ++k) acc += (double) x[(size_t) r * KR + k] * w[(size_t) n * KR + k];
                    want[(size_t) r * NR + n] = acc;
                }
            report(TR == 65 ? "f32_rows_dot K=48" : "f32_rows_dot K=48 1K", y, want, 1e-4);
            cudaFree(dx);
            cudaFree(dw);
            cudaFree(dy);
        }
        {
            const int TMAX = 3072, NR = 130, KR = 64;
            auto x = randn((size_t) TMAX * KR), w = randn((size_t) NR * KR, 0.2f);
            float *dx = up(x), *dw = up(w), *dy_1023 = nullptr, *dy_1024 = nullptr, *dy_3072 = nullptr;
            cudaMalloc(&dy_1023, (size_t) 1023 * NR * 4);
            cudaMalloc(&dy_1024, (size_t) 1024 * NR * 4);
            cudaMalloc(&dy_3072, (size_t) TMAX * NR * 4);
            basalt::kernels::f32_rows_dot(dx, dw, dy_1023, 1023, NR, KR, S);
            basalt::kernels::f32_rows_dot(dx, dw, dy_1024, 1024, NR, KR, S);
            basalt::kernels::f32_rows_dot(dx, dw, dy_3072, TMAX, NR, KR, S);
            auto y1023 = down(dy_1023, (size_t) 1023 * NR);
            auto y1024 = down(dy_1024, (size_t) 1024 * NR);
            auto y3072 = down(dy_3072, (size_t) TMAX * NR);
            auto cpu_check = [&](const char* label, const std::vector<float>& yv, const std::vector<int>& rows) {
                std::vector<double> want;
                std::vector<float> got;
                for (const int r : rows)
                    for (int n = 0; n < NR; ++n) {
                        double acc = 0;
                        for (int k = 0; k < KR; ++k) acc += (double) x[(size_t) r * KR + k] * w[(size_t) n * KR + k];
                        want.push_back(acc);
                        got.push_back(yv[(size_t) r * NR + n]);
                    }
                report(label, got, want, 1e-4);
            };
            cpu_check("f32_rows_dot T=1023", y1023, {0, 15, 16, 1008, 1022});
            cpu_check("f32_rows_dot T=1024", y1024, {0, 31, 32, 992, 1022, 1023});
            cpu_check("f32_rows_dot T=3072", y3072, {0, 47, 48, 1022, 1023, 1024, 3024, 3071});
            const bool bit_1023 = std::memcmp(y1023.data(), y3072.data(), y1023.size() * 4) == 0;
            const bool bit_1024 = std::memcmp(y1024.data(), y3072.data(), y1024.size() * 4) == 0;
            std::printf("f32_rows_dot tiles    T=1023/1024/3072 %s\n", (bit_1023 && bit_1024) ? "bitwise" : "FAIL");
            if (!(bit_1023 && bit_1024)) ++fails;
            cudaFree(dx);
            cudaFree(dw);
            cudaFree(dy_1023);
            cudaFree(dy_1024);
            cudaFree(dy_3072);
        }
    }
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
