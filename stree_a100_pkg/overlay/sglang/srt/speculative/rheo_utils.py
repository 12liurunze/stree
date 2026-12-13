"""RheoSampling draft trees + lossless tree verification for EAGLE/MTP sampling decode.

Draft side (every tree node, m fixed head tokens):
  children = [top-1..top-m of q, Y ~ q_T, fills], q_T = tempered draft tail over the draft top-S without the head
  (q_T(x) ∝ q(x)^(1/T)), fills = best tail tokens other than Y. Y's tree score is the Y-independent proxy
  min(q(x_m), 1 - sum_{i<m} q(x_i)), so whether Y survives the dynamic-tree pruning never depends on its value.
  `rheo_pool` is CUDA-graph capturable (RNG through exponential_ on the default generator).

Verify side (`rheo_verify`, one CUDA block per request):
  token:     per node, test the sampled child Y with min(1, R(Y)/q_T(Y)) then the fixed children as point masses
             against the running residual R (recursive rejection sampling); descend on the first acceptance.
  traversal: generalized traversal verification over the same mixed tree (sequence-level, bottom-up). Child weight
             w_c = min(w R(c)/Q(c), 1) with Q = q_T for Y and Q = delta for a fixed child; after a child's subtree is
             rejected the parent's residual becomes S = relu(w R - Q), R = S/|S|, w = |S|/(|S| + 1 - w).
  Pruned Y is skipped (pruning is Y-independent). Residual per node is kept as c * p outside the node's pool M
  (draft top-S) plus explicit values on M.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

_EXT = None


def rheo_pool(vals: torch.Tensor, ids: torch.Tensor, k: int, m: int, temps: torch.Tensor):
    """vals/ids: (R, S) draft top-S (descending). temps: (R,) target temperatures.

    Returns out_p (R, k) tree scores, out_i (R, k) child tokens, qt (R, S) tempered tail law on pool positions
    (0 on the head), j (R,) tail index of the sampled Y.
    """
    vals = vals.float()
    tail_log = vals[:, m:].clamp_min(1e-30).log() / temps.float().clamp_min(1e-5).unsqueeze(1)
    q_tail = torch.softmax(tail_log, dim=-1)
    e = torch.empty_like(q_tail).exponential_()
    j = (q_tail / e).argmax(dim=-1)
    tail_ids = ids[:, m:]
    y = tail_ids.gather(1, j.unsqueeze(1))
    nf = k - m - 1
    ar = torch.arange(nf, device=vals.device).unsqueeze(0)
    kf = ar + (ar >= j.unsqueeze(1)).to(ar.dtype)
    fill_i = tail_ids.gather(1, kf)
    fill_p = vals[:, m:].gather(1, kf)
    if m > 0:
        prox = torch.minimum(vals[:, m - 1], 1.0 - vals[:, :m].sum(1))
    else:
        prox = vals[:, 0] * (1 + 1e-6)
    out_p = torch.cat([vals[:, :m], prox.unsqueeze(1), fill_p], dim=1)
    out_i = torch.cat([ids[:, :m], y, fill_i], dim=1)
    qt = torch.cat([torch.zeros_like(vals[:, :m]), q_tail], dim=1)
    return out_p, out_i, qt, j


class RheoRound:
    """Pools of one draft round. Rows: [root (bs)] + [step s>=1: (bs*K) rows each]."""

    __slots__ = ("ids", "qt", "j", "tsi", "k", "m", "bs")

    def __init__(self, ids, qt, j, tsi, k, m, bs):
        self.ids, self.qt, self.j, self.tsi, self.k, self.m, self.bs = ids, qt, j, tsi, k, m, bs


_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

// v2: one fused kernel per verify. Tree metadata (slot/step/beam -> pool row, sampled-slot position), the
// gathers of the target probs on each node's pool, the coins, and the bonus draw outside the pool are all done
// in-kernel (counter-based RNG), so the verify adds a single launch on top of the stock target softmax.

#define DMAX 16
#define SMAX 256
#define NMAX 64
#define HS 512
#define NT 256
#define ACT_PUSH 1
#define ACT_UPD 2
#define ACT_POP 3
#define ACT_FIN 4

__device__ __forceinline__ unsigned long long mix64(unsigned long long z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
__device__ __forceinline__ float u01(unsigned long long seed, unsigned long long a, unsigned long long b) {
  unsigned long long z = mix64(seed ^ mix64(a * 0x100000001b3ULL + b));
  return ((float)(z >> 41) + 0.5f) * (1.0f / 8388608.0f);  // (0, 1): max 1 - 2^-24, exact in fp32
}

// Exp(1) for Gumbel-max keys p / E: accurate logf (__logf is ~0 or positive near 1) and E > 0 strictly.
__device__ __forceinline__ float exp1(float u) { return fmaxf(-logf(u), 1e-30f); }

__device__ __forceinline__ float block_sum(float v, float* red) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) red[wid] = v;
  __syncthreads();
  float s = 0.f;
  for (int i = 0; i < (int)(blockDim.x >> 5); ++i) s += red[i];
  __syncthreads();
  return s;
}

__global__ void __launch_bounds__(NT) rheo_verify_v2_kernel(
    const int64_t* __restrict__ tsi, const int64_t* __restrict__ pool_ids, const float* __restrict__ pool_qt,
    const int64_t* __restrict__ pool_j, const int64_t* __restrict__ cand, const int64_t* __restrict__ ridx,
    const int64_t* __restrict__ nxt, const int64_t* __restrict__ sib, const float* __restrict__ tp,
    const int64_t* __restrict__ seedp, int32_t* __restrict__ predicts, int32_t* __restrict__ accept_index,
    int32_t* __restrict__ accept_num, int32_t* __restrict__ fin_info, unsigned long long* __restrict__ best64,
    int N, int S, int D, int K, int m, int bs, int64_t V, int gtv) {
  const int b = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ float r[DMAX][SMAX];
  __shared__ float red[32];
  __shared__ float s_key[32];
  __shared__ int s_tok[32];
  __shared__ int s_isy[NMAX], s_cpos[NMAX], s_prow[NMAX], s_npool[NMAX];
  __shared__ int s_node[DMAX], s_iter[DMAX], s_pass[DMAX];
  __shared__ float s_w[DMAX], s_c[DMAX], s_outm[DMAX];
  __shared__ int s_d, s_act, s_ch, s_coin, s_done, s_out, s_tok_fin;
  __shared__ float s_wc;
  __shared__ int htab[HS];
  const unsigned long long seed = (unsigned long long)seedp[0];
  const int64_t base = (int64_t)b * N;
  const int64_t* nx = nxt + base;
  const int64_t* sb = sib + base;
  const int64_t* ri = ridx + base;
  const int64_t* cd = cand + base;
  const int KK = K * K;

  // ---- tree metadata
  for (int p = tid; p < N; p += nt) {
    if (p == 0) { s_isy[0] = 0; s_cpos[0] = 0; s_prow[0] = -1; continue; }
    const int64_t f = tsi[(int64_t)b * (N - 1) + p - 1];
    const int slot = (int)(f % K);
    int prow;
    if (f < K) prow = b;
    else {
      const int64_t g = f - K;
      const int step = 1 + (int)(g / KK), beam = (int)((g % KK) / K);
      prow = bs + (step - 1) * bs * K + b * K + beam;
    }
    const int jv = (int)pool_j[prow];
    const int kf = slot - m - 1;
    s_isy[p] = slot == m && jv >= 0;
    s_cpos[p] = jv < 0 ? slot : (slot < m ? slot : (slot == m ? m + jv : m + kf + (kf >= jv ? 1 : 0)));
    s_prow[p] = prow;
  }
  __syncthreads();
  for (int v = tid; v < N; v += nt) {
    const int fc = (int)nx[v];
    s_npool[v] = fc >= 0 ? s_prow[fc] : -1;
  }
  if (tid == 0) {
    s_d = 0; s_node[0] = 0; s_w[0] = 1.f; s_c[0] = 1.f; s_iter[0] = (int)nx[0]; s_pass[0] = 0;
    s_coin = 0; s_done = 0;
  }
  __syncthreads();

  // load node v into level d: r = p_v on its pool, outside mass = 1 - sum
  auto load_node = [&](int d, int v) {
    const int pr = s_npool[v];
    const float* row = tp + (base + v) * V;
    float part = 0.f;
    for (int t = tid; t < S; t += nt) {
      float x = pr >= 0 ? row[pool_ids[(int64_t)pr * S + t]] : 0.f;
      r[d][t] = x;
      part += x;
    }
    const float s = block_sum(part, red);
    if (tid == 0) s_outm[d] = pr >= 0 ? fmaxf(1.f - s, 0.f) : 1.f;
  };
  auto coin = [&](int b_) -> float {
    float u = u01(seed, (unsigned long long)b_, 0x7fffffffULL + (unsigned long long)s_coin);
    s_coin++;
    return u;
  };

  load_node(0, 0);
  __syncthreads();
  const int max_it = 4 * N + 8;
  for (int it = 0; it < max_it; ++it) {
    if (s_done) break;
    if (tid == 0) {
      int d = s_d, v = s_node[d], ch = -1;
      if (d < D - 1 && d < DMAX - 1) {
        int iter = s_iter[d], pass = s_pass[d];
        while (true) {
          while (iter != -1 && (pass == 0 ? (s_isy[iter] == 0) : (s_isy[iter] != 0))) iter = (int)sb[iter];
          if (iter != -1 || pass == 1) break;
          pass = 1; iter = (int)nx[v];
        }
        if (iter != -1) { ch = iter; s_iter[d] = (int)sb[iter]; s_pass[d] = pass; }
        else { s_iter[d] = -1; s_pass[d] = 1; }
      }
      if (ch >= 0) {
        const int i = s_cpos[ch];
        const float R = r[d][i];
        const float Q = s_isy[ch] ? pool_qt[(int64_t)s_npool[v] * S + i] : 1.f;
        const float wc = Q > 0.f ? fminf(s_w[d] * R / Q, 1.f) : 0.f;
        s_ch = ch;
        if (gtv) { s_act = ACT_PUSH; s_wc = wc; }
        else {
          const float u = coin(b);
          if (u < wc) { s_act = ACT_PUSH; s_wc = 1.f; } else { s_act = ACT_UPD; }
        }
      } else {
        const float u = coin(b);
        s_act = (u < s_w[d] || d == 0) ? ACT_FIN : ACT_POP;
      }
    }
    __syncthreads();
    const int act = s_act, d = s_d;
    if (act == ACT_PUSH) {
      const int ch = s_ch;
      load_node(d + 1, ch);
      if (tid == 0) {
        s_d = d + 1; s_node[d + 1] = ch; s_w[d + 1] = s_wc; s_c[d + 1] = 1.f;
        s_iter[d + 1] = (int)nx[ch]; s_pass[d + 1] = 0;
      }
    } else if (act == ACT_UPD || act == ACT_POP) {
      const int L = act == ACT_POP ? d - 1 : d;
      const int ch = act == ACT_POP ? s_node[d] : s_ch;
      const int v = s_node[L];
      const float w = s_w[L], c = s_c[L];
      const int y = s_isy[ch], i = s_cpos[ch];
      const float* qv = pool_qt + (int64_t)s_npool[v] * S;
      float part = 0.f;
      for (int t = tid; t < S; t += nt) {
        float x = w * r[L][t];
        if (y) x = fmaxf(x - qv[t], 0.f); else if (t == i) x = 0.f;
        part += x;
      }
      const float s = block_sum(part, red) + w * c * s_outm[L];
      if (s > 1e-30f) {
        const float inv = 1.f / s;
        for (int t = tid; t < S; t += nt) {
          float x = w * r[L][t];
          if (y) x = fmaxf(x - qv[t], 0.f); else if (t == i) x = 0.f;
          r[L][t] = x * inv;
        }
        if (tid == 0) { s_c[L] = w * c * inv; s_w[L] = s / (s + 1.f - w); s_d = L; }
      } else if (tid == 0) {
        s_w[L] = 0.f; s_iter[L] = -1; s_pass[L] = 1; s_d = L;
      }
    } else if (act == ACT_FIN) {
      const int v = s_node[d];
      const int pr = s_npool[v];
      if (tid == 0) {
        const float A = fmaxf(s_c[d] * s_outm[d], 0.f);
        float tot = A;
        for (int t = 0; t < S; ++t) tot += r[d][t];
        float u = coin(b) * tot;
        s_out = 1;
        if (!(u < A)) {
          u -= A;
          float acc = 0.f; int last = -1, pick = -1;
          for (int t = 0; t < S; ++t) {
            const float x = r[d][t];
            if (x > 0.f) { last = t; acc += x; if (u < acc) { pick = t; break; } }
          }
          if (pick < 0) pick = last;
          if (pick >= 0) { s_out = 0; s_tok_fin = (int)pool_ids[(int64_t)pr * S + pick]; }
        }
      }
      __syncthreads();
      if (tid == 0) {
        // fin_info[b] = (node v, pool row, predicts slot) when the bonus must come from outside the pool
        fin_info[b * 3 + 0] = s_out ? v : -1;
        fin_info[b * 3 + 1] = pr;
        fin_info[b * 3 + 2] = (int)ri[s_node[d]];
        best64[b] = 0ULL;
        if (s_out) s_tok_fin = (int)cd[0];  // placeholder, overwritten by rheo_outside_finish
      }
      if (tid == 0) {
        for (int j = 0; j <= d; ++j) accept_index[(int64_t)b * D + j] = (int)ri[s_node[j]];
        for (int j = 0; j < d; ++j) predicts[ri[s_node[j]]] = (int)cd[s_node[j + 1]];
        predicts[ri[s_node[d]]] = s_tok_fin;
        accept_num[b] = d;
        s_done = 1;
      }
    }
    __syncthreads();
  }
  if (tid == 0 && !s_done) {  // unreachable safety net
    accept_index[(int64_t)b * D] = (int)ri[0];
    predicts[ri[0]] = (int)cd[0];
    accept_num[b] = 0;
    fin_info[b * 3 + 0] = -1;
  }
}

// Gumbel-max (argmax p/E) over the vocab outside the final node's pool, split over many blocks.
#define CHUNK 4096
__global__ void __launch_bounds__(NT) rheo_outside_kernel(
    const int64_t* __restrict__ pool_ids, const float* __restrict__ tp, const int64_t* __restrict__ seedp,
    const int32_t* __restrict__ fin_info, unsigned long long* __restrict__ best64, int N, int S, int64_t V) {
  const int64_t nchunk = (V + CHUNK - 1) / CHUNK;
  const int b = (int)(blockIdx.x / nchunk), tid = threadIdx.x;
  const int64_t chunk = blockIdx.x % nchunk;
  const int v = fin_info[b * 3 + 0];
  if (v < 0) return;
  const int pr = fin_info[b * 3 + 1];
  __shared__ int htab[HS];
  __shared__ unsigned long long s_best[NT / 32];
  for (int h = tid; h < HS; h += NT) htab[h] = -1;
  __syncthreads();
  if (pr >= 0) {
    for (int t = tid; t < S; t += NT) {
      const int id = (int)pool_ids[(int64_t)pr * S + t];
      unsigned int h = ((unsigned int)id * 2654435761u) & (HS - 1);
      while (atomicCAS(&htab[h], -1, id) != -1) h = (h + 1) & (HS - 1);
    }
  }
  __syncthreads();
  const unsigned long long seed = (unsigned long long)seedp[0];
  const unsigned long long ka = ((unsigned long long)b << 8) | (unsigned long long)v;
  const float* row = tp + ((int64_t)b * N + v) * V;
  const int64_t x0 = chunk * CHUNK;
  const int64_t x1 = min(x0 + CHUNK, V);
  unsigned long long best = 0ULL;
  for (int64_t x = x0 + tid; x < x1; x += NT) {
    const float p = row[x];
    if (!(p > 0.f)) continue;
    if (pr >= 0) {
      unsigned int h = ((unsigned int)x * 2654435761u) & (HS - 1);
      bool inM = false;
      while (true) {
        const int e = htab[h];
        if (e == (int)x) { inM = true; break; }
        if (e == -1) break;
        h = (h + 1) & (HS - 1);
      }
      if (inM) continue;
    }
    const float key = p / exp1(u01(seed, ka, (unsigned long long)x));
    const unsigned long long pk = ((unsigned long long)__float_as_uint(key) << 32) | (unsigned long long)(unsigned int)x;
    best = pk > best ? pk : best;
  }
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned long long ob = __shfl_xor_sync(0xffffffff, best, o);
    best = ob > best ? ob : best;
  }
  if ((tid & 31) == 0) s_best[tid >> 5] = best;
  __syncthreads();
  if (tid == 0) {
    unsigned long long bb = 0ULL;
    for (int w = 0; w < NT / 32; ++w) bb = s_best[w] > bb ? s_best[w] : bb;
    if (bb) atomicMax(best64 + b, bb);
  }
}

__global__ void rheo_outside_finish(const int32_t* __restrict__ fin_info, const unsigned long long* __restrict__ best64,
                                    int32_t* __restrict__ predicts, int bs) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= bs || fin_info[b * 3 + 0] < 0) return;
  const unsigned long long bb = best64[b];
  if (bb) predicts[fin_info[b * 3 + 2]] = (int)(bb & 0xffffffffULL);
}

// Fused Rheo pool (graph-capturable): one block per draft row over its top-S. Writes the tree scores/tokens, the
// tempered tail law qt (0 on the head), the sampled tail index j and the pool ids into the round buffers.
// RNG: counter-based on (*ctr, row, t); the caller bumps *ctr after each launch (ctr.add_(1) is capturable).
__global__ void __launch_bounds__(128) rheo_pool_kernel(
    const float* __restrict__ vals, const int64_t* __restrict__ ids, const float* __restrict__ temps, int rep,
    const int64_t* __restrict__ ctr, float* __restrict__ out_p, int64_t* __restrict__ out_i,
    int64_t* __restrict__ ids_buf, float* __restrict__ qt_buf, int64_t* __restrict__ j_buf, int S, int K, int m,
    float adapt_c, int hedge) {
  const int row = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ float red[32];
  __shared__ unsigned long long s_best[4];
  __shared__ float s_max, s_sum;
  __shared__ int s_j;
  const float* v = vals + (int64_t)row * S;
  const int64_t* id = ids + (int64_t)row * S;
  const float invT = 1.f / fmaxf(temps[row / rep], 1e-5f);
  const unsigned long long seed = mix64((unsigned long long)ctr[0] ^ 0x5bd1e995ULL);
  // pass 1: max of tempered log-probs over the tail
  float mx = -INFINITY;
  for (int t = m + tid; t < S; t += nt) mx = fmaxf(mx, __logf(fmaxf(v[t], 1e-30f)) * invT);
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
  if ((tid & 31) == 0) red[tid >> 5] = mx;
  __syncthreads();
  if (tid == 0) { float a = -INFINITY; for (int w = 0; w < (nt >> 5); ++w) a = fmaxf(a, red[w]); s_max = a; }
  __syncthreads();
  const float M = s_max;
  float part = 0.f;
  for (int t = m + tid; t < S; t += nt) part += __expf(__logf(fmaxf(v[t], 1e-30f)) * invT - M);
  const float tot = block_sum(part, red);
  // pass 2: qt, Gumbel-max sample of the tail index, copy ids
  unsigned long long best = 0ULL;
  for (int t = tid; t < S; t += nt) {
    ids_buf[(int64_t)row * S + t] = id[t];
    if (t < m) { qt_buf[(int64_t)row * S + t] = 0.f; continue; }
    const float q = __expf(__logf(fmaxf(v[t], 1e-30f)) * invT - M) / tot;
    qt_buf[(int64_t)row * S + t] = q;
    if (q > 0.f) {
      const float key = q / exp1(u01(seed, (unsigned long long)row, (unsigned long long)t));
      const unsigned long long pk = ((unsigned long long)__float_as_uint(key) << 32) | (unsigned long long)(t - m);
      best = pk > best ? pk : best;
    }
  }
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned long long ob = __shfl_xor_sync(0xffffffff, best, o);
    best = ob > best ? ob : best;
  }
  if ((tid & 31) == 0) s_best[tid >> 5] = best;
  __syncthreads();
  // adaptive gate (draft-only, Y-independent): no sampled slot when the tempered draft mass beyond the top-K is
  // below adapt_c times the K-th token's -> plain top-K children (j = -1).
  bool noy = false;
  if (adapt_c > 0.f && K <= S) {
    const float lk = __logf(fmaxf(v[K - 1], 1e-30f));
    float pt = 0.f;
    for (int t = K + tid; t < S; t += nt) pt += __expf((__logf(fmaxf(v[t], 1e-30f)) - lk) * invT);
    noy = block_sum(pt, red) < adapt_c;
  }
  if (tid == 0) {
    unsigned long long bb = 0ULL;
    for (int w = 0; w < (nt >> 5); ++w) bb = s_best[w] > bb ? s_best[w] : bb;
    const int j = (int)(bb & 0xffffffffULL);
    float* op0 = out_p + (int64_t)row * K;
    int64_t* oi0 = out_i + (int64_t)row * K;
    if (noy || hedge == 2 || (hedge == 1 && (row % rep) != 0)) {
      j_buf[row] = -1;
      for (int t = 0; t < K; ++t) { op0[t] = v[t]; oi0[t] = id[t]; }
      return;
    }
    j_buf[row] = j;
    float* op = out_p + (int64_t)row * K;
    int64_t* oi = out_i + (int64_t)row * K;
    float head = 0.f;
    for (int t = 0; t < m; ++t) { op[t] = v[t]; oi[t] = id[t]; head += v[t]; }
    op[m] = m > 0 ? fminf(v[m - 1], 1.f - head) : (hedge ? v[j] : v[0] * (1.f + 1e-6f));
    oi[m] = id[m + j];
    for (int k = 0; k < K - m - 1; ++k) {
      const int kf = k + (k >= j ? 1 : 0);
      op[m + 1 + k] = v[m + kf];
      oi[m + 1 + k] = id[m + kf];
    }
  }
}

void rheo_pool_fused(torch::Tensor vals, torch::Tensor ids, torch::Tensor temps, int64_t rep, torch::Tensor ctr,
                     torch::Tensor out_p, torch::Tensor out_i, torch::Tensor ids_buf, torch::Tensor qt_buf,
                     torch::Tensor j_buf, int64_t K, int64_t m, double adapt_c, int64_t hedge) {
  const int R = vals.size(0), S = vals.size(1);
  if (R == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream();
  rheo_pool_kernel<<<R, 128, 0, stream>>>(vals.data_ptr<float>(), ids.data_ptr<int64_t>(), temps.data_ptr<float>(),
      (int)rep, ctr.data_ptr<int64_t>(), out_p.data_ptr<float>(), out_i.data_ptr<int64_t>(),
      ids_buf.data_ptr<int64_t>(), qt_buf.data_ptr<float>(), j_buf.data_ptr<int64_t>(), S, (int)K, (int)m,
      (float)adapt_c, (int)hedge);
}

void rheo_verify_v2(torch::Tensor tsi, torch::Tensor pool_ids, torch::Tensor pool_qt, torch::Tensor pool_j,
                    torch::Tensor cand, torch::Tensor ridx, torch::Tensor nxt, torch::Tensor sib, torch::Tensor tp,
                    torch::Tensor seed, torch::Tensor predicts, torch::Tensor accept_index, torch::Tensor accept_num,
                    int64_t K, int64_t m, int64_t gtv) {
  const int bs = cand.size(0), N = cand.size(1), S = pool_ids.size(1), D = accept_index.size(1);
  const int64_t V = tp.size(2);
  TORCH_CHECK(S <= SMAX && D <= DMAX && N <= NMAX && 2 * S <= HS, "rheo_verify_v2: shape too large");
  if (bs == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto fin = torch::empty({bs * 3}, cand.options().dtype(torch::kInt32));
  auto best = torch::empty({bs}, cand.options().dtype(torch::kInt64));
  unsigned long long* best_p = reinterpret_cast<unsigned long long*>(best.data_ptr<int64_t>());
  rheo_verify_v2_kernel<<<bs, NT, 0, stream>>>(
      tsi.data_ptr<int64_t>(), pool_ids.data_ptr<int64_t>(), pool_qt.data_ptr<float>(), pool_j.data_ptr<int64_t>(),
      cand.data_ptr<int64_t>(), ridx.data_ptr<int64_t>(), nxt.data_ptr<int64_t>(), sib.data_ptr<int64_t>(),
      tp.data_ptr<float>(), seed.data_ptr<int64_t>(), predicts.data_ptr<int32_t>(), accept_index.data_ptr<int32_t>(),
      accept_num.data_ptr<int32_t>(), fin.data_ptr<int32_t>(), best_p, N, S, D, (int)K, (int)m, bs, V, (int)gtv);
  const unsigned grid2 = (unsigned)(((V + CHUNK - 1) / CHUNK) * bs);
  rheo_outside_kernel<<<grid2, NT, 0, stream>>>(pool_ids.data_ptr<int64_t>(), tp.data_ptr<float>(),
      seed.data_ptr<int64_t>(), fin.data_ptr<int32_t>(), best_p, N, S, V);
  rheo_outside_finish<<<(bs + 127) / 128, 128, 0, stream>>>(fin.data_ptr<int32_t>(), best_p,
      predicts.data_ptr<int32_t>(), bs);
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>
void rheo_verify_v2(torch::Tensor tsi, torch::Tensor pool_ids, torch::Tensor pool_qt, torch::Tensor pool_j,
                    torch::Tensor cand, torch::Tensor ridx, torch::Tensor nxt, torch::Tensor sib, torch::Tensor tp,
                    torch::Tensor seed, torch::Tensor predicts, torch::Tensor accept_index, torch::Tensor accept_num,
                    int64_t K, int64_t m, int64_t gtv);
void rheo_pool_fused(torch::Tensor vals, torch::Tensor ids, torch::Tensor temps, int64_t rep, torch::Tensor ctr,
                     torch::Tensor out_p, torch::Tensor out_i, torch::Tensor ids_buf, torch::Tensor qt_buf,
                     torch::Tensor j_buf, int64_t K, int64_t m, double adapt_c, int64_t hedge);
"""


def _ext():
    global _EXT
    if _EXT is None:
        if "CUDA_HOME" not in os.environ:
            import nvidia

            for p in nvidia.__path__:
                cand = os.path.join(p, "cu13")
                if os.path.exists(os.path.join(cand, "bin", "nvcc")):
                    os.environ["CUDA_HOME"] = cand
                    break
        from torch.utils.cpp_extension import load_inline

        build = os.environ.get("RHEO_EXT_DIR", "/home/lrz/AI_infra/spec_research/hedge_ext_build_v1")
        os.makedirs(build, exist_ok=True)
        cuda_home = os.environ.get("CUDA_HOME", "")
        ldflags = []
        for sub in ("lib", "lib64"):
            if os.path.isdir(os.path.join(cuda_home, sub)):
                ldflags.append(f"-L{os.path.join(cuda_home, sub)}")
        _EXT = load_inline(
            name="hedge_verify_ext_v1",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["rheo_verify_v2", "rheo_pool_fused"],
            build_directory=build,
            extra_cuda_cflags=["-O3"],
            extra_ldflags=ldflags,
            verbose=False,
        )
    return _EXT


_CTR = {}
_VSEED = {}
_YTOPK = os.environ.get("RHEO_YTOPK") == "1"


def _base_seed(salt):
    """Same on every rank of one attention-TP group (sglang calls torch.manual_seed(server_args.random_seed) on each
    rank); attention-DP ranks serve different requests, so their streams are salted apart."""
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled

    dp_rank = 0
    if is_dp_attention_enabled():
        from sglang.srt.runtime_context import get_parallel

        dp_rank = int(get_parallel().attn_dp_rank or 0)
    x = (torch.initial_seed() * 0x9E3779B97F4A7C15 + salt + (dp_rank << 40)) & ((1 << 62) - 1)
    return x


def rheo_pool_fused(vals, ids, temps, rep, k, m, ids_buf, qt_buf, j_buf, top_ks=None, hedge=0):
    """Fused, graph-capturable Rheo pool. vals/ids (R, S) draft top-S; temps (R // rep,) per-request temperature.
    Writes ids_buf/qt_buf (R, S) and j_buf (R,); returns tree scores (R, k) and child tokens (R, k)."""
    dev = vals.device
    ctr = _CTR.get(dev)
    if ctr is None:
        ctr = _CTR[dev] = torch.full((1,), _base_seed(1), device=dev, dtype=torch.int64)
    R = vals.shape[0]
    out_p = torch.empty((R, k), dtype=torch.float32, device=dev)
    out_i = torch.empty((R, k), dtype=torch.int64, device=dev)
    t = temps.reshape(-1)
    t = t if t.dtype == torch.float32 else t.float()
    vals = vals.float()
    if top_ks is not None and _YTOPK:
        # Y only from the draft top-k(request); greedy rows (top_k <= 1) and TOP_K_ALL keep the full top-S.
        S = vals.shape[1]
        kk = top_ks.reshape(-1)[: R // rep].to(torch.int64)
        kk = torch.where(kk <= 1, torch.full_like(kk, S), kk).repeat_interleave(rep)
        vals = vals * (torch.arange(S, device=dev).unsqueeze(0) < kk.unsqueeze(1))
    _ext().rheo_pool_fused(vals.float().contiguous(), _i64(ids), t.contiguous(), rep, ctr, out_p, out_i,
                           ids_buf, qt_buf, j_buf, k, m, float(os.environ.get("RHEO_ADAPT", "0")), int(hedge))
    ctr.add_(1)
    return out_p, out_i


def _i64(t):
    t = t if t.dtype == torch.int64 else t.long()
    return t if t.is_contiguous() else t.contiguous()


def rheo_verify(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrieve_index: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    target_probs: torch.Tensor,
    rnd: RheoRound,
    traversal: bool,
):
    """target_probs: (bs, N, V). Writes predicts (bs*N,), accept_index (bs, D), accept_token_num (bs,)."""
    tp = target_probs if target_probs.dtype == torch.float32 else target_probs.float()
    tp = tp if tp.is_contiguous() else tp.contiguous()
    seed = _VSEED.get(tp.device)
    if seed is None:
        seed = _VSEED[tp.device] = torch.full((1,), _base_seed(2), device=tp.device, dtype=torch.int64)
    seed.add_(1)  # stream-ordered: the kernel below reads the incremented value on every rank
    _ext().rheo_verify_v2(
        _i64(rnd.tsi[: candidates.shape[0]]), _i64(rnd.ids), rnd.qt.float().contiguous(), _i64(rnd.j),
        _i64(candidates), _i64(retrieve_index), _i64(retrieve_next_token), _i64(retrieve_next_sibling), tp, seed,
        predicts, accept_index, accept_token_num, rnd.k, rnd.m, 1 if traversal else 0,
    )


_CALLS = [0]


def make_rheo_sampling_fn(rnd: RheoRound, traversal: bool):
    """Drop-in for sgl_kernel.tree_speculative_sampling_target_only (same kwargs; coins are drawn internally)."""

    def fn(predicts, accept_index, accept_token_num, candidates, retrive_index, retrive_next_token,
           retrive_next_sibling, target_probs, **_):
        rheo_verify(predicts, accept_index, accept_token_num, candidates, retrive_index, retrive_next_token,
                    retrive_next_sibling, target_probs, rnd, traversal)
        _CALLS[0] += 1
        if _CALLS[0] == 1:
            print(f"[rheo] verify kernel in use (traversal={traversal}, m={rnd.m}, S={rnd.ids.shape[1]})", flush=True)
        if os.environ.get("RHEO_TP_CHECK") == "1":
            _tp_check(candidates, predicts, accept_token_num, accept_index, target_probs)
        if os.environ.get("RHEO_STATS") == "1":
            set_parents(retrive_next_token, retrive_next_sibling)
            _stats(rnd, candidates, accept_index, accept_token_num, target_probs)

    return fn


_TPC = [0, 0, 0]  # rounds, rounds with any draft-token mismatch across TP ranks, mismatched requests


def _tp_check(candidates, predicts=None, accept_num=None, accept_index=None, target_probs=None):
    """Draft trees, target probs and verify outputs must be identical on every TP rank; count disagreements."""
    from sglang.srt.layers.dp_attention import get_dp_tp_group

    g = get_dp_tp_group()
    if g.world_size <= 1:
        return
    bs = candidates.shape[0]
    tp = target_probs.float().reshape(bs, -1, target_probs.shape[-1])
    ai = accept_index.long().reshape(bs, -1)
    acc_tok = torch.where(ai >= 0, predicts.long().reshape(-1)[ai.clamp(min=0)], torch.full_like(ai, -1))
    comps = {
        "cand": candidates.long().reshape(bs, -1),
        "tgt": torch.cat([tp.argmax(-1), (tp.sum(-1) * 1e6).round().long(),
                          (tp.max(-1).values * 1e9).round().long()], 1),
        "num": accept_num.long().reshape(bs, -1),
        "tok": acc_tok,
    }
    if _TPC[0] == 0:
        print(f"[rheo-tp] rank {g.rank_in_group} initial_seed {torch.initial_seed()} "
              f"ctr {[int(v) for v in _CTR.values()]} vseed {[int(v) for v in _VSEED.values()]}", flush=True)
    names = list(comps)
    allc = g.all_gather(torch.cat([comps[n] for n in names], 1).contiguous().unsqueeze(0), dim=0)
    off, res = 0, {}
    for n in names:
        w = comps[n].shape[1]
        part = allc[:, :, off:off + w]
        res[n] = int((part != part[:1]).any(-1).any(0).sum())
        off += w
    _TPC[0] += 1
    for n in names:
        _TPD[n] = _TPD.get(n, 0) + res[n]
    nb = max(res.values())
    _TPC[1] += int(nb > 0)
    _TPC[2] += nb
    if _TPC[0] % 200 == 0 or (nb > 0 and _TPC[1] <= 5):
        print(f"[rheo-tp] rank {g.rank_in_group} rounds {_TPC[0]} mismatch_rounds {_TPC[1]} "
              f"mismatch_reqs {_TPC[2]} by_part {_TPD}", flush=True)


_TPD = {}
_ST = {}


def _stats(rnd, candidates, accept_index, accept_token_num, target_probs=None):
    """Analysis counters (GPU-side accumulation, printed every RHEO_STATS_EVERY rounds)."""
    bs, N = candidates.shape
    K, m = rnd.k, rnd.m
    dev = candidates.device
    f = rnd.tsi[:bs].long()
    slot = f % K
    g = (f - K).clamp_min(0)
    step = torch.where(f < K, torch.zeros_like(f), 1 + g // (K * K))
    beam = (g % (K * K)) // K
    b = torch.arange(bs, device=dev).unsqueeze(1)
    prow = torch.where(step == 0, b, bs + (step - 1) * (bs * K) + b * K + beam)
    jrow = rnd.j[prow]
    isy = (slot == m) & (jrow >= 0)
    j0 = jrow == 0
    onp = torch.zeros((bs, N), dtype=torch.bool, device=dev)
    ai = accept_index.long()
    valid = ai >= 0
    onp.scatter_(1, (ai.clamp_min(0) % N), valid)
    onp = onp[:, 1:]
    c = torch.stack([
        torch.tensor(float(bs), device=dev),
        accept_token_num.float().sum(),
        isy.float().sum(),                      # Y nodes kept in the tree
        (isy & j0).float().sum(),               # ... whose Y is the draft's (m+1)-th token
        (isy & onp).float().sum(),              # Y nodes on the accepted path
        (slot < m).float().sum(),               # head nodes in tree
        ((slot < m) & onp).float().sum(),
        (slot > m).float().sum(),               # fill nodes in tree
        ((slot > m) & onp).float().sum(),
        (rnd.j[:bs] == 0).float().sum(),        # root Y == 2nd draft token
        (step == 0).float().sum(),              # depth-1 nodes
        step.float().sum(),
        (jrow < 0).float().sum(),               # tree nodes whose parent pool had no sampled slot
    ] + _mass(rnd, prow, target_probs, bs, N, K, m)).double()
    key = str(dev)
    _ST[key] = c if key not in _ST else _ST[key] + c
    _ST[key + "_n"] = _ST.get(key + "_n", 0) + 1
    every = int(os.environ.get("RHEO_STATS_EVERY", "500"))
    if _ST[key + "_n"] % every == 0:
        v = _ST[key].tolist()
        R = max(v[0], 1)
        print(f"[rheo-stats] rounds {int(_ST[key + '_n'])} reqs {int(v[0])} acc_drafts/req {v[1] / R:.3f} | "
              f"tree/req: Y {v[2] / R:.2f} head {v[5] / R:.2f} fill {v[7] / R:.2f} depth1 {v[10] / R:.2f} "
              f"mean_step {v[11] / max(v[2] + v[5] + v[7], 1):.2f} | Y==2nd(tree) {v[3] / max(v[2], 1):.3f} "
              f"Y==2nd(root) {v[9] / R:.3f} | accepted/req: Y {v[4] / R:.3f} head {v[6] / R:.3f} fill {v[8] / R:.3f} | "
              f"acc rate: Y {v[4] / max(v[2], 1):.3f} head {v[6] / max(v[5], 1):.3f} fill {v[8] / max(v[7], 1):.3f} | "
              f"noY-parent nodes/req {v[12] / R:.3f}", flush=True)
        if len(v) > 13:
            nn = max(v[13], 1)
            print(f"[rheo-mass] pooled nodes {int(v[13])} | target mass on draft rank1 {v[14] / nn:.3f} rank2 {v[15] / nn:.3f} "
                  f"rank3-4 {v[16] / nn:.3f} rank5-S {v[17] / nn:.3f} outside-S {v[18] / nn:.3f} | "
                  f"E[accept Y]=sum min(qt,p) {v[19] / nn:.3f} vs p(rank2) {v[15] / nn:.3f} | "
                  f"sum min(qt,p) beyond rank4 {v[20] / nn:.3f}", flush=True)


def _mass(rnd, prow, target_probs, bs, N, K, m):
    """Target-law partition over the draft pool of every tree node that has children (one sample per parent)."""
    par = _PAR.get("par")
    if target_probs is None or par is None or par.shape != (bs, N):
        return []
    dev = prow.device
    first = _PAR["first"]
    if not bool(first.any()):
        return []
    pr = torch.zeros((bs, N), dtype=torch.long, device=dev)
    pr[:, 1:] = prow                          # pool row of position p = pool of its parent
    bidx = torch.arange(bs, device=dev).unsqueeze(1).expand(bs, N)[first]
    ppos, prw = par[first], pr[first]
    tpp = target_probs.float().view(bs, N, -1)[bidx, ppos]   # (n, V) target law at the parent
    ids, qt, jr = rnd.ids[prw], rnd.qt[prw].float(), rnd.j[prw]
    p = tpp.gather(1, ids)
    hasy = (jr >= 0).float().unsqueeze(1)
    mn = torch.minimum(qt, p) * hasy
    return [torch.tensor(float(ids.shape[0]), device=dev), p[:, 0].sum(), p[:, 1].sum(), p[:, 2:K].sum(),
            p[:, K:].sum(), (tpp.sum(1) - p.sum(1)).sum(), mn.sum(), mn[:, K:].sum()]


_PAR = {}


def set_parents(retrieve_next_token, retrieve_next_sibling):
    """Record (parent position, is-first-child) for the stats (analysis only)."""
    nxt = retrieve_next_token.long().cpu(); sib = retrieve_next_sibling.long().cpu()
    bs, N = nxt.shape
    par = torch.full((bs, N), -1, dtype=torch.long); first = torch.zeros((bs, N), dtype=torch.bool)
    for b in range(bs):
        for v in range(N):
            c = int(nxt[b, v]); fst = True
            while c != -1:
                par[b, c] = v; first[b, c] = fst; fst = False; c = int(sib[b, c])
    _PAR["par"] = par.to(retrieve_next_token.device); _PAR["first"] = first.to(retrieve_next_token.device)


import triton
import triton.language as tl


@triton.jit
def _lse_partial_kernel(x_ptr, stride, V, pm_ptr, ps_ptr, CHUNK: tl.constexpr, BLOCK: tl.constexpr, NSPLIT: tl.constexpr):
    r = tl.program_id(0)
    sp = tl.program_id(1)
    o = tl.arange(0, BLOCK)
    m = tl.full([BLOCK], float("-inf"), tl.float32)
    acc = tl.zeros([BLOCK], tl.float32)
    base = x_ptr + r.to(tl.int64) * stride
    for off in range(0, CHUNK, BLOCK):
        idx = sp * CHUNK + off + o
        x = tl.load(base + idx, mask=(idx < V) & (off + o < CHUNK), other=float("-inf")).to(tl.float32)
        mn = tl.maximum(m, x)
        ms = tl.where(mn == float("-inf"), 0.0, mn)
        acc = acc * tl.exp(m - ms) + tl.exp(x - ms)
        m = mn
    mx = tl.max(m, axis=0)
    mxs = tl.where(mx == float("-inf"), 0.0, mx)
    tl.store(pm_ptr + r * NSPLIT + sp, mx)
    tl.store(ps_ptr + r * NSPLIT + sp, tl.sum(acc * tl.exp(m - mxs), axis=0))


def row_logsumexp(x: torch.Tensor, nsplit: int = 16, block: int = 2048) -> torch.Tensor:
    """fp32 logsumexp over the last dim of a [R, V] tensor (fp32/bf16/fp16), one read of x."""
    R, V = x.shape
    if x.stride(1) != 1:
        x = x.contiguous()
    chunk = triton.cdiv(triton.cdiv(V, nsplit), block) * block
    pm = torch.empty((R, nsplit), dtype=torch.float32, device=x.device)
    ps = torch.empty_like(pm)
    if R:
        _lse_partial_kernel[(R, nsplit)](x, x.stride(0), V, pm, ps, CHUNK=chunk, BLOCK=block, NSPLIT=nsplit, num_warps=4)
    mx = pm.amax(1, keepdim=True)
    return (mx + (ps * torch.exp(pm - mx)).sum(1, keepdim=True).log()).squeeze(1)
