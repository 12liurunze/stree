# Stream-level losslessness of the Rheo CUDA verifier (token / traversal) on batched toy trees.
# Joint law of the first two emitted tokens must be p0(x) p1(y|x). argv: verify(token|traversal) keep(all|drop_y0) S T
import sys
import numpy as np
import torch
from scipy.stats import chisquare
from sglang.srt.speculative.rheo_utils import RheoRound, make_rheo_sampling_fn, rheo_pool_fused


def rheo_pool(vals, ids, k, m, temps):
    # fused graph-capturable pool kernel (the one the server runs) in place of the torch reference
    R, S_ = vals.shape
    ib = torch.empty((R, S_), dtype=torch.int64, device=vals.device)
    qb = torch.empty((R, S_), dtype=torch.float32, device=vals.device)
    jb = torch.empty((R,), dtype=torch.int64, device=vals.device)
    op, oi = rheo_pool_fused(vals.float().contiguous(), ids, temps.float().contiguous(), 1, k, m, ib, qb, jb)
    return op, oi, qb, jb

torch.manual_seed(int(sys.argv[5]) if len(sys.argv) > 5 else 1)
dev = "cuda"
V, K, m = 12, 4, 1
mode, keep, S, T = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
B = int(sys.argv[6]) if len(sys.argv) > 6 else 200000
g = torch.Generator().manual_seed(0)
qd0 = torch.softmax(torch.randn(V, generator=g) * 1.5, -1)
qd1 = torch.softmax(torch.randn(V, V, generator=g) * 1.5, -1)
p0 = torch.softmax(0.7 * torch.randn(V, generator=g) + 0.8 * qd0.log(), -1)
p1 = torch.softmax(0.7 * torch.randn(V, V, generator=g) + 0.8 * qd1.log(), -1)
p2 = torch.softmax(torch.randn(V, V, V, generator=g), -1)
qd0, qd1, p0, p1, p2 = (t.to(dev) for t in (qd0, qd1, p0, p1, p2))
temps = torch.full((B,), T, device=dev)

v0, i0 = torch.topk(qd0.expand(B, V), S, -1)
r0p, r0i, r0qt, r0j = rheo_pool(v0, i0, K, m, temps)
x = r0i  # (B, K) root children tokens (beam = slot)
v1, i1 = torch.topk(qd1[x.reshape(-1)], S, -1)  # (B*K, S)
r1p, r1i, r1qt, r1j = rheo_pool(v1, i1, K, m, temps.repeat_interleave(K))
r1i = r1i.view(B, K, K)

root_slots = [s for s in range(K) if not (keep == "drop_y0" and s == m)]
# grandchildren under the first two kept root children: their Y slot (m) and slot 0; plus slot 3 under the first
gk = []
for a, s0 in enumerate(root_slots[:2]):
    for s1 in ([0, m, 3] if a == 0 else [m, 0]):
        gk.append((s0, s1))
N = 1 + len(root_slots) + len(gk)
pos_of = {s: 1 + a for a, s in enumerate(root_slots)}
tsi = torch.tensor(root_slots + [K + s0 * K + s1 for s0, s1 in gk], device=dev).expand(B, N - 1)
nxt = torch.full((N,), -1, dtype=torch.long)
sib = torch.full((N,), -1, dtype=torch.long)
nxt[0] = 1
for a in range(1, len(root_slots)):
    sib[a] = a + 1
lastc = {}
for jx, (s0, s1) in enumerate(gk):
    pos = 1 + len(root_slots) + jx
    par = pos_of[s0]
    if par in lastc:
        sib[lastc[par]] = pos
    else:
        nxt[par] = pos
    lastc[par] = pos
nxt, sib = nxt.to(dev).expand(B, N).contiguous(), sib.to(dev).expand(B, N).contiguous()
cand = torch.zeros(B, N, dtype=torch.long, device=dev)
tp = torch.zeros(B, N, V, device=dev)
tp[:, 0] = p0
for a, s in enumerate(root_slots):
    cand[:, 1 + a] = x[:, s]
    tp[:, 1 + a] = p1[x[:, s]]
for jx, (s0, s1) in enumerate(gk):
    pos = 1 + len(root_slots) + jx
    y = r1i[:, s0, s1]
    cand[:, pos] = y
    tp[:, pos] = p2[x[:, s0], y]
ridx = torch.arange(B * N, device=dev).view(B, N)
rnd = RheoRound(ids=torch.cat([i0, i1]), qt=torch.cat([r0qt, r1qt]), j=torch.cat([r0j, r1j]), tsi=tsi, k=K, m=m, bs=B)
pred = torch.zeros(B * N, dtype=torch.int32, device=dev)
ai = torch.full((B, 3), -1, dtype=torch.int32, device=dev)
an = torch.zeros(B, dtype=torch.int32, device=dev)
fn = make_rheo_sampling_fn(rnd, mode == "traversal")
fn(predicts=pred, accept_index=ai, accept_token_num=an, candidates=cand, retrive_index=ridx,
   retrive_next_token=nxt, retrive_next_sibling=sib, target_probs=tp)
torch.cuda.synchronize()
t0 = pred[ai[:, 0].long()].long()
has2 = an >= 1
t1 = torch.where(has2, pred[ai[:, 1].clamp_min(0).long()].long(), torch.multinomial(p1[t0], 1).squeeze(1))
# sanity: accepted path tokens must equal the tree candidates
ok_path = bool((~has2 | (t0 == cand.gather(1, (ai[:, 1].clamp_min(0).long() % N).unsqueeze(1)).squeeze(1))).all())
cnt = torch.bincount(t0 * V + t1, minlength=V * V).cpu().double().numpy()
e = (p0.unsqueeze(1) * p1).reshape(-1).cpu().double().numpy()
e = e / e.sum() * B
msk = e >= 5
o2 = np.append(cnt[msk], cnt[~msk].sum()) if (~msk).any() else cnt[msk]
e2 = np.append(e[msk], e[~msk].sum()) if (~msk).any() else e[msk]
p = chisquare(o2, e2 * o2.sum() / e2.sum()).pvalue
print(f"{mode:9s} keep={keep:7s} S={S:2d} T={T} N={N} | mean_acc {an.float().mean():.4f} | path_ok {ok_path} | "
      f"joint chi2 p {p:.3f}")
