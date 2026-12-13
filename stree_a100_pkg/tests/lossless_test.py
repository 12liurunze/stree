# Two-sample chi2 (ref vs each method) on per-position marginals and joint prefixes; bins with < 10 pooled count merged.
import json, sys, collections
import numpy as np
from scipy.stats import chi2_contingency, combine_pvalues
ref = json.load(open(sys.argv[1]))
def test(a, b):
    ca, cb = collections.Counter(a), collections.Counter(b)
    keys = [k for k in set(ca) | set(cb) if ca[k] + cb[k] >= 10]
    ra = [ca[k] for k in keys] + [len(a) - sum(ca[k] for k in keys)]
    rb = [cb[k] for k in keys] + [len(b) - sum(cb[k] for k in keys)]
    if ra[-1] + rb[-1] == 0: ra, rb = ra[:-1], rb[:-1]
    if len(ra) < 2: return 1.0, len(ra)
    return chi2_contingency(np.array([ra, rb]))[1], len(ra)
for f in sys.argv[2:]:
    oth = json.load(open(f)); ps = []; lines = []
    for key in sorted(ref):
        A, B = ref[key], oth[key]
        L = min(len(A[0]), len(B[0]))
        row = []
        for t in range(L):
            p, k = test([s[t] for s in A], [s[t] for s in B]); ps.append(p); row.append(f"{p:.2f}")
        for j in (2, 3, 4):
            p, k = test([tuple(s[:j]) for s in A], [tuple(s[:j]) for s in B]); ps.append(p); row.append(f"J{j}:{p:.2f}")
        lines.append(f"   {key:10s} " + " ".join(row))
    ps = np.array(ps)
    print(f"== {f.split('/')[-1]} vs {sys.argv[1].split('/')[-1]}: tests {len(ps)}  min p {ps.min():.4f}  "
          f"#p<0.01 {(ps < 0.01).sum()} (expect {0.01 * len(ps):.1f})  #p<0.05 {(ps < 0.05).sum()} (expect {0.05 * len(ps):.1f})  "
          f"Fisher combined p {combine_pvalues(ps)[1]:.4f}")
    print("\n".join(lines))
