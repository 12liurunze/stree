# Markdown summary of finished phases (runs/<phase>_n<n>), grouped by draft budget n, mean ± std over repeats. Every subset is measured on its own
# (scripts/bench_conc.py), so per-subset throughput is a real measurement.
#   python scripts/summarize.py [phase ...] > results/summary.md
#   METRIC=throughput python scripts/summarize.py ...   # wall-clock throughput instead of steady-state (default)
import glob, json, os, re, statistics as st, sys

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.environ.get("RUNS", f"{PKG}/runs")
METRIC = os.environ.get("METRIC", "steady")
M = ["ar", "chain", "chainrs", "tree", "rheo", "sttree"]
NAME = {"ar": "自回归解码（AR，不投机）", "chain": "链式（Chain，贪心匹配）", "chainrs": "链式 + 拒绝采样（ChainRS）",
        "tree": "EAGLE-2 树（K=2）", "rheo": "RheoSampling（K=2，GTV 验证）", "sttree": "ST-Tree（K=2，L=4，GTV 验证）"}
NAME.update({"tree_k4": "EAGLE-2 树（K=4）", "sttree_tok": "ST-Tree（K=2，L=4，逐 token 验证）", "sttree_k4": "ST-Tree（K=4，L=4，逐 token 验证）"})
M += [m for m in ("tree_k4", "sttree_tok", "sttree_k4") if glob.glob(f"{RUNS}/*/*_{m}_T*_r*")]   # optional methods, only if they were run
BASE = ["chain", "chainrs", "tree"]   # strongest-baseline pool (the paper's "best baseline"); AR and RheoSampling are listed separately
CAT = [("humaneval", "代码生成"), ("math_reasoning", "数学推理"), ("mt_bench", "多轮对话"), ("qa", "问答"),
       ("rag", "检索问答"), ("summarization", "摘要"), ("translation", "翻译")]
DESC = {"4b_tp1": "4B，单卡，GDN 状态 fp32（环境自检）",
        "35b_dp4": "35B-A3B，4 卡（TP4 + attention DP4 + EP4）", "35b_tp4": "35B-A3B，4 卡（TP4）",
        "35b_dp8": "35B-A3B，8 卡（TP8 + attention DP8 + EP8）"}
ORDER = list(DESC)
LINE = re.compile(r"^CONC (\d+) SUB (\S+) reqs \d+ tokens \d+ verify \d+ acc_len ([\d.]+) wall [\d.]+ "
                  r"throughput ([\d.]+) steady ([\d.]+|nan) ")


def load(d):
    """client.out -> {(conc, subset): (acc_len, thr)}"""
    res = {}
    for l in open(f"{d}/client.out", errors="ignore"):
        m = LINE.match(l)
        if m:
            thr = float(m[4]) if METRIC == "throughput" or m[5] == "nan" else float(m[5])
            res[(int(m[1]), m[2])] = (float(m[3]), thr)
    return res


def ms(v, nd):
    if not v:
        return "—"
    if len(v) == 1:
        return f"{v[0]:.{nd}f}"
    return f"{st.mean(v):.{nd}f}±{st.stdev(v):.{nd}f}"


def rel(vals, a, b):
    if not vals.get(a) or not vals.get(b):
        return "—"
    return f"{(st.mean(vals[a]) / st.mean(vals[b]) - 1) * 100:+.1f}%"


def gain(vals):
    """ST-Tree vs the fastest of Chain / ChainRS / EAGLE-2 tree, vs RheoSampling, vs AR."""
    b = {m: st.mean(vals[m]) for m in BASE if vals.get(m)}
    if not vals.get("sttree") or not b:
        best = "—"
    else:
        bm = max(b, key=b.get)
        best = f"{(st.mean(vals['sttree']) / b[bm] - 1) * 100:+.1f}%（vs {NAME[bm]}）"
    return best + " | " + rel(vals, "sttree", "rheo") + " | " + rel(vals, "sttree", "ar")


def key(p):  # report grouped by n, then deployment config
    base, n = re.match(r"(.+?)_n(\d+)(?:_rss)?$", p).groups()
    return (int(n), ORDER.index(base) if base in ORDER else 99, base)


phases = sys.argv[1:] or sorted((p for p in os.listdir(RUNS) if os.path.isdir(f"{RUNS}/{p}")
                                 and re.search(r"_n\d+(_rss)?$", p)), key=key)
hdr = ("| 子集 | " + " | ".join(NAME[m] for m in M) + " | ST-Tree 相对最快的 Chain/ChainRS/EAGLE-2 树 | ST-Tree 相对 RheoSampling | ST-Tree 相对 AR |")
sep = "|" + "---|" * (len(M) + 4)
mname = "稳态吞吐（所有并发槽满载期间）" if METRIC == "steady" else "墙钟吞吐（总词数/总时间）"
dump = {}
cur_n = None
for ph in phases:
    base, n = re.match(r"(.+?)_n(\d+)(?:_rss)?$", ph).groups()
    if n != cur_n:
        print(f"\n# 投机 token 数 n = {n}（每轮最多交给大模型检查 {n} 个猜测词）\n"); cur_n = n
    runs = {}  # (T, m) -> list of per-repeat dicts
    for d in glob.glob(f"{RUNS}/{ph}/{ph}_*_T*_r*"):
        mm = re.search(rf"/{ph}_(\w+?)_(T\d+)_r(\d+)$", d)
        if mm and mm[1] in M and os.path.exists(f"{d}/client.out"):
            runs.setdefault((mm[2], mm[1]), []).append(load(d))
    for T in sorted({k[0] for k in runs}, reverse=True):
        concs = sorted({c for (t, m), L in runs.items() if t == T for r in L for c, _ in r})
        if not concs:
            continue
        get = lambda m, c, s, i: [r[(c, s)][i] for r in runs.get((T, m), []) if (c, s) in r]
        print(f"\n## n={n}，{DESC.get(base, base)}{'，ReplaySSM' if ph.endswith('_rss') else ''}（{ph}），T={T[1]}.{T[2:]}\n")
        print(f"### 各子集吞吐（tok/s，{mname}；每个子集单独实测）")
        for c in concs:
            print(f"\n#### 同时请求数 {c}\n")
            print(hdr); print(sep)
            for s, sn in CAT:
                vals = {m: get(m, c, s, 1) for m in M}
                if not any(vals.values()):
                    continue
                print(f"| {sn} | " + " | ".join(ms(vals[m], 0) for m in M) + f" | {gain(vals)} |")
                for m in M:
                    dump[f"{ph}|{T}|{c}|{s}|{m}"] = vals[m]
        print("\n### 接受长度（每轮大模型检查平均产出词数；所有并发与重复合并）\n")
        print(hdr); print(sep)
        for s, sn in CAT:
            vals = {m: [x for c in concs for x in get(m, c, s, 0)] for m in M}
            if any(vals.values()):
                print(f"| {sn} | " + " | ".join(ms(vals[m], 2) for m in M) + f" | {gain(vals)} |")
os.makedirs(f"{PKG}/results", exist_ok=True)
json.dump(dump, open(f"{PKG}/results/throughput_runs_{METRIC}.json", "w"), indent=0)
