# Draft-budget comparison across n: runs/<phase>_n<n> (n = draft tokens verified per round), mean over repeats.
#   python scripts/budget_summary.py [base_phase ...] > results/budget_summary.md
# Per (phase, T, concurrency):
#   table 1: per subset, every method at its own best n: "throughput (n=best)", and sttree-at-best vs the best
#            baseline-at-best (the fair comparison when every method may pick its budget);
#   table 2: throughput of every method at every n, averaged over the 7 subsets (each subset weighted equally).
# Same metric switch as summarize.py: METRIC=steady (default) | throughput.
import glob, os, re, statistics as st, sys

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
LINE = re.compile(r"^CONC (\d+) SUB (\S+) reqs \d+ tokens \d+ verify \d+ acc_len ([\d.]+) wall [\d.]+ "
                  r"throughput ([\d.]+) steady ([\d.]+|nan) ")


def load(d):
    res = {}
    for l in open(f"{d}/client.out", errors="ignore"):
        m = LINE.match(l)
        if m:
            res[(int(m[1]), m[2])] = float(m[4]) if METRIC == "throughput" or m[5] == "nan" else float(m[5])
    return res


# data[(base, T, conc, subset, method, B)] = [throughput per repeat]
data = {}
for d in glob.glob(f"{RUNS}/*/*_T*_r*"):
    ph = d.split("/")[-2]
    if ph.endswith(("_smoke", "_tpcheck")) or not os.path.exists(f"{d}/client.out"):
        continue
    mb = re.match(r"(.+?)_n(\d+)$", ph)
    if not mb:
        continue
    base, bud = mb.groups()
    mm = re.search(rf"/{ph}_(\w+?)_(T\d+)_r\d+$", d)
    if not mm or mm[1] not in M:
        continue
    for (c, s), v in load(d).items():
        data.setdefault((base, mm[2], c, s, mm[1], int(bud)), []).append(v)

bases = sys.argv[1:] or [b for b in DESC if any(k[0] == b for k in data)]
for b in bases:
    for T in sorted({k[1] for k in data if k[0] == b}, reverse=True):
        for c in sorted({k[2] for k in data if k[0] == b and k[1] == T}):
            buds = sorted({k[5] for k in data if k[:3] == (b, T, c)})
            if len(buds) < 2:
                continue  # no sweep at this concurrency
            mean = lambda s, m, B: st.mean(data[(b, T, c, s, m, B)]) if (b, T, c, s, m, B) in data else None
            print(f"\n## {DESC.get(b, b)}，T={T[1]}.{T[2:]}，同时请求数 {c}（n = {','.join(map(str, buds))}）\n")
            print("### 各方法取各自最优 n 时的吞吐（tok/s，括号内为最优 n）\n")
            print("| 子集 | " + " | ".join(NAME[m] for m in M) + " | ST-Tree（最优 n）相对最快的 Chain/ChainRS/EAGLE-2 树（最优 n） |")
            print("|" + "---|" * (len(M) + 2))
            for s, sn in CAT:
                best = {}
                for m in M:
                    v = {B: mean(s, m, B) for B in buds if mean(s, m, B) is not None}
                    if v:
                        Bb = max(v, key=v.get); best[m] = (v[Bb], Bb)
                if not best:
                    continue
                cells = [f"{best[m][0]:.0f}（n={best[m][1]}）" if m in best else "—" for m in M]
                bl = {m: best[m][0] for m in BASE if m in best}
                if "sttree" in best and bl:
                    bm = max(bl, key=bl.get)
                    g = f"{(best['sttree'][0] / bl[bm] - 1) * 100:+.1f}%（vs {NAME[bm]}）"
                else:
                    g = "—"
                print(f"| {sn} | " + " | ".join(cells) + f" | {g} |")
            print("\n### 不同 n 下的吞吐（tok/s，7 个子集等权平均）\n")
            print("| 方法 | " + " | ".join(f"n={B}" for B in buds) + " | 最优 n |")
            print("|" + "---|" * (len(buds) + 2))
            for m in M:
                row = {}
                for B in buds:
                    v = [mean(s, m, B) for s, _ in CAT]
                    if all(x is not None for x in v):
                        row[B] = st.mean(v)
                if row:
                    Bb = max(row, key=row.get)
                    print(f"| {NAME[m]} | " + " | ".join(f"**{row[B]:.0f}**" if B == Bb else (f"{row[B]:.0f}" if B in row else "—")
                                                          for B in buds) + f" | {Bb} |")
