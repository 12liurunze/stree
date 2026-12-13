# Runs one phase of the experiment matrix on the given GPUs. Every (method, temperature, repeat) is one scripts/run_job.sh
# call = one server + one concurrency sweep over the 7 SpecBench subsets (each subset measured on its own).
# Jobs go to idle GPU groups (memory.used < 1500 MiB); a job whose log lacks a CONC_DONE line for every concurrency level is
# retried (MAX_TRY total). Restart-safe: finished jobs are listed in runs/<dir>/sched_done.json and skipped.
#
# Output dir runs/<phase>_n<n>[_rss][_smoke|_tpcheck]; n = draft tokens verified per round (root excluded).
#   python scripts/scheduler.py --phase 35b_dp4 --n 7 --smoke          # 1 repeat, T=1.0, lowest + highest conc
#   python scripts/scheduler.py --phase 35b_dp4 --n 7 --tpcheck        # TP/DP rank-consistency gate
#   python scripts/scheduler.py --phase 35b_dp4 --n 7 [--conc ...] [--reps 3] [--temps 1.0,0.6] [--methods ...] [--rss]
import argparse, json, os, re, subprocess, sys, time

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.environ.get("RUNS", f"{PKG}/runs")

GTV = "--speculative-rheo-verify traversal"
STT = "--speculative-rheo-m 0"          # ST-Tree: no sampled child on non-trunk nodes; trunk length from HEDGE_L
RHEO = "--speculative-rheo-m 1"         # RheoSampling: one sampled child on every expanded node
RS = "--speculative-use-rejection-sampling"
# code -> dict(topk, verify flags, trunk length L (None: not used), nospec)
METHODS = {
    "ar": dict(topk=0, verify="", L=None, nospec=True),                      # autoregressive decoding, no speculation
    "chain": dict(topk=1, verify="", L=None),                                # Chain: greedy chain, exact-match verification
    "chainrs": dict(topk=1, verify=RS, L=None),                              # ChainRS: sampled chain, speculative sampling
    "tree": dict(topk=2, verify="", L=None),                                 # EAGLE-2 tree, K=2 (same width as RheoSampling / ST-Tree)
    "rheo": dict(topk=2, verify=f"{RHEO} {GTV}", L=None),                    # RheoSampling, K=2, GTV
    "sttree": dict(topk=2, verify=f"{STT} {GTV}", L=4),                      # ST-Tree, K=2, L=4, GTV (main method)
    # optional (not in the default list)
    "sttree_tok": dict(topk=2, verify=f"{STT} --speculative-rheo-verify token", L=4),   # ST-Tree, K=2, token-level verification
    "sttree_k4": dict(topk=4, verify=f"{STT} --speculative-rheo-verify token", L=4),    # ST-Tree, K=4, token-level verification
    "tree_k4": dict(topk=4, verify="", L=None),                              # EAGLE-2 tree with K=4 (SGLang default width)
}
DEFAULT = ["ar", "chain", "chainrs", "tree", "rheo", "sttree"]
BF16 = "--mamba-ssm-dtype bfloat16"
# Per-request GDN state (fp32): 4B 0.46 GB, 35B-A3B ~0.57 GB (30 GDN layers x 2 MB x (1 + 8 verify copies)); bf16 halves it.
PHASES = {
    "4b_tp1": dict(model="4b", ngpu=1, tp=1, conc="4,16,32,48,64", extra=""),                 # environment sanity check only
    "35b_dp4": dict(model="35b", ngpu=4, tp=4, attn_dp=4, conc="1,4,8,16,32,64,128,256",
                    extra="--attn-dp-size 4 --ep-size 4 --enable-dp-lm-head"),                # main: 4 GPUs reach 256
    "35b_tp4": dict(model="35b", ngpu=4, tp=4, conc="1,4,8,16,32,64,128,256", extra=""),      # fallback: plain TP4
    "35b_dp8": dict(model="35b", ngpu=8, tp=8, attn_dp=8, conc="128,256,384,512",
                    extra="--attn-dp-size 8 --ep-size 8 --enable-dp-lm-head"),                # optional: beyond 256
}
MAX_TRY = 2

ap = argparse.ArgumentParser()
ap.add_argument("--phase", required=True, choices=list(PHASES))
ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
ap.add_argument("--conc"); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--temps", default="1.0,0.6")
ap.add_argument("--methods", default=",".join(DEFAULT))
ap.add_argument("--n", type=int, required=True, help="draft tokens verified per round (root excluded); main config 7")
ap.add_argument("--rss", action="store_true", help="ReplaySSM (experimental): spec methods get --enable-linear-replayssm-spec, "
                "AR gets --enable-linear-replayssm; output dir gets suffix _rss")
ap.add_argument("--smoke", action="store_true", help="all methods, T=1.0, 1 repeat, lowest + highest conc")
ap.add_argument("--tpcheck", action="store_true", help="rheo/sttree with RHEO_TP_CHECK=1, T=1.0, 1 repeat, 1 conc")
ap.add_argument("--stagger", type=int, default=60, help="seconds between server starts (JIT cache warm-up)")
a = ap.parse_args()
ph = PHASES[a.phase]
conc = a.conc or ph["conc"]
reps, temps, methods = a.reps, a.temps.split(","), a.methods.split(",")
env_ph = {"TP": str(ph["tp"])}
outname = f"{a.phase}_n{a.n}" + ("_rss" if a.rss else "")
if a.smoke:
    cs = sorted(map(int, conc.split(",")))
    conc, reps, temps, outname = f"{cs[0]},{cs[-1]}", 1, ["1.0"], outname + "_smoke"
if a.tpcheck:
    cs = sorted(map(int, conc.split(",")))
    conc, reps, temps, outname = str(min(cs[-1], 64)), 1, ["1.0"], outname + "_tpcheck"
    methods = ["sttree", "rheo"]; env_ph["RHEO_TP_CHECK"] = "1"
model = os.environ.get("MODEL_35B" if ph["model"] == "35b" else "MODEL_4B",
                       f"{PKG}/models/" + ("Qwen3.5-35B-A3B" if ph["model"] == "35b" else "Qwen3.5-4B"))
gpus = [int(g) for g in a.gpus.split(",")]
n = ph["ngpu"]
groups = [gpus[i:i + n] for i in range(0, len(gpus) - n + 1, n)]
out = f"{RUNS}/{outname}"
os.makedirs(out, exist_ok=True)
LOG = open(f"{out}/scheduler.log", "a", buffering=1)
log = lambda s: (LOG.write(f"[{time.strftime('%F %T')}] {s}\n"), print(f"[{time.strftime('%F %T')}] {s}", flush=True))

jobs = []
for r in range(1, reps + 1):
    for t in temps:
        order = list(methods)
        if r % 2 == 0 and "rheo" in order and "sttree" in order:  # ABBA between the two sampled-tree methods
            i, j = order.index("rheo"), order.index("sttree"); order[i], order[j] = order[j], order[i]
        for m in order:
            md = METHODS[m]
            extra = ph["extra"]
            if ph.get("attn_dp"):  # --max-running-requests is global, the decode CUDA graph batch size is per rank
                maxrun = int(os.environ.get("MAXRUN", max(map(int, conc.split(",")))))
                extra += f" --cuda-graph-max-bs-decode {max(-(-maxrun // ph['attn_dp']), 1)}"
            if md.get("nospec"):
                spec = ""
                if a.rss: extra += " --enable-linear-replayssm"
            else:
                spec = (f"--speculative-num-steps {a.n} --speculative-eagle-topk {md['topk']} "
                        f"--speculative-num-draft-tokens {a.n + 1}")
                if a.rss: extra += " --enable-linear-replayssm-spec"
            L = "" if md["L"] is None else str(min(md["L"], a.n))
            jobs.append(dict(name=f"{outname}_{m}_T{t.replace('.', '')}_r{r}", temp=t, spec=spec, verify=md["verify"],
                             L=L, nospec=md.get("nospec", False), extra=extra))

done_f = f"{out}/sched_done.json"
done = set(json.load(open(done_f))) if os.path.exists(done_f) else set()
pending = [j for j in jobs if j["name"] not in done]
tries, running = {}, {}


def idle(group):
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout
    used = {int(l.split(",")[0]): int(l.split(",")[1]) for l in q.strip().splitlines()}
    return all(used.get(g, 10 ** 9) < 1500 for g in group)


def ok(name):
    txt = open(f"{out}/{name}.log", errors="ignore").read()
    got = {int(x) for x in re.findall(rf"^{name} CONC_DONE (\d+)", txt, re.M)}
    return got >= set(map(int, conc.split(",")))


log(f"phase {outname} model {model}: {len(pending)} pending of {len(jobs)}, gpu groups {groups}, conc {conc}")
while pending or running:
    for name, (p, g) in list(running.items()):
        if p.poll() is None:
            continue
        del running[name]
        if ok(name):
            done.add(name); json.dump(sorted(done), open(done_f, "w"))
            log(f"finished {name} gpus={g}")
        else:
            os.replace(f"{out}/{name}.log", f"{out}/{name}.fail{tries[name]}.log")
            if tries[name] < MAX_TRY:
                pending.insert(0, next(j for j in jobs if j["name"] == name))
                log(f"FAILED {name} gpus={g} try={tries[name]} -> retry")
            else:
                log(f"FAILED {name} gpus={g} try={tries[name]} -> give up")
    busy = {x for _, g in running.values() for x in g}
    for g in groups:
        if not pending:
            break
        if set(g) & busy or not idle(g):
            continue
        j = pending.pop(0)
        tries[j["name"]] = tries.get(j["name"], 0) + 1
        env = dict(os.environ)
        env.pop("HEDGE_L", None); env.pop("NOSPEC", None)
        env.update(env_ph); env["MODEL"] = model
        env.update(NAME=j["name"], OUTDIR=out, GPUS=",".join(map(str, g)), PORT=str(31000 + 10 * g[0]),
                   TEMP=j["temp"], SPEC=j["spec"], RHEO=j["verify"], CONC=conc,
                   EXTRA_ARGS=(j["extra"] + " " + os.environ.get("EXTRA_ARGS", "")).strip())
        if j["L"]: env["HEDGE_L"] = j["L"]
        if j["nospec"]: env["NOSPEC"] = "1"
        lf = open(f"{out}/{j['name']}.log", "w")
        p = subprocess.Popen(["bash", f"{PKG}/scripts/run_job.sh"], env=env, stdout=lf, stderr=subprocess.STDOUT,
                             start_new_session=True)
        running[j["name"]] = (p, g); busy |= set(g)
        log(f"start {j['name']} gpus={g} try={tries[j['name']]}")
        time.sleep(a.stagger)
    time.sleep(20)
failed = [j["name"] for j in jobs if j["name"] not in done]
log(f"phase {outname} finished: {len(done & {j['name'] for j in jobs})}/{len(jobs)} ok, failed {failed}")
