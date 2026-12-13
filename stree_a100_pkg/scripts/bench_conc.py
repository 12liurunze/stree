# Concurrent SpecBench client, measured per subset: for every concurrency C and every subset, that subset's prompts
# alone go through a thread pool of size C.
# A subset is repeated (only its own prompts) until it has at least --min-factor x C requests (default 4 x C; e.g. C=256: a
# 80-prompt subset is run 13 times = 1040 requests, HumanEval 7 times = 1148).
# Two throughputs per run:
#   throughput = total tokens / wall time (includes the drain phase at the end, where < C requests are in flight)
#   steady     = tokens generated while the queue was non-empty (all C slots busy) / that time; tokens of a request
#                are spread uniformly over its lifetime. This is the main metric.
# Writes <out>/conc_<C>_<subset>.jsonl; prints "CONC <C> SUB <subset> ..." lines and "CONC_DONE <C>".
import argparse, json, math, os, time, requests
from concurrent.futures import ThreadPoolExecutor
from transformers import AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, required=True); p.add_argument("--model", required=True)
p.add_argument("--data", required=True); p.add_argument("--out", required=True)
p.add_argument("--conc", default="4,16,32"); p.add_argument("--max-new", type=int, default=512)
p.add_argument("--chat-kwargs", default="{}"); p.add_argument("--temperature", type=float, default=1.0)
p.add_argument("--min-factor", type=float, default=4.0)
p.add_argument("--subsets", default="", help="comma list; default all categories in the data file")
a = p.parse_args()
tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
kw = json.loads(a.chat_kwargs)
rows = [json.loads(l) for l in open(a.data)]
cats = a.subsets.split(",") if a.subsets else sorted({r["category"] for r in rows})
items = {}
for c in cats:
    items[c] = [(f"{c}:{i}", tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                                    add_generation_prompt=True, **kw))
                for i, q in enumerate(r["prompt"] for r in rows if r["category"] == c)]
url = f"http://127.0.0.1:{a.port}/generate"
sp = {"temperature": a.temperature, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "max_new_tokens": a.max_new}


def one(it):
    for k in range(3):  # retry transient connection errors; the latency of the successful attempt is recorded
        t0 = time.time()
        try:
            r = requests.post(url, json={"text": it[1], "sampling_params": sp}, timeout=7200).json()
            break
        except requests.exceptions.ConnectionError:
            if k == 2:
                raise
            print(f"retry {it[0]}", flush=True); time.sleep(1)
    m = r["meta_info"]
    return {"tag": it[0], "out_tokens": m["completion_tokens"], "verify_ct": m.get("spec_verify_ct") or m["completion_tokens"],  # AR: one token per round
            "t_start": t0, "t_end": time.time(), "text": r["text"]}


for C in map(int, a.conc.split(",")):
    with ThreadPoolExecutor(C) as ex:   # warmup (server-side CUDA graphs / allocator at this batch size)
        list(ex.map(one, (items[cats[0]] * math.ceil(C / len(items[cats[0]])))[:C]))
    for s, its in items.items():
        copies = max(1, math.ceil(a.min_factor * C / len(its)))
        work = [(f"{t}#{k}", x) for k in range(copies) for t, x in its]
        t0 = time.time()
        with ThreadPoolExecutor(C) as ex:
            recs = list(ex.map(one, work))
        wall = time.time() - t0
        for r in recs:
            r["t_start"] = round(r["t_start"] - t0, 3); r["t_end"] = round(r["t_end"] - t0, 3)
            r["e2e_s"] = round(r["t_end"] - r["t_start"], 3)
        # steady window: from start until the last request was dispatched (queue empty afterwards)
        w_end = max(r["t_start"] for r in recs)
        if len(recs) > C and w_end > 0:
            tok_w = sum(r["out_tokens"] * max(0.0, min(r["t_end"], w_end) - r["t_start"]) / max(r["e2e_s"], 1e-6)
                        for r in recs)
            steady = tok_w / w_end
        else:  # fewer requests than slots: no steady phase
            steady = float("nan")
        with open(os.path.join(a.out, f"conc_{C}_{s}.jsonl"), "w") as f:
            for r in recs: f.write(json.dumps(r) + "\n")
        t = sum(r["out_tokens"] for r in recs); v = sum(r["verify_ct"] for r in recs)
        print(f"CONC {C} SUB {s} reqs {len(recs)} tokens {t} verify {v} acc_len {t / v:.4f} wall {wall:.1f} "
              f"throughput {t / wall:.1f} steady {steady:.1f} steady_s {w_end:.1f} "
              f"mean_lat {sum(r['e2e_s'] for r in recs) / len(recs):.2f}", flush=True)
    print(f"CONC_DONE {C}", flush=True)
print("BENCH_DONE", flush=True)
