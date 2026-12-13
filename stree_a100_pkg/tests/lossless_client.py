# Lossless check, sampling side: many short ignore_eos continuations of fixed raw prompts; writes token-id tuples.
import argparse, json, requests
from concurrent.futures import ThreadPoolExecutor
p = argparse.ArgumentParser()
p.add_argument("--port", type=int, required=True); p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=4000); p.add_argument("--len", type=int, default=8)
p.add_argument("--temps", default="1.0,0.6"); p.add_argument("--conc", type=int, default=64)
p.add_argument("--prompts", default="0,1,2,3")
a = p.parse_args()
PROMPTS = ["Once upon a time", "The best way to learn a new language is", "Here is a list of random words:",
           "def fibonacci(n):"]
url = f"http://127.0.0.1:{a.port}/generate"
def one(arg):
    t, pr = arg
    sp = {"temperature": t, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "max_new_tokens": a.len, "ignore_eos": True}
    r = requests.post(url, json={"text": pr, "sampling_params": sp}, timeout=600).json()
    return r["output_ids"], r["meta_info"].get("spec_verify_ct")
res = {}
for t in map(float, a.temps.split(",")):
    for pi in map(int, a.prompts.split(",")):
        pr = PROMPTS[pi]
        with ThreadPoolExecutor(a.conc) as ex:
            out = list(ex.map(one, [(t, pr)] * a.n))
        res[f"T{t}_p{pi}"] = [o[0] for o in out]
        v = [o[1] for o in out if o[1] is not None]
        print(f"T={t} prompt{pi} n={len(out)} mean_verify={sum(v) / max(len(v), 1):.2f}", flush=True)
json.dump(res, open(a.out, "w"))
print("LOSSLESS_DONE", flush=True)
