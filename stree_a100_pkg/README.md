# ST-Tree (Sampled-Trunk Tree) on SGLang 1.0.0 — 8×A100 experiment package

Lossless speculative sampling for MTP drafters (Qwen3.5): a sampled trunk that is always kept is inserted into the EAGLE-2
dynamic draft tree, verified with token-level or generalized traversal verification (GTV). Implemented as a patch on SGLang 1.0.0
(in the code the method is called hedge / rheo; `HEDGE_L` is the trunk length L).

- `patches/sglang-1.0.0_stree.patch` — the patch (11 files; `rheo_utils.py` holds the CUDA kernels, JIT-built at first use)
- `overlay/` — the patched files in full, used by `setup/install_env.sh` to verify the patched runtime
- `setup/install_env.sh` — environment + patched runtime
- `scripts/` — experiment scheduler (Qwen3.5-35B-A3B on 4 GPUs per job, concurrency 1–256, 6 methods x 2 temperatures x 3 repeats),
  per-subset benchmark client (subsets are repeated to keep every concurrency slot busy), summaries
- `tests/` — kernel-level and end-to-end lossless checks

Flags: `--speculative-algorithm NEXTN --speculative-rheo-m 0 --speculative-rheo-verify traversal --speculative-eagle-topk 2`
plus the environment variable `HEDGE_L=4` for ST-Tree. Full instructions: [AGENT.md](AGENT.md) (Chinese).
