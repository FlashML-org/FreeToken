#!/usr/bin/env python3
"""Extract every MoE layer's router weight (and the post-attention norm gain) from an FTW
checkpoint into an npz: gate [L, E, H] float32, norm [L, H] float32 (absent if not found),
bias [L, E] (DeepSeek selection bias, absent otherwise).

    python extract_router.py $CKPT router.npz
"""
import re, sys

import numpy as np
import torch

from freetoken.checkpoint.ftw import FTWReader

src, out = sys.argv[1], sys.argv[2]
r = FTWReader(src)
names = [e["name"] for e in r.entries("weight")]
gate_pat = re.compile(r"(?:model\.)?layers\.(\d+)\.(?:mlp|ffn)\.gate\.weight$")
norm_pat = re.compile(r"(?:model\.)?layers\.(\d+)\.(?:post_attention_layernorm|ffn_norm)\.weight$")
tid_pat = re.compile(r"(?:model\.)?layers\.(\d+)\.(?:mlp|ffn)\.gate\.tid2eid$")
bias_pat = re.compile(r"(?:model\.)?layers\.(\d+)\.(?:mlp|ffn)\.gate\.(?:bias|e_score_correction_bias)$")
g, nrm, b, tid = {}, {}, {}, {}
for n in names:
    for pat, d in ((gate_pat, g), (norm_pat, nrm), (bias_pat, b), (tid_pat, tid)):
        m = pat.search(n)
        if m:
            d[int(m.group(1))] = n
print(f"gates {len(g)} norms {len(nrm)} biases {len(b)} hash tables {len(tid)}")
if not g:
    print("\n".join(x for x in names if "gate" in x)[:3000]); sys.exit(1)


BY_NAME = {e["name"]: e for e in r.entries("weight")}
DT = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32, "bf16": torch.bfloat16, "fp32": torch.float32, "int64": torch.int64, "int32": torch.int32}


def read(name):
    e = BY_NAME[name]
    n = int(e["nbytes"])
    buf = bytearray((n + 4095) // 4096 * 4096)
    r.read_into(memoryview(buf), e)
    t = torch.frombuffer(bytes(buf[:n]), dtype=DT[e["dtype"]]).reshape(e["shape"])
    return t.float().numpy()


layers = sorted(g)
arrs = {"layers": np.array(layers), "gate": np.stack([read(g[l]) for l in layers])}
if len(nrm) >= len(layers):
    arrs["norm"] = np.stack([read(nrm[l]) for l in layers])
if b:
    arrs["bias"] = np.stack([read(b[l]) for l in sorted(b)]); arrs["bias_layers"] = np.array(sorted(b))
for l, name in sorted(tid.items()):
    arrs[f"tid2eid_L{l}"] = read(name).astype(np.int32)
np.savez(out, **arrs)
print({k: v.shape for k, v in arrs.items()})
