#!/usr/bin/env python3
"""Router logits for every captured token and layer: logits_L{l}.bin fp16 [N, E] in the trace
dir, computed as x_l @ G_l^T from the captured router inputs (GPU, chunked). A layer whose
logits the recorder already wrote (FREETOKEN_TRACE_LOGITS=1) or whose router inputs were not
kept is skipped.

    python precompute_logits.py $TRACE router.npz
"""
import os, sys

import numpy as np
import torch

import traces

t = traces.load(sys.argv[1])
R = np.load(sys.argv[2])
G = torch.from_numpy(R["gate"]).cuda()
for l in range(t.num_layers):
    out = os.path.join(t.root, f"logits_L{l:02d}.bin")
    h_path = os.path.join(t.root, f"prefill_h_L{l:02d}.bin")
    have = traces.logits_path(t.root, l)
    if have is not None and have != out:
        print("layer", l, "skipped: the recorder wrote", os.path.basename(have), flush=True)
        continue
    if not os.path.exists(h_path):
        print("layer", l, "skipped: no", os.path.basename(h_path), flush=True)
        continue
    src = np.memmap(h_path, dtype=np.float16, mode="r").reshape(-1, t.hidden)
    if have is not None and os.path.getsize(out) == src.shape[0] * G.shape[1] * 2:
        continue
    dst = np.memmap(out, dtype=np.float16, mode="w+", shape=(src.shape[0], G.shape[1]))
    for a in range(0, src.shape[0], 65536):
        x = torch.from_numpy(np.asarray(src[a:a + 65536])).cuda().float()
        dst[a:a + 65536] = (x @ G[l].T).half().cpu().numpy()
    dst.flush()
    print("layer", l, "done", flush=True)
