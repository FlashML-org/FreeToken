#!/usr/bin/env python3
"""Dump the target's input embedding table from an FTW checkpoint as float16 .npy [V, H].

    python extract_embed.py $CKPT embed.npy [TENSOR_NAME]

Without TENSOR_NAME it takes the one tensor named ``embed_tokens.weight`` (Qwen, GLM, ...) or
``embed.weight`` (DeepSeek-V4), with any module prefix.
"""
import re, sys

import numpy as np
import torch

from freetoken.checkpoint.ftw import FTWReader

r = FTWReader(sys.argv[1])
if len(sys.argv) > 3:
    ents = [e for e in r.entries("weight") if e["name"] == sys.argv[3]]
else:
    ents = [e for e in r.entries("weight") if re.search(r"(^|\.)(embed_tokens|embed)\.weight$", e["name"])]
print([e["name"] for e in ents])
if len(ents) != 1:
    # an MTP head can carry its own table; name the target's one explicitly
    sys.exit(f"expected one embedding table, found {len(ents)}; pass its tensor name as the third argument")
e = ents[0]
n = int(e["nbytes"])
buf = bytearray((n + 4095) // 4096 * 4096)
r.read_into(memoryview(buf), e)
DT = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
t = torch.frombuffer(buf, dtype=DT[e["dtype"]], count=n // torch.empty((), dtype=DT[e["dtype"]]).element_size()).reshape(e["shape"])
np.save(sys.argv[2], t.to(torch.float16).numpy())
print(t.shape)
