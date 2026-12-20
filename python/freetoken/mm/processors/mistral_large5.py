"""Image processor for Mistral native releases (pixtral-style patch grid).

Preprocessing follows mistral_common ImageEncoder: RGB over white, longest-edge
downscale to max_image_size, cubic resize to whole merged patch blocks, and the
CLIP statistics. The prompt block repeats [IMG] * merged_w + [IMG_BREAK] per
merged row, with the final break replaced by [IMG_END]; only the [IMG] slots
carry embeddings.
"""

from __future__ import annotations

import io
from typing import Any

import torch
from freetoken.message import MMItem
from freetoken.mm import mm_pad_value
from freetoken.mm.config import MultimodalConfig
from freetoken.mm.processor import MMProcessor, MMResult, PromptReplacement, content_hash

IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)


def _find_image_blocks(
    ids: list[int], img: int, brk: int, end: int
) -> list[tuple[int, int]]:
    """Half-open spans of rendered image blocks: one or more image tokens,
    optionally split by break tokens, closed by an end token."""

    blocks: list[tuple[int, int]] = []
    i = 0
    while i < len(ids):
        if ids[i] != img:
            i += 1
            continue
        start = i
        while i < len(ids) and ids[i] == img:
            i += 1
        valid = True
        while i < len(ids) and ids[i] == brk:
            i += 1
            if i >= len(ids) or ids[i] != img:
                valid = False  # a break with no row after it is not a block
                break
            while i < len(ids) and ids[i] == img:
                i += 1
        if valid and i < len(ids) and ids[i] == end:
            i += 1
            blocks.append((start, i))
        else:
            i = start + 1  # not a closed block; resume after its first token
    return blocks


class MistralLarge5MMProcessor(MMProcessor):
    def __init__(self, hf_config: Any, model_path: str, mm: MultimodalConfig) -> None:
        super().__init__(model_path, mm)
        ve = hf_config.vision_encoder  # plain dict: RawConfigShim only wraps *_config names
        self.patch = ve["patch_size"]
        self.merge = ve.get("spatial_merge_size", 2)
        self.max_size = ve.get("max_image_size", ve.get("image_size", 1540))
        self.image_token_id = ve["image_token_id"]
        self.break_token_id = ve["image_break_token_id"]
        self.end_token_id = ve["image_end_token_id"]
        self.placeholder = [self.image_token_id]
        self.patch_dim = 3 * self.patch * self.patch

    def apply(self, input_ids: torch.Tensor, images: list[bytes]) -> MMResult:
        ids = input_ids.tolist()
        # the tokenized template render places one closed [IMG]...[IMG_END] block
        # per image (a 1x1 placeholder); expand each into the real patch grid.
        blocks = _find_image_blocks(
            ids, self.image_token_id, self.break_token_id, self.end_token_id
        )
        if not blocks:
            return super().apply(input_ids, images)
        if len(blocks) != len(images):
            raise ValueError(
                f"prompt renders {len(blocks)} image placeholders but the request "
                f"carries {len(images)} images"
            )
        from PIL import Image

        pils = [Image.open(io.BytesIO(raw)) for raw in images]
        items = self.process(pils)
        out: list[int] = []
        cursor = 0
        for (lo, hi), item in zip(blocks, items):
            repl = self.prompt_replacement(item)
            out.extend(ids[cursor:lo])
            base = len(out)
            full = list(repl.full)
            spans = repl.embed_spans()
            for a, b in spans:
                full[a:b] = [item.pad_value] * (b - a)
            out.extend(full)
            item.offsets = [[base + a, base + b] for a, b in spans]
            item.validate()
            cursor = hi
        out.extend(ids[cursor:])
        positions, delta = self.positions(len(out), items) or (None, 0)
        return MMResult(torch.tensor(out, dtype=input_ids.dtype), items, positions, delta)

    def process(self, images: list[Any]) -> list[MMItem]:
        from PIL import Image

        items: list[MMItem] = []
        for img in images:
            if not hasattr(img, "size"):  # base apply() opens PIL; accept raw bytes too
                img = Image.open(io.BytesIO(img))
            x = self._preprocess(img)
            item_hash = content_hash(x)
            items.append(
                MMItem(
                    modality="image",
                    hash=item_hash,
                    pad_value=mm_pad_value(item_hash),
                    offsets=[],
                    feature=x,
                    model_specific_data={"grid": list(x.grid)},  # type: ignore[attr-defined]
                )
            )
        return items

    def _preprocess(self, img: Any) -> torch.Tensor:
        from PIL import Image

        if img.mode != "RGB":
            if img.mode != "RGBA":
                img = img.convert("RGBA")
            white = Image.new("RGBA", img.size, "WHITE")
            white.paste(img, (0, 0), img)
            img = white.convert("RGB")
        w, h = img.size
        ratio = max(h / self.max_size, w / self.max_size)
        if ratio > 1:
            w = max(round(w / ratio), 1)
            h = max(round(h / ratio), 1)
        num_w = ((w - 1) // (self.patch * self.merge) + 1) * self.merge
        num_h = ((h - 1) // (self.patch * self.merge) + 1) * self.merge
        size = (num_w * self.patch, num_h * self.patch)
        try:
            import cv2
            import numpy as np

            arr = cv2.resize(
                np.array(img, dtype=np.float32), size, interpolation=cv2.INTER_CUBIC
            )
            mean = np.asarray(IMAGE_MEAN, dtype=np.float32)
            std = np.asarray(IMAGE_STD, dtype=np.float32)
            arr = (arr / np.float32(255.0) - mean) / std
            x = torch.from_numpy(arr.transpose(2, 0, 1))
        except ImportError:
            import torchvision.transforms.functional as TF

            x = TF.normalize(
                TF.resize(
                    TF.to_tensor(img),
                    [size[1], size[0]],
                    interpolation=TF.InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                IMAGE_MEAN,
                IMAGE_STD,
            )
        p = self.patch
        patches = x.view(3, num_h, p, num_w, p).permute(1, 3, 0, 2, 4)
        out = patches.reshape(num_h * num_w, self.patch_dim).to(torch.bfloat16)
        out.grid = (num_h, num_w)  # type: ignore[attr-defined]
        return out

    def prompt_replacement(self, item: MMItem) -> PromptReplacement:
        h, w = item.model_specific_data["grid"]
        mh, mw = h // self.merge, w // self.merge
        full: list[int] = []
        is_embed: list[bool] = []
        for _ in range(mh):
            full.extend([self.image_token_id] * mw)
            is_embed.extend([True] * mw)
            full.append(self.break_token_id)
            is_embed.append(False)
        full[-1] = self.end_token_id
        return PromptReplacement(full=full, is_embed=is_embed)

    def positions(self, length: int, items: list[MMItem]) -> Any:
        return None

    def dummy_items(self, dtype: torch.dtype, device: Any) -> list[MMItem]:
        m = self.merge
        return [MMItem(
            modality="image",
            hash=0,
            pad_value=0,
            offsets=[[0, 1]],
            feature=torch.zeros(m * m, self.patch_dim, dtype=torch.bfloat16, device=device),
            model_specific_data={"grid": [m, m]},
        )]


__all__ = ["MistralLarge5MMProcessor"]
