"""Image processor for Mistral native releases (pixtral-style patch grid).

Preprocessing follows HF PixtralImageProcessor: rescale, normalize with the
CLIP statistics, longest-edge downscale then stretch to whole patches. The
prompt block repeats [IMG] * merged_w + [IMG_BREAK] per merged row, with the
final break replaced by [IMG_END]; only the [IMG] slots carry embeddings.
"""

from __future__ import annotations

import io
import math
from typing import Any

import torch
from freetoken.message import MMItem
from freetoken.mm import mm_pad_value
from freetoken.mm.config import MultimodalConfig
from freetoken.mm.processor import MMProcessor, PromptReplacement, content_hash

IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)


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

    def process(self, images: list[Any]) -> list[MMItem]:
        from PIL import Image

        items: list[MMItem] = []
        for img in images:
            if not hasattr(img, "size"):  # base apply() opens PIL; accept raw bytes too
                img = Image.open(io.BytesIO(img)).convert("RGB")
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
        w, h = img.size
        ratio = max(w, h) / self.max_size
        if ratio > 1:
            w, h = math.floor(w / ratio), math.floor(h / ratio)
        num_w = (w - 1) // self.patch + 1
        num_h = (h - 1) // self.patch + 1
        # merging_layer reshapes to (h//2, 2, w//2, 2, d): patch counts must be
        # multiples of spatial_merge_size or the view blows up mid-request.
        num_w = (num_w + self.merge - 1) // self.merge * self.merge
        num_h = (num_h + self.merge - 1) // self.merge * self.merge
        import torchvision.transforms.functional as TF

        t = TF.resize(
            TF.to_tensor(img.resize((num_w * self.patch, num_h * self.patch))),
            [num_h * self.patch, num_w * self.patch],
        )
        mean = torch.tensor(IMAGE_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGE_STD).view(3, 1, 1)
        x = (t - mean) / std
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
            offsets=[[0, m * m + m]],
            feature=torch.zeros(m * m, self.patch_dim, dtype=torch.bfloat16, device=device),
            model_specific_data={"grid": [m, m]},
        )]


__all__ = ["MistralLarge5MMProcessor"]
