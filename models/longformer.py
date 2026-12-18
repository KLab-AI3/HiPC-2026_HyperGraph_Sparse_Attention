"""Longformer encoder with distinct projection sets for global and local queries."""

import torch

from . import layouts
from .language import CandidateRanker, split_heads


def patterns(n, block, radius, g):
    if not 0 <= g <= n:
        raise ValueError("global prefix exceeds sequence length")
    result = {}
    if g:
        result[f"global-{n}-{g}"] = lambda: layouts.full(g, n, block)
    if g < n:
        result[f"window-{n}-{radius}-{g}"] = lambda: layouts.longformer(n, block, radius, g)
    return result


class Longformer(CandidateRanker):
    def __init__(self, router, options):
        from transformers import LongformerConfig, LongformerModel

        folder = options.get("encoder_dir")
        if folder:
            encoder = LongformerModel.from_pretrained(
                folder, local_files_only=True, use_safetensors=True, add_pooling_layer=False
            )
        else:
            c = LongformerConfig(**options["encoder"])
            encoder = LongformerModel(c, add_pooling_layer=False)
        super().__init__(encoder, router, options)
        self.globals = options.get("global_prefix", 1)
        self.max_len -= encoder.config.pad_token_id + 1

    def native(self, ids):
        glob = torch.zeros_like(ids)
        glob[:, : self.globals] = 1
        return self.encoder(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            global_attention_mask=glob,
            return_dict=True,
        ).last_hidden_state

    def attend(self, attn, x, layer_index):
        n = x.size(1)
        g = min(n, self.globals)
        r = attn.one_sided_attn_window_size
        records = patterns(n, self.router.block, r, g)
        outputs = []
        for site, build in records.items():
            if site.startswith("global-"):
                tensors = (attn.query_global(x[:, :g]), attn.key_global(x), attn.value_global(x))
            else:
                tensors = (attn.query(x[:, g:]), attn.key(x), attn.value(x))
            outputs.append(self.router(site, build, *(split_heads(t, self.heads) for t in tensors)))
        return torch.cat(outputs, dim=2) if len(outputs) > 1 else outputs[0]
