"""BigBird encoder with a reproducible shared-head static block pattern."""

from . import layouts
from .language import CandidateRanker, split_heads


def patterns(n, block, random_blocks, seed):
    return {
        f"bigbird-{n}-{block}-{random_blocks}-{seed}": lambda: layouts.bigbird(
            n, block, random_blocks, seed
        )
    }


class BigBird(CandidateRanker):
    def __init__(self, router, options):
        from transformers import BigBirdConfig, BigBirdModel

        folder = options.get("encoder_dir")
        if folder:
            encoder = BigBirdModel.from_pretrained(
                folder, local_files_only=True, use_safetensors=True, add_pooling_layer=False
            )
        else:
            encoder = BigBirdModel(BigBirdConfig(**options["encoder"]), add_pooling_layer=False)
        super().__init__(encoder, router, options)
        self.random = encoder.config.num_random_blocks
        if router.method != "native" and router.block != encoder.config.block_size:
            raise ValueError("the configured block size must match the BigBird encoder")

    def native(self, ids):
        # A short input can permanently switch HF BigBird to full attention.
        if (
            self.encoder.config.attention_type == "block_sparse"
            and ids.size(1) <= (5 + 2 * self.random) * self.encoder.config.block_size
        ):
            raise ValueError("native BigBird input is too short for block_sparse attention")
        return self.encoder(input_ids=ids, return_dict=True).last_hidden_state

    def attend(self, attn, x, layer_index):
        seed = self.cfg.get("mask_seed", 17)
        site, build = next(iter(patterns(x.size(1), self.router.block, self.random, seed).items()))
        return self.router(
            site,
            build,
            *(split_heads(f(x), self.heads) for f in (attn.query, attn.key, attn.value)),
        )
