"""WikiHop candidate ranking with unpadded, single-sample inputs."""

from torch import nn


def split_heads(x, heads):
    b, n, d = x.shape
    return x.reshape(b, n, heads, d // heads).transpose(1, 2)


class CandidateRanker(nn.Module):
    def __init__(self, encoder, router, options):
        super().__init__()
        self.encoder = encoder
        self.router = router
        self.cfg = options
        c = encoder.config
        self.heads = c.num_attention_heads
        self.score = nn.Linear(c.hidden_size, 1, bias=False)
        self.lm_head = (
            nn.Linear(c.hidden_size, c.vocab_size, bias=False)
            if options.get("decode_head")
            else None
        )
        self.max_len = c.max_position_embeddings
        if c.is_decoder or getattr(c, "add_cross_attention", False):
            raise ValueError("only bidirectional encoders are supported")

    def encode(self, ids):
        if self.training:
            raise RuntimeError("call eval() for this inference adapter")
        if ids.ndim != 2 or ids.size(0) != 1 or not 1 <= ids.size(1) <= self.max_len:
            raise ValueError(f"one unpadded sequence with length in [1,{self.max_len}] required")
        if self.router.method == "native":
            return self.native(ids)
        x = self.encoder.embeddings(input_ids=ids)
        for i, layer in enumerate(self.encoder.encoder.layer):
            heads = self.attend(layer.attention.self, x, i)
            mixed = heads.transpose(1, 2).reshape_as(x)
            x = layer.attention.output(mixed, x)
            x = layer.output(layer.intermediate(x), x)
        return x

    def forward(self, ids, positions):
        x = self.encode(ids)
        return self.score(x[0].index_select(0, positions)).squeeze(-1)

    def next_token(self, ids):
        if self.lm_head is None:
            raise ValueError("decode requires a trained next-token projection in the checkpoint")
        return self.lm_head(self.encode(ids)[:, -1]).argmax(dim=-1, keepdim=True)
