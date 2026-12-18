"""One model-scoped execution cache. Plans and prepared launches share no input values."""

import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F

from hipc_attention import Config, DemoCosts, prepare, profile, schedule
from hipc_attention.profiling import signature

from .layouts import read_patterns, save_patterns


class Attention:
    def __init__(self, family, method, options):
        if method not in ("full", "rowwise", "sdpa", "native"):
            raise ValueError("method must be full, rowwise, sdpa or native")
        self.family, self.method, self.options = family, method, options
        self.backend = options["backend"]
        self.block = options["block"]
        self.patterns, self.calls, self.stats = {}, OrderedDict(), {}
        self.max_calls = 48
        self.loaded = read_patterns(options["mask"], family) if options.get("mask") else None
        if method == "native" and (self.loaded is not None or options.get("export_mask")):
            raise ValueError("native attention owns its masks")

    def save(self, path):
        save_patterns(path, self.family, self.patterns)

    def __call__(self, site, build, q, k, v):
        if self.method == "native":
            raise ValueError("native method is available for Hugging Face encoders only")
        q, k, v = (x.contiguous() for x in (q, k, v))
        key = (site, tuple(q.shape), tuple(k.shape), tuple(v.shape), q.dtype, q.device)
        if key not in self.calls:
            # Site names encode sequence length or stage/grid dimensions.
            if site not in self.patterns:
                pattern = build()
                if self.loaded is not None:
                    if site not in self.loaded:
                        raise ValueError(f"mask file lacks required site {site}")
                    saved = self.loaded[site]
                    if saved.csr != pattern.csr or (saved.valid is None) != (pattern.valid is None):
                        raise ValueError(f"mask at {site} conflicts with model configuration")
                    if saved.valid is not None and not torch.equal(saved.valid, pattern.valid):
                        raise ValueError(f"token mask mismatch at {site}")
                    pattern = saved
                self.patterns[site] = pattern
            p = self.patterns[site]
            if (p.csr.nq, p.csr.nk) != (q.size(-2), k.size(-2)):
                raise ValueError("layout does not match the sequence length")
            if self.method == "sdpa":
                keep = p.dense(q.device)

                def fn(a, b, c):
                    return F.scaled_dot_product_attention(a, b, c, attn_mask=keep, dropout_p=0.0)

                self.stats[site] = {"method": "sdpa", "blocks": len(p.csr.col_idx)}
            else:
                cfg = Config(
                    slots=self.options.get("slots", 16),
                    mode="rowwise" if self.method == "rowwise" else "hypergraph",
                )
                if self.options.get("demo_costs", False):
                    costs = DemoCosts()
                else:
                    sig = signature(p.csr, q, v, self.backend, p.valid is not None)
                    digest = hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[
                        :16
                    ]
                    cache = Path(self.options["profiles"]) / f"model-{digest}.json"
                    costs = profile(
                        p.csr,
                        q,
                        k,
                        v,
                        backend=self.backend,
                        config=cfg,
                        cache=cache,
                        masked=p.valid is not None,
                        warmup=self.options.get("profile_warmup", 10),
                        repeats=self.options.get("profile_repeats", 100),
                    )
                plan = schedule(p.csr, costs, cfg)
                fn = prepare(plan, q, k, v, backend=self.backend, valid_tiles=p.valid)
                self.stats[site] = plan.summary()
            self.calls[key] = fn
            # Bound GPU memory for evaluation sets containing many distinct lengths.
            if len(self.calls) > self.max_calls:
                old, _ = self.calls.popitem(last=False)
                if not self.options.get("export_mask") and not any(
                    k[0] == old[0] for k in self.calls
                ):
                    self.patterns.pop(old[0], None)
        self.calls.move_to_end(key)
        return self.calls[key](q, k, v)
