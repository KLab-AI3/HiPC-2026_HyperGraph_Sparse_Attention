"""Shared adapter lifecycle. Real evaluations must opt into actual data and weights."""

from importlib.resources import files
from pathlib import Path

import torch
from hipc_model_configs import load_config

from models.attention import Attention


def settings(family, device, opts):
    opt = dict(opts or {})
    cfg = load_config(family, opt.get("config"))
    demo = bool(opt.get("demo"))
    if demo and any(opt.get(k) for k in ("data", "checkpoint", "tokenizer", "encoder_dir")):
        raise ValueError("--demo runs isolated fixtures. Remove it when using real inputs.")
    if not demo and (not opt.get("data") or not opt.get("checkpoint")):
        raise ValueError("provide --data and --checkpoint, or use --demo for a forward check")
    if opt.get("limit") is not None and opt["limit"] < 1:
        raise ValueError("limit must be positive")
    if opt.get("size") is not None and opt["size"] < 1:
        raise ValueError("size must be positive")
    backend = opt.get("backend") or ("triton" if device.type == "cuda" else "torch")
    if backend == "triton" and device.type != "cuda":
        raise ValueError("Triton requires CUDA")
    cfg.update(
        backend=backend,
        profiles=opt.get("profiles") or "profiles",
        demo_costs=demo and not opt.get("measure_profile", False),
        mask=opt.get("mask"),
        export_mask=opt.get("export_mask"),
        encoder_dir=opt.get("encoder_dir"),
    )
    return cfg, opt, demo


def construct(model_cls, family, method, device, options):
    device = torch.device(device)
    cfg, opt, demo = settings(family, device, options)
    torch.manual_seed(opt.get("seed", 17))
    router = Attention(family, method, cfg)
    model = model_cls(router, cfg)
    if not demo:
        from safetensors.torch import load_file

        checkpoint = Path(opt["checkpoint"])
        if checkpoint.suffix != ".safetensors":
            raise ValueError("expected an entire model state_dict in .safetensors format")
        model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=True)
    dtype = getattr(torch, opt.get("dtype") or ("float16" if device.type == "cuda" else "float32"))
    if cfg["backend"] == "triton" and method in ("full", "rowwise") and dtype == torch.float32:
        raise ValueError("Triton expects fp16 or bf16")
    model.to(device=device, dtype=dtype).eval()
    model.dataset_kind = "fixture" if demo else "local"
    return model, cfg, opt, demo


def language_data(model_cls, family, method, device, options):
    from hipc_wikihop import WikiHop

    model, cfg, opt, demo = construct(model_cls, family, method, device, options)
    if demo:
        tokenizer = None
        path = files("hipc_wikihop").joinpath("example.json")
    else:
        from transformers import AutoTokenizer

        path = opt["data"]
        directory = opt.get("tokenizer") or opt.get("encoder_dir")
        if not directory:
            raise ValueError("supply a local --tokenizer directory")
        tokenizer = AutoTokenizer.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False
        )
        if len(tokenizer) > model.encoder.config.vocab_size:
            raise ValueError("tokenizer vocabulary exceeds the embedding table")
    length = opt.get("size") or min(model.max_len, cfg["max_length"])
    if length > model.max_len:
        raise ValueError(f"model supports at most {model.max_len} tokens")
    dataset = WikiHop(path, tokenizer, length, opt.get("limit"))
    if demo and opt.get("size"):
        # Synthetic token stretching is confined to explicitly requested fixtures.
        rows = []
        for i in range(len(dataset)):
            item = dataset[i]
            ids = item["ids"]
            extra = torch.arange(length - ids.size(1)).remainder(256).add(4).view(1, -1)
            item["ids"] = torch.cat((ids[:, :-1], extra, ids[:, -1:]), 1)
            rows.append(item)
        dataset = rows
    return model, dataset


def image_data(model_cls, family, method, device, options):
    from hipc_imagenet import ImageNet, sample_image

    model, cfg, opt, demo = construct(model_cls, family, method, device, options)
    size = opt.get("size") or cfg["resolution"]
    if demo:
        data = [sample_image(size)]
    else:
        data = ImageNet(
            opt["data"],
            size,
            cfg["classes"],
            mapping=opt.get("class_map"),
            limit=opt.get("limit"),
            crop_pct=cfg.get("crop_pct", 0.875),
        )
    return model, data


def transfer(model, item):
    p = next(model.parameters())
    return {
        k: v.to(device=p.device, dtype=p.dtype if v.is_floating_point() else v.dtype)
        if torch.is_tensor(v)
        else v
        for k, v in item.items()
    }


def predict(model, item):
    if model.dataset_kind == "fixture":
        raise ValueError("accuracy cannot be computed from demo weights")
    logits = model(**model_inputs(transfer(model, item)))
    if not torch.isfinite(logits).all():
        raise FloatingPointError("nonfinite model output")
    return int(logits.argmax(-1).item())


def model_inputs(item):
    if "image" in item:
        return {"image": item["image"].unsqueeze(0)}
    return {"ids": item["ids"], "positions": item["positions"]}


def forward(model, item):
    return model(**model_inputs(item))


def label(item):
    if item.get("label") is None:
        raise ValueError("selected record has no answer or class ID")
    return item["label"]


def prompt(item):
    return item["ids"]


def next_token(model, ids, use_cache=False):
    if use_cache:
        raise ValueError("the decode harness recomputes the entire context")
    return model.next_token(ids)
