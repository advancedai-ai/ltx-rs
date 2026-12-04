"""Parity fixtures for the image (I2V) path of LTX-2.5's prompt enhancer:
diffusers 0.43.0's `enhance_prompt(image=...)` prep (`_prepare_enhance_image`,
PIL bicubic to a 896 long side), transformers' `Gemma4ImageProcessor`
(torchvision uint8 bicubic antialias resize, patchify, positions), the
Gemma 4 vision tower (clipped linears, axial 2-D RoPE, position table, 3x3
pooling) + `embed_vision`, and greedy generation from an image + text prompt.

Writes crates/ltx-text/tests/fixtures/enhancer_vision_tiny.safetensors:

  resize.*      random uint8 RGB images and their PIL (`pil.*`) and
                torchvision (`tv.*`) bicubic resizes, up and down; the
                diffusers prep at a small long side (`prep.*`).
  sizes         `get_aspect_ratio_preserving_size` for the released processor
                (patch 16, 280 soft tokens, pooling 3) on several (h, w).
  tiny model    a tiny random Gemma4ForConditionalGeneration with a vision
                tower (hidden 32, 2 layers, head 16, patch 4, clipped linears
                with finite bounds) and the text config of
                fixtures_enhancer.py; image tokens 297 / boi 298 / eoi 299.
  vision.*      the processor (patch 4, 70 soft tokens) on a 30x50 image:
                its resized uint8 image, pixel_values / positions (real rows),
                the tower's pooled features (`get_image_features`'s
                last_hidden_state) and the embedded soft tokens.
  gen.*         greedy `generate` (16 tokens, no_repeat_ngram_size 5) on
                [pads] text <boi> <image>*n <eoi> text: ids, mask, generated,
                logits.

and crates/ltx-text/tests/fixtures/enhancer_vision_strings.json: the I2V
input ids the real processor (+ tokenizer) makes for an 832x480 condition
frame after diffusers' prep.

Versions behind the committed files (2026-12-04): torch 2.15.0+cpu,
torchvision 0.29.2+cpu, Pillow 13.0.0, transformers 5.25.0, diffusers 0.43.0.

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_enhancer_vision.py [processor dir]
"""
import json
import pathlib
import sys

import numpy as np
import PIL.Image
import torch
from safetensors.torch import save_file
from torchvision.transforms.v2 import functional as tvF

import diffusers
import transformers
from transformers.models.gemma4 import configuration_gemma4 as C
from transformers.models.gemma4.image_processing_gemma4 import Gemma4ImageProcessor, get_aspect_ratio_preserving_size
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration
from diffusers.pipelines.ltx2.prompt_enhancement import _prepare_enhance_image, _pad_inputs_for_attention_alignment
from diffusers.pipelines.ltx2 import utils as U

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fixtures_enhancer import TEXT  # noqa: E402

root = pathlib.Path(__file__).resolve().parents[2]
fx = root / "crates/ltx-text/tests/fixtures"

VISION = dict(
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=2,
    head_dim=16,
    patch_size=4,
    pooling_kernel_size=3,
    position_embedding_size=64,
    use_clipped_linears=True,
    standardize=False,
    rms_norm_eps=1e-6,
)


def u8(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to(torch.uint8)


def resize_cases(out):
    rng = np.random.default_rng(1)
    imgs = {"a": rng.integers(0, 256, (27, 41, 3), dtype=np.uint8), "b": rng.integers(0, 256, (64, 48, 3), dtype=np.uint8)}
    # Smooth one so rounding is not all at the clip.
    yy, xx = np.mgrid[0:64, 0:48]
    imgs["b"] = np.clip(imgs["b"] * 0.3 + np.stack([xx * 4, yy * 3, (xx + yy) * 2], -1), 0, 255).astype(np.uint8)
    for name, a in imgs.items():
        out[f"resize.{name}"] = u8(a)
        h, w = a.shape[:2]
        for (th, tw) in [(h * 2 + 3, w * 3 - 1), (h // 2 + 1, w // 3 + 2), (h + 7, w // 2), (h, w * 2 + 1)]:
            pil = np.asarray(PIL.Image.fromarray(a).resize((tw, th), resample=PIL.Image.Resampling.BICUBIC))
            out[f"pil.{name}.{th}x{tw}"] = u8(pil)
            t = tvF.resize(torch.from_numpy(a).permute(2, 0, 1).contiguous(), [th, tw], interpolation=tvF.InterpolationMode.BICUBIC, antialias=True)
            out[f"tv.{name}.{th}x{tw}"] = t.permute(1, 2, 0).contiguous()
        prep = np.asarray(_prepare_enhance_image(PIL.Image.fromarray(a), long_side=50))
        out[f"prep.{name}"] = u8(prep)
    sizes = []
    for h, w in [(516, 896), (896, 516), (480, 832), (896, 896), (100, 1500), (1500, 60), (504, 896), (673, 896)]:
        th, tw = get_aspect_ratio_preserving_size(h, w, 16, 280 * 9, 3)
        sizes.append([h, w, th, tw])
    out["sizes"] = torch.tensor(sizes, dtype=torch.int64)


def build():
    torch.manual_seed(0)
    text = dict(TEXT)
    cfg = C.Gemma4Config(
        text_config=C.Gemma4TextConfig(**text),
        vision_config=C.Gemma4VisionConfig(**VISION),
        audio_config=None,
        image_token_id=297,
        boi_token_id=298,
        eoi_token_id=299,
    )
    cfg.text_config._attn_implementation = "eager"
    cfg.vision_config._attn_implementation = "eager"
    m = Gemma4ForConditionalGeneration(cfg).float().eval()
    g = torch.Generator().manual_seed(4)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.copy_(1.0 + 0.3 * torch.randn(p.shape, generator=g))
            if name.startswith("model.language_model.embed_tokens"):
                p.copy_(torch.randn(p.shape, generator=g))
            if name.endswith("position_embedding_table"):
                p.copy_(0.5 * torch.randn(p.shape, generator=g))
        for name, b in m.named_buffers():
            if name.endswith("layer_scalar"):
                b.copy_(0.7 + 0.6 * torch.rand(b.shape, generator=g))
            if name.endswith("input_min"):
                b.fill_(-(1.0 + 2.0 * torch.rand(1, generator=g).item()))
            if name.endswith("input_max"):
                b.fill_(1.0 + 2.0 * torch.rand(1, generator=g).item())
            if name.endswith("output_min"):
                b.fill_(-(0.5 + 1.5 * torch.rand(1, generator=g).item()))
            if name.endswith("output_max"):
                b.fill_(0.5 + 1.5 * torch.rand(1, generator=g).item())
    m.generation_config.eos_token_id = None
    m.generation_config.pad_token_id = 0
    return m


def tiny(out):
    m = build()
    rng = np.random.default_rng(2)
    yy, xx = np.mgrid[0:30, 0:50]
    img = np.clip(rng.integers(0, 256, (30, 50, 3)) * 0.4 + np.stack([xx * 3, yy * 5, 128 + 0 * xx], -1), 0, 255).astype(np.uint8)
    proc = Gemma4ImageProcessor(patch_size=4, max_soft_tokens=70, pooling_kernel_size=3)
    pi = proc(images=PIL.Image.fromarray(img), return_tensors="pt")
    n_soft = int(pi["num_soft_tokens_per_image"][0])
    pos = pi["image_position_ids"][0]
    real = (pos != -1).all(-1)
    nreal = int(real.sum())
    ph, pw = int(pos[real][:, 1].max()) + 1, int(pos[real][:, 0].max()) + 1
    resized = tvF.resize(torch.from_numpy(img).permute(2, 0, 1).contiguous(), [ph * 4, pw * 4], interpolation=tvF.InterpolationMode.BICUBIC, antialias=True)
    out["vision.image"] = u8(img)
    out["vision.resized"] = resized.permute(1, 2, 0).contiguous()
    out["vision.pixel_values"] = pi["pixel_values"][0, :nreal].float().contiguous()
    out["vision.positions"] = pos[:nreal].to(torch.int64).contiguous()
    with torch.no_grad():
        f = m.model.get_image_features(pi["pixel_values"], pi["image_position_ids"], return_dict=True)
    out["vision.pooled"] = f.last_hidden_state.float().contiguous()
    out["vision.embedded"] = torch.cat(f.pooler_output, 0).float().contiguous()
    print(f"vision: {nreal} patches ({ph}x{pw}) -> {n_soft} soft tokens")

    g = torch.Generator().manual_seed(6)
    pre = torch.randint(3, 297, (7,), generator=g)
    post = torch.randint(3, 297, (6,), generator=g)
    ids = torch.cat([pre, torch.tensor([298] + [297] * n_soft + [299]), post])[None]

    class Inputs(dict):
        __getattr__ = dict.__getitem__

    inp = Inputs(input_ids=ids, attention_mask=torch.ones_like(ids))
    inp = _pad_inputs_for_attention_alignment(inp, pad_token_id=0)
    with torch.no_grad():
        r = m.generate(
            input_ids=inp["input_ids"],
            attention_mask=inp["attention_mask"],
            pixel_values=pi["pixel_values"],
            image_position_ids=pi["image_position_ids"],
            max_new_tokens=16,
            do_sample=False,
            no_repeat_ngram_size=5,
            output_logits=True,
            return_dict_in_generate=True,
        )
    gen = r.sequences[0, inp["input_ids"].shape[1]:]
    print("generated", gen.tolist())
    out["gen.input_ids"] = inp["input_ids"][0].to(torch.int64)
    out["gen.attention_mask"] = inp["attention_mask"][0].to(torch.int64)
    out["gen.generated"] = gen.to(torch.int64).contiguous()
    out["gen.logits"] = torch.cat(r.logits, 0).float().contiguous()
    sd = {k: v.detach().float().contiguous() for k, v in m.state_dict().items() if k != "lm_head.weight"}
    return sd


def strings(proc_dir):
    from transformers import AutoProcessor

    p = AutoProcessor.from_pretrained(proc_dir)
    rng = np.random.default_rng(3)
    frame = PIL.Image.fromarray(rng.integers(0, 256, (480, 832, 3), dtype=np.uint8))
    img = _prepare_enhance_image(frame)
    prompt = "A red fox runs through fresh snow at dawn"
    msgs = [
        {"role": "system", "content": U.LTX2_5_I2V_DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"User Raw Input Prompt: {prompt}."}]},
    ]
    template = p.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    mi = p(text=template, images=img, return_tensors="pt")
    pad = p.tokenizer.pad_token_id if p.tokenizer.pad_token_id is not None else 0
    mi = _pad_inputs_for_attention_alignment(mi, pad_token_id=pad)
    out = {
        "versions": {"transformers": transformers.__version__, "diffusers": diffusers.__version__},
        "prompt": prompt,
        "frame": [832, 480],
        "prepared": list(img.size),
        "pixel_rows": int((mi["image_position_ids"][0] != -1).all(-1).sum()),
        "num_soft_tokens": int(mi["num_soft_tokens_per_image"][0]) if "num_soft_tokens_per_image" in mi else None,
        "input_ids": mi["input_ids"][0].tolist(),
        "attention_mask": mi["attention_mask"][0].tolist(),
    }
    (fx / "enhancer_vision_strings.json").write_text(json.dumps(out) + "\n")
    print("wrote strings:", out["prepared"], out["pixel_rows"], len(out["input_ids"]))


if __name__ == "__main__":
    out = {}
    resize_cases(out)
    sd = tiny(out)
    tensors = {**sd, **out}
    p = fx / "enhancer_vision_tiny.safetensors"
    save_file(tensors, str(p), metadata={"torch": torch.__version__, "transformers": transformers.__version__, "diffusers": diffusers.__version__})
    print("wrote", p, p.stat().st_size)
    strings(sys.argv[1] if len(sys.argv) > 1 else "/tmp/claude-0/text2/hf/processor")
