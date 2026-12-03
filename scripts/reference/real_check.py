"""Real-weights check of an `ltx generate` run against diffusers (GPU, bf16).

    LTX_DUMP=dump.safetensors ltx generate --model-dir TREE ... --out ours
    python real_check.py TREE dump.safetensors ours.y4m OUT_DIR

1. Decodes our final latents with diffusers' AutoencoderKLLTX2Video and
   compares the frames with ours (PSNR), writing a contact sheet of the
   reference decode: if ours shows an artifact the reference decode of the
   same latents does not, the VAE port is at fault; if both show it, the
   latents are.
2. Runs diffusers' LTX2VideoTransformer3DModel on our step-0 inputs (packed
   latents, connector context, per-token timesteps) and compares the
   velocities with ours (relative error, cosine).

Writes OUT_DIR/real_check.json and OUT_DIR/ref_decode_sheet.png.
Versions: diffusers 0.43.0, torch 2.x cu128.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

tree, dump_path, ours_y4m, out_dir = map(Path, sys.argv[1:5])
out_dir.mkdir(parents=True, exist_ok=True)
dev, dt = "cuda", torch.bfloat16
f = safe_open(str(dump_path), "pt")
meta = f.metadata()
d = {k: f.get_tensor(k) for k in f.keys()}
lf, lh, lw = map(int, meta["latent"].split(","))
fps, na = float(meta["fps"]), int(meta["audio_frames"])
res = {"meta": meta}


def stats(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return {
        "rel_max": float((a - b).abs().max() / b.abs().max()),
        "rel_rms": float((a - b).norm() / b.norm()),
        "cos": float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
    }


def read_y4m(p):
    data = p.read_bytes()
    nl = data.index(b"\n")
    tags = data[:nl].split()
    w, h = int(tags[1][1:]), int(tags[2][1:])
    frames = data[nl + 1 :].split(b"FRAME\n")[1:]
    planes = np.stack([np.frombuffer(fr[: 3 * w * h], np.uint8).reshape(3, h, w) for fr in frames]).astype(np.float32)
    y, cb, cr = planes[:, 0], planes[:, 1] - 128, planes[:, 2] - 128  # 4:4:4 BT.601 full range
    rgb = np.stack([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb], -1)
    return np.clip(rgb, 0, 255)


# 1. The VAE on our latents.
from diffusers import AutoencoderKLLTX2Video

vae = AutoencoderKLLTX2Video.from_pretrained(tree / "vae", torch_dtype=dt).to(dev)
n = lf * lh * lw
z = d["final_video"][:n].reshape(lf, lh, lw, -1).permute(3, 0, 1, 2)[None].to(dev, dt)
mean = vae.latents_mean.view(1, -1, 1, 1, 1).to(dev, dt)
std = vae.latents_std.view(1, -1, 1, 1, 1).to(dev, dt)
z = z * std / vae.config.scaling_factor + mean
with torch.no_grad():
    video = vae.decode(z, return_dict=False)[0]  # [1, 3, F, H, W] in [-1, 1]
ref = ((video[0].float().clamp(-1, 1) * 0.5 + 0.5) * 255).permute(1, 2, 3, 0).cpu().numpy()
ours = read_y4m(ours_y4m)
mse = float(((ref - ours[: len(ref)]) ** 2).mean())
res["vae_decode_psnr_db"] = 10 * np.log10(255**2 / max(mse, 1e-9))
try:
    from PIL import Image

    idx = list(range(0, len(ref), 15))[:9]
    tiles = [Image.fromarray(ref[i].astype(np.uint8)).resize((416, 240)) for i in idx]
    sheet = Image.new("RGB", (416 * 3, 240 * 3))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % 3) * 416, (k // 3) * 240))
    sheet.save(out_dir / "ref_decode_sheet.png")
except Exception as e:  # noqa: BLE001
    res["sheet_error"] = repr(e)
del vae, video
torch.cuda.empty_cache()
print(json.dumps(res, indent=1), flush=True)

# 2. The DiT on our step-0 inputs.
from diffusers import LTX2VideoTransformer3DModel

dit = LTX2VideoTransformer3DModel.from_pretrained(tree / "transformer", torch_dtype=dt).to(dev)
t = float(d["t0_video"].max())
tv = d["t0_video"][None].to(dev, torch.float32)
lt = d["ctx_video"].shape[0]
with torch.no_grad():
    v, a = dit(
        hidden_states=d["x0_video"][None].to(dev, dt),
        audio_hidden_states=d["x0_audio"][None].to(dev, dt),
        encoder_hidden_states=d["ctx_video"][None].to(dev, dt),
        audio_encoder_hidden_states=d["ctx_audio"][None].to(dev, dt),
        timestep=tv,
        audio_timestep=torch.tensor([t], device=dev),
        sigma=torch.tensor([t], device=dev),
        audio_sigma=torch.tensor([t], device=dev),
        encoder_attention_mask=torch.ones(1, lt, device=dev),
        audio_encoder_attention_mask=torch.ones(1, lt, device=dev),
        num_frames=lf,
        height=lh,
        width=lw,
        fps=fps,
        audio_num_frames=na,
        use_cross_timestep=True,
        return_dict=False,
    )
res["dit_video"] = stats(d["v0_video"][: v.shape[1]].to(dev), v[0])
res["dit_audio"] = stats(d["v0_audio"].to(dev), a[0])
print(json.dumps(res, indent=1), flush=True)
(out_dir / "real_check.json").write_text(json.dumps(res, indent=1))
