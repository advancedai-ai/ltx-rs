import sys, torch
from safetensors import safe_open
from safetensors.torch import save_file
from diffusers import AutoencoderKLLTX2Video
vae = AutoencoderKLLTX2Video.from_pretrained(sys.argv[1], torch_dtype=torch.float32).eval()
f = safe_open(sys.argv[2], "pt"); lf, lh, lw = map(int, f.metadata()["latent"].split(","))
z = f.get_tensor("final_video")[: lf * lh * lw].reshape(lf, lh, lw, -1).permute(3, 0, 1, 2)[None]
z = z[:, :, :3, 4:8, 8:12].contiguous()           # a crop: 3 latent frames, 4x4
zn = z.clone()
z = z * vae.latents_std.view(1, -1, 1, 1, 1) / vae.config.scaling_factor + vae.latents_mean.view(1, -1, 1, 1, 1)
taps = {}
dec = vae.decoder
def hook(name):
    def h(m, i, o): taps[name] = (o[0] if isinstance(o, tuple) else o).detach().clone()
    return h
dec.conv_in.register_forward_hook(hook("conv_in")); dec.mid_block.register_forward_hook(hook("mid"))
for k, b in enumerate(dec.up_blocks): b.register_forward_hook(hook(f"up{k}"))
with torch.no_grad(): out = vae.decode(z, return_dict=False)[0]
print({k: tuple(v.shape) for k, v in taps.items()}, out.shape)
save_file({"latents_norm": zn[0].contiguous(), "latents": z[0].contiguous(), "out": out[0].contiguous(), **{k: v[0].contiguous() for k, v in taps.items()}}, sys.argv[3])
