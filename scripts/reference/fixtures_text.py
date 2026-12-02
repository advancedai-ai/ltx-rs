"""Reference fixtures for LTX-2.5's prompt path: the Gemma 4 text encoder and
the text connectors, tiny random weights, f32 on CPU.

Versions behind the committed files (2026-12-02): torch 2.15.0+cpu,
transformers 5.25.0, diffusers 0.43.0. Run with

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_text.py

Writes (each holds the weights under the checkpoint key names plus
`input.*` / `expected.*` tensors):

  crates/ltx-text/tests/fixtures/text_gemma_tiny.safetensors
      transformers Gemma4UnifiedForConditionalGeneration (text path only) at
      hidden 64, 3 layers (sliding, full, full: both attention kinds, k_eq_v,
      proportional partial RoPE), vocab 300, sliding_window 16 (= the padded
      length, so the window is exercised at its boundary). Two prompts left-padded
      to 16 tokens as `diffusers.LTX2Pipeline._get_gemma_prompt_embeds` does,
      `output_hidden_states=True`, stacked on the last axis and flattened:
      `expected.stacked` [2, 16, 64·4] (feature `c·4 + l`).
  crates/ltx-model/tests/fixtures/text_connectors_tiny.safetensors
      diffusers LTX2TextConnectors (per-modality projections, gated attention,
      split RoPE, 8 learnable registers): caption_channels 64,
      text_proj_in_factor 4, video 2×32, audio 2×16, 2 layers each,
      rope base 16 (so the positions matter at 16 rows). Input = the Gemma
      fixture's stacked states + mask; `expected.video` [2,16,64],
      `expected.audio` [2,16,32], `expected.mask` [2,16].

Zero/one-initialised parameters (norm weights, layer_scalar) are perturbed so
they matter. Regenerate only when a reference library changes, and record the
versions here.
"""
import pathlib

import torch
from safetensors.torch import save_file

root = pathlib.Path(__file__).resolve().parents[2]
torch.manual_seed(0)

from transformers.models.gemma4_unified import configuration_gemma4_unified as GC
from transformers.models.gemma4_unified import modeling_gemma4_unified as GM
from diffusers.models.condition_embedders.condition_embedder_ltx2 import LTX2TextConnectors

T = 16
LENS = [11, 5]

tc = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    global_head_dim=32,
    num_global_key_value_heads=1,
    attention_k_eq_v=True,
    vocab_size=300,
    layer_types=["sliding_attention", "full_attention", "full_attention"],
    sliding_window=16,
    hidden_size_per_layer_input=0,
    vocab_size_per_layer_input=300,
    pad_token_id=0,
    bos_token_id=2,
    eos_token_id=1,
    max_position_embeddings=1024,
    hidden_activation="gelu_pytorch_tanh",
    rms_norm_eps=1e-6,
    rope_parameters={
        "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1e6, "rope_type": "proportional"},
        "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"},
    },
)
cfg = GC.Gemma4UnifiedConfig(text_config=tc, vision_config=None, audio_config=None)
cfg._attn_implementation = "eager"
gemma = GM.Gemma4UnifiedForConditionalGeneration(cfg).eval()
with torch.no_grad():
    for name, p in gemma.named_parameters():
        if "norm" in name:
            p.copy_(1.0 + 0.3 * torch.randn_like(p))
    for name, b in gemma.named_buffers():
        if name.endswith("layer_scalar"):
            b.copy_(torch.rand_like(b) + 0.5)

ids = torch.zeros(2, T, dtype=torch.long)
mask = torch.zeros(2, T, dtype=torch.long)
for b, n in enumerate(LENS):
    ids[b, T - n :] = torch.randint(3, 300, (n,))
    mask[b, T - n :] = 1

with torch.no_grad():
    out = gemma(input_ids=ids, attention_mask=mask, output_hidden_states=True)
hs = out.hidden_states
assert len(hs) == 4
stacked = torch.stack(hs, dim=-1).flatten(2, 3).contiguous()

sd = {k: v.contiguous() for k, v in gemma.state_dict().items() if k.startswith("model.language_model.")}
sd["input.ids"] = ids.to(torch.int64)
sd["input.mask"] = mask.to(torch.int64)
sd["expected.stacked"] = stacked
# The per-layer states before stacking, to localise a layer.
for i, h in enumerate(hs):
    sd[f"expected.hidden.{i}"] = h.contiguous()
d = root / "crates/ltx-text/tests/fixtures"
d.mkdir(parents=True, exist_ok=True)
save_file(sd, str(d / "text_gemma_tiny.safetensors"))

conn = LTX2TextConnectors(
    caption_channels=64,
    text_proj_in_factor=4,
    video_connector_num_attention_heads=2,
    video_connector_attention_head_dim=32,
    video_connector_num_layers=2,
    video_connector_num_learnable_registers=8,
    video_gated_attn=True,
    audio_connector_num_attention_heads=2,
    audio_connector_attention_head_dim=16,
    audio_connector_num_layers=2,
    audio_connector_num_learnable_registers=8,
    audio_gated_attn=True,
    connector_rope_base_seq_len=16,
    rope_theta=10000.0,
    rope_double_precision=True,
    causal_temporal_positioning=False,
    rope_type="split",
    per_modality_projections=True,
    video_hidden_dim=64,
    audio_hidden_dim=32,
    proj_bias=True,
).eval()
with torch.no_grad():
    for name, p in conn.named_parameters():
        if "norm" in name:
            p.copy_(1.0 + 0.3 * torch.randn_like(p))
        elif name.endswith("to_gate_logits.bias"):
            p.copy_(0.5 * torch.randn_like(p))
    video, audio, cmask = conn(stacked, mask, padding_side="left")

sd = {k: v.contiguous() for k, v in conn.state_dict().items()}
sd["input.stacked"] = stacked
sd["input.mask"] = mask.to(torch.int64)
sd["expected.video"] = video.contiguous()
sd["expected.audio"] = audio.contiguous()
sd["expected.mask"] = cmask.to(torch.int64).contiguous()
d = root / "crates/ltx-model/tests/fixtures"
d.mkdir(parents=True, exist_ok=True)
save_file(sd, str(d / "text_connectors_tiny.safetensors"))
print("mask", cmask.tolist())
print("video", video.shape, video.abs().max().item(), "audio", audio.shape, audio.abs().max().item())
print("stacked", stacked.shape, stacked.abs().max().item())
