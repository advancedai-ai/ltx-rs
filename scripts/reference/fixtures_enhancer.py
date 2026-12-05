"""Parity fixtures for LTX-2.5's prompt enhancer: transformers'
`Gemma4ForConditionalGeneration` (the `prompt_enhancer/` component,
`google/gemma-4-E2B-it`'s architecture) generating as diffusers 0.43.0's
`LTX2Pipeline.enhance_prompt` drives it, and the string side of
`enhance_prompt` (chat template, tokenization, decoding, `clean_response`).

Writes

  crates/ltx-text/tests/fixtures/enhancer_tiny.safetensors
      The text path of a tiny random Gemma4ForConditionalGeneration with every
      E2B feature: per-layer embeddings (PLE, 16 wide), KV sharing (the last
      3 of 7 layers reuse layers 2 / 3's K/V), the double-wide MLP on the
      shared layers, sliding (head 16, window 8) and full (head 32,
      proportional partial RoPE) layers, 2 KV heads, final logit softcap 5.
      Vocab 300. Prompts are random ids, left-padded with `<pad>` (0) to a
      multiple of 8 as `_pad_inputs_for_attention_alignment` does, longer
      than the window. Greedy `generate` (`do_sample=False`) with
      `no_repeat_ngram_size` 5 / 2 / off, no EOS: `case{i}.input_ids`,
      `case{i}.attention_mask`, `case{i}.generated` [16] and
      `case{i}.logits` [16, 300] (the raw logits of every step,
      `output_logits=True`). Also `sampler.*`: transformers'
      Temperature / TopK / TopP logits warpers on random scores (the
      sampler is checked on its filtering, not on torch's RNG).
  crates/ltx-text/tests/fixtures/enhancer_strings.json
      With the real `processor/` (chat template + the 32 MB tokenizer.json of
      Lightricks/LTX-2.5-Diffusers @ 426936f, the same file as
      `tokenizer/`): the rendered T2V / I2V templates for the LTX-2.5 system
      prompts, the template's token ids, decodes of given ids with
      `skip_special_tokens=True`, and `clean_response` cases.

Zero/one-initialised parameters (norm weights, layer_scalar) are perturbed so
they matter. Versions behind the committed files (2026-12-04): torch
2.15.0+cpu, transformers 5.25.0, diffusers 0.43.0.

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_enhancer.py [processor dir]
"""
import json
import pathlib
import sys

import torch
from safetensors.torch import save_file

import diffusers
import transformers
from transformers.models.gemma4 import configuration_gemma4 as C
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration
from transformers.generation.logits_process import (
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)
from diffusers.pipelines.ltx2.prompt_enhancement import clean_response, _pad_inputs_for_attention_alignment
from diffusers.pipelines.ltx2 import utils as U

root = pathlib.Path(__file__).resolve().parents[2]
fx = root / "crates/ltx-text/tests/fixtures"

TEXT = dict(
    vocab_size=300,
    vocab_size_per_layer_input=300,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=7,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    global_head_dim=32,
    layer_types=[
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
        "full_attention",
    ],
    sliding_window=8,
    final_logit_softcapping=5.0,
    hidden_size_per_layer_input=16,
    num_kv_shared_layers=3,
    use_double_wide_mlp=True,
    attention_k_eq_v=False,
    pad_token_id=0,
    bos_token_id=2,
    eos_token_id=1,
)


def build(seed=0):
    torch.manual_seed(seed)
    cfg = C.Gemma4Config(text_config=C.Gemma4TextConfig(**TEXT), vision_config=None, audio_config=None)
    cfg.text_config._attn_implementation = "eager"
    m = Gemma4ForConditionalGeneration(cfg).float().eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.copy_(1.0 + 0.3 * torch.randn_like(p))
            if name.startswith("model.language_model.embed_tokens"):
                p.copy_(torch.randn_like(p))
        for name, b in m.named_buffers():
            if name.endswith("layer_scalar"):
                b.copy_(0.7 + 0.6 * torch.rand_like(b))
    m.generation_config.eos_token_id = None
    m.generation_config.pad_token_id = 0
    return m


def tiny():
    m = build()
    g = torch.Generator().manual_seed(3)
    prompts = [torch.randint(3, 300, (13,), generator=g), torch.randint(3, 300, (21,), generator=g)]
    cases = [(0, 5), (1, 2), (1, 0)]
    out = {}
    for i, (pi, ngram) in enumerate(cases):
        ids = prompts[pi][None]

        class Inputs(dict):
            __getattr__ = dict.__getitem__

        inp = Inputs(input_ids=ids, attention_mask=torch.ones_like(ids))
        inp = _pad_inputs_for_attention_alignment(inp, pad_token_id=0)
        kw = dict(max_new_tokens=16, do_sample=False, output_logits=True, return_dict_in_generate=True)
        if ngram:
            kw["no_repeat_ngram_size"] = ngram
        with torch.no_grad():
            r = m.generate(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"], **kw)
        gen = r.sequences[0, inp["input_ids"].shape[1] :]
        print(f"case {i}: prompt {inp['input_ids'][0].tolist()} -> {gen.tolist()}")
        out[f"case{i}.input_ids"] = inp["input_ids"][0].to(torch.int64)
        out[f"case{i}.attention_mask"] = inp["attention_mask"][0].to(torch.int64)
        out[f"case{i}.ngram"] = torch.tensor([ngram], dtype=torch.int64)
        out[f"case{i}.generated"] = gen.to(torch.int64).contiguous()
        out[f"case{i}.logits"] = torch.cat(r.logits, 0).float().contiguous()

    # The sampler's filters on random scores.
    gs = torch.Generator().manual_seed(5)
    scores = torch.randn(4, 300, generator=gs) * 3
    scores[0, 10:20] = scores[0, 9]  # ties at the top-k boundary
    out["sampler.scores"] = scores
    out["sampler.temperature"] = TemperatureLogitsWarper(0.7)(None, scores.clone())
    out["sampler.top_k"] = TopKLogitsWarper(64)(None, scores.clone())
    out["sampler.top_k_ties"] = TopKLogitsWarper(5)(None, scores[:1].clone().repeat(4, 1))
    out["sampler.top_p"] = TopPLogitsWarper(0.95)(None, scores.clone())
    out["sampler.top_p_small"] = TopPLogitsWarper(0.1)(None, scores.clone())
    # generate's order: temperature, top-k, top-p.
    s = TemperatureLogitsWarper(1.3)(None, scores.clone())
    s = TopKLogitsWarper(64)(None, s)
    out["sampler.chain"] = TopPLogitsWarper(0.9)(None, s)

    sd = {k: v.detach().contiguous() for k, v in m.state_dict().items() if k != "lm_head.weight"}
    tensors = {**sd, **out}
    p = fx / "enhancer_tiny.safetensors"
    save_file(
        tensors,
        str(p),
        metadata={
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "diffusers": diffusers.__version__,
        },
    )
    print("wrote", p)


def strings(proc_dir):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(proc_dir)
    prompts = [
        "A red fox runs through fresh snow at dawn",
        "  Zwei Katzen spielen im Garten — «très» naïve!  ",
    ]
    t2v = []
    for p in prompts:
        msgs = [
            {"role": "system", "content": U.LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": f"user prompt: {p}"},
        ]
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(s, return_tensors="pt")
        ids = _pad_inputs_for_attention_alignment(ids, pad_token_id=tok.pad_token_id)
        t2v.append({"prompt": p, "template": s, "input_ids": ids["input_ids"][0].tolist()})
    i2v = []
    for p in prompts[:1]:
        msgs = [
            {"role": "system", "content": U.LTX2_5_I2V_DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"User Raw Input Prompt: {p}."}]},
        ]
        i2v.append({"prompt": p, "template": tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)})
    texts = [
        "“Style: cinematic” — a fox’s tail moves′ − 1 – 2",
        "**  1. A woman walks.<turn|>",
        "Café au lait, été.\n\nSecond paragraph.",
    ]
    decodes = []
    for t in texts:
        ids = tok(t, add_special_tokens=False).input_ids + [106, 1]
        d = tok.decode(ids, skip_special_tokens=True)
        decodes.append({"ids": ids, "decoded": d, "cleaned": clean_response(d)})
    cleans = [
        {"text": t, "cleaned": clean_response(t)}
        for t in ["", "123 !?", "“Hello” world", "  - * The fox", "élève", "—— 1 a"]
    ]
    out = {
        "versions": {"transformers": transformers.__version__, "diffusers": diffusers.__version__},
        "t2v_system_prompt": U.LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT,
        "i2v_system_prompt": U.LTX2_5_I2V_DEFAULT_SYSTEM_PROMPT,
        "t2v": t2v,
        "i2v": i2v,
        "decodes": decodes,
        "cleans": cleans,
        "special": {
            "pad": tok.pad_token_id,
            "image": tok.convert_tokens_to_ids("<|image|>"),
            "boi": tok.convert_tokens_to_ids("<|image>"),
            "eoi": tok.convert_tokens_to_ids("<image|>"),
        },
    }
    p = fx / "enhancer_strings.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print("wrote", p)


if __name__ == "__main__":
    tiny()
    strings(sys.argv[1] if len(sys.argv) > 1 else "/tmp/claude-0/text2/hf/processor")
