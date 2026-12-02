# CLAUDE.md: ltx-rs

State and invariants only; the reasoning is in `docs/design.md`.

- What this is: LTX-2.5 (`Lightricks/LTX-2.5-Diffusers`, the 22B distilled
  audio-video DiT that strobe's `ltx25` lane runs through diffusers) in Rust,
  in the layout of h3-rs and fastwan-rs. The backend crates (`ltx-core`
  backend / quant / rng / vsa / export / lora / weights loader, `ltx-cpu`,
  `ltx-wgpu`, `ltx-cuda`) are a fork of h3-rs's at dbf374b with `h3` → `ltx`
  and `H3_*` → `LTX_*`; an op fix found here belongs upstream too.
- One op vocabulary (`ltx_core::Backend`), three implementations. A new op
  means: CPU reference, WGSL kernel, CUDA kernel, and a case in
  `ltx-model/src/check.rs`, all in the same change.
- The CPU backend is ground truth. GPU code is trusted only after
  `ltx check --backend <b>` passes on that hardware. The forked op suite
  passes on lavapipe (WebGPU) and NVRTC-compiles for sm_80 / 89 / 100 / 120;
  nothing has run on a real GPU here yet.
- The reference is diffusers 0.43.0's `pipelines/ltx2` +
  `models/transformers/transformer_ltx2.py` + `autoencoder_kl_ltx2*.py`, and
  transformers' Gemma 4 for the text encoder. Every model module is held to
  a PyTorch fixture: `scripts/reference/fixtures_<component>.py` writes tiny
  random-weight models and their outputs to
  `crates/ltx-model/tests/fixtures/`, and `cargo test -p ltx-model --test
  parity_<component>` matches them on the CPU backend. Regenerate only when
  a reference library changes, and record the versions.
- The released recipe (strobe `scripts/batch/ltx25_eval.py`, the model
  card): distilled single stage, `DISTILLED_SIGMA_VALUES` (8 sigmas, no
  shift), guidance off (CFG / STG / modality scales 1 / 0 / 1), 121 frames
  (8k + 1) at 24 fps, 832×480. Velocity convention: `x0 = x − σ·v`, Euler
  `x ← x + (σ' − σ)·v` (the opposite sign of h3-rs's `FlowStep`).
- The DiT's timestep is per token: conditioning tokens (strobe's chained
  clips condition on the previous clip's last 9 frames at latent index 0)
  carry σ = 0. AdaLN modulation therefore goes through `ModTable` with a
  per-row index, never one vector per step.
- Weight keys are the Diffusers names. A missing key is an error, never a
  default. Check linear presence with `has_linear`, never
  `contains("….weight")`.
- No speed claim without a measurement on named hardware (card, driver,
  power limit) recorded under `docs/runs/`.
- Weights live in R2 (`fv-weights`) / the EU volume per fastvideo-rs's
  rules (add-only, sha256-verified); large downloads need the owner's
  approval.
- Tests: `cargo test --workspace` (WebGPU on lavapipe:
  `mesa-vulkan-drivers`, `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`,
  `LTX_ALLOW_SOFTWARE=1`); the CUDA compile test needs libnvrtc on
  `LD_LIBRARY_PATH` (`pip install nvidia-cuda-nvrtc-cu12`). Parity fixtures
  are regenerated with torch (CPU) + diffusers 0.43.0 + transformers.
