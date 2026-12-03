# RunPod runs (from h3-rs's scripts)

The pod polls R2 (`h3-runs/<LTX_RUN>/cmd/N.sh`) and uploads each command's
output; no SSH. The EU volume `fv-weights-h3-ltx-500` (`bz0ofkfx45`,
EU-RO-1) holds the `ltx25` tree (`Lightricks/LTX-2.5-Diffusers`, add-only).
R2 credentials: `CLOUDFLARE_API_KEY` plus `CLOUDFLARE_ACCOUNT_ID` /
`CLOUDFLARE_TOKEN_ID` (the token's id from `/user/tokens/verify`).

    export LTX_RUN=ltx-runpod-$(date -u +%Y%m%d-%H%M)
    cargo build --release -p ltx-cli --no-default-features --features cuda
    python3 scripts/r2/rr.py upload target/release/ltx ltx-bin
    LTX_STAGE="ltx25:transformer,text_encoder,connectors,vae,audio_vae,vocoder,tokenizer" \
      python3 scripts/runpod/make_boot.py ltx-bin > start.txt
    python3 scripts/runpod/pod.py "NVIDIA RTX PRO 6000 Blackwell Server Edition" EU-RO-1 bz0ofkfx45 ltx-rs start.txt 250
    python3 scripts/r2/rr.py cmd 1 cmd1.sh    # … rr.py out 1, rr.py log

The binary lands at `/w/ltx`, the tree at `/w/ltx25`. A command ends the
pod with `terminate`; `LTX_POD_HOURS` (default 4) is the backstop.
