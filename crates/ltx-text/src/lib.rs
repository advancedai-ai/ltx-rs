//! LTX-2.5's prompt path: prompt → Gemma 4 token ids ([`tokenizer`]) →
//! the 49 hidden states of the real tokens ([`gemma`]) → the text connectors
//! (`ltx_model::connectors`) → the DiT's video / audio context.

pub mod decoder;
pub mod enhance;
pub mod image;
pub mod vision;
pub mod gemma;
pub mod tokenizer;

use ltx_core::{Result, backend::Backend};
use ltx_model::connectors::{Connectors, TextContext};

pub use gemma::{Gemma, GemmaConfig};
pub use tokenizer::Tokenizer;

/// The pipeline's `max_sequence_length` (diffusers `LTX2Pipeline` default):
/// the context length the DiT sees, whatever the prompt length.
pub const MAX_SEQUENCE_LENGTH: usize = 1024;

/// One prompt to the DiT's context, as `LTX2Pipeline.encode_prompt` +
/// `connectors(...)` do: strip, tokenize without special tokens (the
/// tokenizer adds no BOS), truncate to `max_len`, left-pad to `max_len`
/// (only implicitly: the pad rows are never computed), run Gemma on the real
/// tokens at positions `max_len − n..`, stack, and run the connectors.
pub fn encode_prompt<B: Backend>(
    be: &B,
    tok: &Tokenizer,
    gemma: &Gemma<B>,
    conn: &Connectors<B>,
    prompt: &str,
    max_len: usize,
) -> Result<TextContext<B>> {
    let ids = tok.encode(prompt, max_len)?;
    encode_ids(be, gemma, conn, &ids, max_len)
}

/// [`encode_prompt`] from token ids (at most `max_len`).
pub fn encode_ids<B: Backend>(
    be: &B,
    gemma: &Gemma<B>,
    conn: &Connectors<B>,
    ids: &[u32],
    max_len: usize,
) -> Result<TextContext<B>> {
    encode_ids_from(be, gemma, None, conn, ids, max_len)
}

/// [`encode_ids`] with Gemma's layers read from `layers` as they are needed
/// (a model loaded with `resident: false`), or resident when `None`.
pub fn encode_ids_from<B: Backend>(
    be: &B,
    gemma: &Gemma<B>,
    layers: Option<&dyn ltx_core::weights::WeightSource>,
    conn: &Connectors<B>,
    ids: &[u32],
    max_len: usize,
) -> Result<TextContext<B>> {
    let n = ids.len();
    let mut inp = conn.begin(be, n);
    if n > 0 {
        let mut sink = |l: usize, buf: &B::Buf| conn.add_layer(be, &mut inp, l, buf, 0);
        match layers {
            Some(src) => gemma.encode_streamed(be, src, ids, max_len - n, &mut sink)?,
            None => gemma.encode(be, ids, max_len - n, &mut sink)?,
        }
    } else {
        for l in 0..gemma.cfg.states() {
            conn.add_layer(be, &mut inp, l, &be.alloc(1), 0)?;
        }
    }
    conn.finish(be, inp, max_len)
}
