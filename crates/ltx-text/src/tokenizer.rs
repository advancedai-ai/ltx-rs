//! The checkpoint's `tokenizer/tokenizer.json` (Gemma's BPE) through the
//! `tokenizers` crate, used as `LTX2Pipeline._get_gemma_prompt_embeds` does:
//! `prompt.strip()`, `add_special_tokens=True` (the file's post-processor
//! adds nothing: no BOS, no EOS), right truncation to `max_length`. Padding
//! (left, `<pad>` = 0) is not materialised: the encoder runs the real tokens.

use ltx_core::{Error, Result};
use std::path::Path;

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
}

impl Tokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        Ok(Self {
            inner: tokenizers::Tokenizer::from_file(path)
                .map_err(|e| Error::Msg(format!("tokenizer {}: {e}", path.display())))?,
        })
    }

    /// The real token ids of `prompt`, at most `max_len`.
    pub fn encode(&self, prompt: &str, max_len: usize) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(prompt.trim(), true)
            .map_err(|e| Error::Msg(format!("tokenize: {e}")))?;
        let mut ids = enc.get_ids().to_vec();
        ids.truncate(max_len);
        Ok(ids)
    }
}
