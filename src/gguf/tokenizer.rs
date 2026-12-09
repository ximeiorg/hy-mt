//! Rebuilds a HuggingFace `tokenizers::Tokenizer` from the vocabulary stored in
//! a GGUF file.
//!
//! The GGUF releases ship no `tokenizer.json`; they embed the BPE vocabulary
//! (`tokenizer.ggml.tokens` / `.merges`) plus the name of the pre-tokenisation
//! scheme (`tokenizer.ggml.pre`). Rebuilding the tokenizer means the same
//! directory is self contained.
//!
//! The 1.8B vocabulary is a byte-level BPE with the "hunyuan-dense" split
//! pattern (the one llama.cpp uses for `LLAMA_VOCAB_PRE_TYPE_HUNYUAN_DENSE`,
//! itself taken from the HF tokenizer): runs of at most three digits, CJK runs
//! and the usual GPT-2 style word/punctuation chunks.

use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::Split;
use tokenizers::tokenizer::SplitDelimiterBehavior;
use tokenizers::Tokenizer as HfTokenizer;

use super::GgufFile;
use crate::error::{Error, Result};
use crate::tokenizer::Tokenizer;

/// `LLAMA_VOCAB_PRE_TYPE_HUNYUAN_DENSE` / `LLAMA_VOCAB_PRE_TYPE_HY_V4`.
const HY_DENSE_PRE: &str = r##"(?:\p{N}{1,3})|(?:[一-龥぀-ゟ゠-ヿ]+)|(?:[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)"##;

/// `LLAMA_VOCAB_PRE_TYPE_HUNYUAN` (the older 7B vocabulary).
const HY_PRE: &str = r##"(?:(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|(?:[^\r\n\p{L}\p{N}]?\p{L}+)|(?:\p{N})|(?: ?[^\s\p{L}\p{N}]+[\r\n]*)|(?:\s*[\r\n]+)|(?:\s+(?!\S))|(?:\s+))"##;

/// GGUF token type ids (`llama_token_type`).
const TOKEN_TYPE_CONTROL: u64 = 3;
const TOKEN_TYPE_USER_DEFINED: u64 = 4;

/// Builds the tokenizer described by `file`.
pub fn load(file: &GgufFile) -> Result<Tokenizer> {
    let inner = build_hf(file)?;
    Tokenizer::from_hf(inner)
}

/// Builds the raw HuggingFace tokenizer (without the crate's chat metadata).
pub fn build_hf(file: &GgufFile) -> Result<HfTokenizer> {
    let model = file.meta_str("tokenizer.ggml.model").unwrap_or("gpt2");
    if model != "gpt2" && model != "bpe" {
        return Err(Error::unsupported(format!(
            "GGUF tokenizer model '{model}' is not supported (expected a byte-level BPE, 'gpt2')"
        )));
    }
    let tokens = file
        .meta("tokenizer.ggml.tokens")
        .and_then(|v| v.as_str_array())
        .ok_or_else(|| Error::invalid_gguf(file.path(), "tokenizer.ggml.tokens is missing"))?;
    let merges = file
        .meta("tokenizer.ggml.merges")
        .and_then(|v| v.as_str_array())
        .ok_or_else(|| Error::invalid_gguf(file.path(), "tokenizer.ggml.merges is missing"))?;

    let pre = file.meta_str("tokenizer.ggml.pre").unwrap_or("");
    let pattern = match pre {
        "hunyuan-dense" | "hy_v4" => HY_DENSE_PRE,
        "hunyuan" => HY_PRE,
        "" => {
            if tokens.contains(&"<｜hy_User｜>") {
                HY_DENSE_PRE
            } else {
                return Err(Error::invalid_gguf(
                    file.path(),
                    "tokenizer.ggml.pre is missing and the vocabulary is not recognised",
                ));
            }
        }
        other => {
            return Err(Error::unsupported(format!(
                "GGUF tokenizer pre-tokenisation '{other}' is not supported; \
                 supported values are 'hunyuan-dense' (Hy-MT 1.8B) and 'hunyuan' (Hy-MT 7B)"
            )))
        }
    };

    let vocab: Vocab = tokens
        .iter()
        .enumerate()
        .map(|(id, token)| (token.to_string(), id as u32))
        .collect();
    let merges: Vec<(String, String)> = merges
        .iter()
        .map(|merge| {
            merge
                .split_once(' ')
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .ok_or_else(|| {
                    Error::invalid_gguf(
                        file.path(),
                        format!("malformed merge rule '{merge}'"),
                    )
                })
        })
        .collect::<Result<_>>()?;

    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .byte_fallback(false)
        .build()?;

    let mut tokenizer = HfTokenizer::new(bpe);
    // Split first, then map bytes to the GPT-2 unicode alphabet
    // (`use_regex = false`: the split pattern above already does the work).
    let split = Split::new(
        tokenizers::pre_tokenizers::split::SplitPattern::Regex(pattern.to_string()),
        SplitDelimiterBehavior::Isolated,
        false,
    )?;
    let sequence = Sequence::new(vec![
        tokenizers::pre_tokenizers::PreTokenizerWrapper::from(split),
        tokenizers::pre_tokenizers::PreTokenizerWrapper::from(ByteLevel::new(false, true, false)),
    ]);
    tokenizer.with_pre_tokenizer(Some(
        tokenizers::pre_tokenizers::PreTokenizerWrapper::from(sequence),
    ));
    tokenizer.with_decoder(Some(tokenizers::decoders::DecoderWrapper::from(
        tokenizers::decoders::byte_level::ByteLevel::default(),
    )));
    let _ = tokenizer.with_normalizer(None::<tokenizers::normalizers::NormalizerWrapper>);

    // Control / user-defined tokens (`<｜hy_User｜>`, `<think>`, ...) must stay
    // atomic and must be dropped when decoding with `skip_special_tokens`.
    let types = file
        .meta("tokenizer.ggml.token_type")
        .and_then(|v| v.as_u64_array());
    let mut specials = Vec::new();
    for (id, token) in tokens.iter().enumerate() {
        let kind = types.as_ref().and_then(|t| t.get(id).copied());
        let is_special = match kind {
            Some(TOKEN_TYPE_CONTROL) | Some(TOKEN_TYPE_USER_DEFINED) => true,
            Some(_) => false,
            // No type table: fall back to the `<｜...｜>` shape.
            None => token.starts_with("<｜") && token.ends_with("｜>"),
        };
        if is_special {
            specials.push(tokenizers::AddedToken::from(*token, true));
        }
    }
    if !specials.is_empty() {
        tokenizer.add_special_tokens(specials)?;
    }
    Ok(tokenizer)
}
