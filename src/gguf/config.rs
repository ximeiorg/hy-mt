//! Derives a [`Config`] from the metadata of a GGUF file.
//!
//! A GGUF directory has no `config.json`; llama.cpp stores the architecture
//! hyper-parameters as `hunyuan-dense.*` metadata keys (the prefix is
//! `general.architecture`). RoPE is a special case: GGUF stores the *effective*
//! base frequency (`rope.freq_base`, already stretched by the checkpoint's
//! `ntk_alpha`), so it is used verbatim instead of re-deriving it from a
//! hypothetical `rope_scaling` block.

use crate::config::Config;
use crate::error::{Error, Result};

use super::GgufFile;

impl Config {
    /// Builds a configuration from GGUF metadata.
    pub fn from_gguf(file: &GgufFile) -> Result<Self> {
        let arch = file.architecture().unwrap_or("hunyuan-dense");
        if !arch.starts_with("hunyuan") {
            return Err(Error::unsupported(format!(
                "GGUF architecture '{arch}' is not supported (expected 'hunyuan-dense')"
            )));
        }
        let key = |name: &str| format!("{arch}.{name}");
        let need_u64 = |name: &str| -> Result<usize> {
            file.meta_u64(&key(name))
                .map(|v| v as usize)
                .ok_or_else(|| Error::invalid_gguf(file.path(), format!("{}.{name} is missing", arch)))
        };
        let need_f64 = |name: &str| -> Result<f64> {
            file.meta_f64(&key(name))
                .ok_or_else(|| Error::invalid_gguf(file.path(), format!("{}.{name} is missing", arch)))
        };

        // `rope.scaling.type` other than "none" would need the original
        // `rope_theta` (GGUF only stores the scaled base), which no Hy-MT GGUF
        // release uses.
        match file.meta_str(&key("rope.scaling.type")) {
            None | Some("none") => {}
            Some(other) => {
                return Err(Error::unsupported(format!(
                    "GGUF rope scaling '{other}' is not supported; \
                     only unscaled checkpoints (rope.scaling.type = 'none') are"
                )))
            }
        }

        let hidden_size = need_u64("embedding_length")?;
        let num_attention_heads = need_u64("attention.head_count")?;
        let head_dim = file.meta_u64(&key("attention.key_length")).map(|v| v as usize);
        let value_length = file
            .meta_u64(&key("attention.value_length"))
            .map(|v| v as usize);
        if let (Some(k), Some(v)) = (head_dim, value_length) {
            if k != v {
                return Err(Error::unsupported(format!(
                    "GGUF attention.key_length ({k}) differs from attention.value_length ({v}); \
                     this checkpoint layout is not supported"
                )));
            }
        }

        let vocab_size = file
            .meta("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .map(|values| values.len())
            .ok_or_else(|| Error::invalid_gguf(file.path(), "tokenizer.ggml.tokens is missing"))?;

        let rope_base = need_f64("rope.freq_base")?;

        let tie_word_embeddings = file.tensor_info("output.weight").is_none();
        let use_qk_norm = file.tensor_info("blk.0.attn_q_norm.weight").is_some();
        let attention_bias = file.tensor_info("blk.0.attn_q.bias").is_some();
        let mlp_bias = file.tensor_info("blk.0.ffn_down.bias").is_some();

        let cfg = Config {
            vocab_size,
            hidden_size,
            intermediate_size: need_u64("feed_forward_length")?,
            num_hidden_layers: need_u64("block_count")?,
            num_attention_heads,
            num_key_value_heads: file
                .meta_u64(&key("attention.head_count_kv"))
                .map(|v| v as usize)
                .unwrap_or(num_attention_heads),
            head_dim,
            attention_head_dim: None,
            rms_norm_eps: file
                .meta_f64(&key("attention.layer_norm_rms_epsilon"))
                .unwrap_or(1e-5),
            // The stored base is the effective one: no further stretching.
            rope_theta: rope_base,
            rope_scaling: None,
            max_position_embeddings: need_u64("context_length")?,
            attention_bias,
            mlp_bias,
            use_qk_norm,
            tie_word_embeddings,
            hidden_act: "silu".to_string(),
            model_type: Some("hunyuan_v1_dense".to_string()),
            architectures: vec!["HunYuanDenseV1ForCausalLM".to_string()],
            bos_token_id: file
                .meta_u64("tokenizer.ggml.bos_token_id")
                .map(|v| v as u32),
            eos_token_id: file
                .meta_u64("tokenizer.ggml.eos_token_id")
                .map(|v| crate::config::EosIds::One(v as u32)),
            pad_token_id: file
                .meta_u64("tokenizer.ggml.padding_token_id")
                .map(|v| v as u32),
            dtype: None,
            use_cla: false,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}
