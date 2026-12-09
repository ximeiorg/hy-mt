//! A [`Weights`] source backed by a GGUF checkpoint.
//!
//! GGUF stores llama.cpp tensor names (`blk.0.attn_q.weight`) and `ne0`-first
//! dimensions, while the rest of the crate speaks HuggingFace names
//! (`model.layers.0.self_attn.q_proj.weight`) and torch shapes. Both are
//! translated here so that the model code is container agnostic.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};

use super::dequant;
use super::{find_gguf, GgufFile, TensorInfo};
use crate::error::{Error, Result};
use crate::weights::{Cast, Weights};

/// Weights loaded from one `.gguf` file.
#[derive(Debug)]
pub struct GgufSource {
    path: PathBuf,
    file: GgufFile,
    names: HashMap<String, String>,
}

impl GgufSource {
    /// Opens a GGUF file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = GgufFile::open(path)?;
        let mut names = HashMap::new();
        for info in file.tensors() {
            if let Some(hf) = to_hf(&info.name) {
                names.insert(hf, info.name.clone());
            }
        }
        Ok(Self {
            path: path.to_path_buf(),
            file,
            names,
        })
    }

    /// Opens the single `.gguf` file of a model directory.
    pub fn open_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        match find_gguf(dir)? {
            Some(path) => Self::open(path),
            None => Err(Error::InvalidModelDir {
                dir: dir.display().to_string(),
                reason: "no *.gguf file found".into(),
            }),
        }
    }

    /// The underlying parsed file.
    pub fn file(&self) -> &GgufFile {
        &self.file
    }

    /// Path of the checkpoint.
    pub fn path(&self) -> &Path {
        &self.path
    }

    fn info(&self, name: &str) -> Option<&TensorInfo> {
        let gguf = self.names.get(name)?;
        self.file.tensor_info(gguf)
    }

    fn tensor_inner<D: Cast>(&self, info: &TensorInfo, device: &Device) -> Result<Tensor> {
        let bytes = self.file.tensor_bytes(info)?;
        let shape = info.torch_shape();
        let mut data = Vec::with_capacity(info.numel());
        dequant::dequantize(info.dtype, bytes, info.numel(), |v| data.push(D::cast(v)))?;
        let tensor = Tensor::from_vec(data, shape, &Device::Cpu)?;
        Ok(tensor.to_device(device)?)
    }
}

impl Weights for GgufSource {
    fn len(&self) -> usize {
        self.names.len()
    }

    fn contains(&self, name: &str) -> bool {
        self.info(name).is_some()
    }

    fn tensor(&self, name: &str, dst: DType, device: &Device) -> Result<Tensor> {
        let info = self
            .info(name)
            .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
        match dst {
            DType::F32 => self.tensor_inner::<f32>(info, device),
            DType::F16 => self.tensor_inner::<half::f16>(info, device),
            DType::BF16 => self.tensor_inner::<half::bf16>(info, device),
            other => Err(Error::unsupported(format!(
                "cannot load weights as {other:?}; use f32, f16 or bf16"
            ))),
        }
    }

    fn tensor_raw(&self, name: &str, dst: DType, device: &Device) -> Result<Tensor> {
        // GGUF has no `_scale` companion tensors: every tensor carries its own
        // scales inside the quantised blocks.
        self.tensor(name, dst, device)
    }

    fn scalar(&self, name: &str) -> Result<f32> {
        self.vector(name)?
            .first()
            .copied()
            .ok_or_else(|| Error::invalid_arg(format!("tensor '{name}' is empty")))
    }

    fn vector(&self, name: &str) -> Result<Vec<f32>> {
        let info = self
            .info(name)
            .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
        let bytes = self.file.tensor_bytes(info)?;
        let mut data = Vec::with_capacity(info.numel());
        dequant::dequantize(info.dtype, bytes, info.numel(), |v| data.push(v))?;
        Ok(data)
    }

    fn shape(&self, name: &str) -> Result<Vec<usize>> {
        self.info(name)
            .map(|info| info.torch_shape())
            .ok_or_else(|| Error::MissingTensor(name.to_string()))
    }

    fn quantized(&self) -> bool {
        self.file
            .tensors()
            .iter()
            .any(|info| info.dtype.block_size() > 1)
    }

    fn suggested_dtype(&self) -> Option<DType> {
        // A quantised checkpoint expands to roughly 4x its on-disk size: the
        // 2-bit 1.8B release becomes ~3.6 GB in f16 vs ~7.2 GB in f32. candle's
        // CPU backend has a real f16 GEMM (there is no bf16 one, bf16 falls back
        // to a ~7x slower path), so f16 is both the smaller and the faster
        // default on every backend we support.
        self.quantized().then_some(DType::F16)
    }
}

/// Maps a llama.cpp tensor name to the HuggingFace name the model code uses.
fn to_hf(name: &str) -> Option<String> {
    if let Some(rest) = name.strip_prefix("blk.") {
        let (idx, rest) = rest.split_once('.')?;
        let suffix = match rest {
            "attn_norm.weight" => "input_layernorm.weight",
            "ffn_norm.weight" => "post_attention_layernorm.weight",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_output.weight" => "self_attn.o_proj.weight",
            "attn_q_norm.weight" => "self_attn.query_layernorm.weight",
            "attn_k_norm.weight" => "self_attn.key_layernorm.weight",
            "attn_q.bias" => "self_attn.q_proj.bias",
            "attn_k.bias" => "self_attn.k_proj.bias",
            "attn_v.bias" => "self_attn.v_proj.bias",
            "attn_output.bias" => "self_attn.o_proj.bias",
            "ffn_gate.weight" => "mlp.gate_proj.weight",
            "ffn_up.weight" => "mlp.up_proj.weight",
            "ffn_down.weight" => "mlp.down_proj.weight",
            "ffn_gate.bias" => "mlp.gate_proj.bias",
            "ffn_up.bias" => "mlp.up_proj.bias",
            "ffn_down.bias" => "mlp.down_proj.bias",
            _ => return None,
        };
        return Some(format!("model.layers.{idx}.{suffix}"));
    }
    match name {
        "token_embd.weight" => Some("model.embed_tokens.weight".into()),
        "output_norm.weight" => Some("model.norm.weight".into()),
        "output.weight" => Some("lm_head.weight".into()),
        _ => None,
    }
}

/// Reverse mapping (HuggingFace -> GGUF), used by the tests.
#[cfg(test)]
fn to_gguf(name: &str) -> Option<String> {
    if let Some(rest) = name.strip_prefix("model.layers.") {
        let (idx, rest) = rest.split_once('.')?;
        let suffix = match rest {
            "input_layernorm.weight" => "attn_norm.weight",
            "post_attention_layernorm.weight" => "ffn_norm.weight",
            "self_attn.q_proj.weight" => "attn_q.weight",
            "self_attn.k_proj.weight" => "attn_k.weight",
            "self_attn.v_proj.weight" => "attn_v.weight",
            "self_attn.o_proj.weight" => "attn_output.weight",
            "self_attn.query_layernorm.weight" => "attn_q_norm.weight",
            "self_attn.key_layernorm.weight" => "attn_k_norm.weight",
            "mlp.gate_proj.weight" => "ffn_gate.weight",
            "mlp.up_proj.weight" => "ffn_up.weight",
            "mlp.down_proj.weight" => "ffn_down.weight",
            _ => return None,
        };
        return Some(format!("blk.{idx}.{suffix}"));
    }
    match name {
        "model.embed_tokens.weight" => Some("token_embd.weight".into()),
        "model.norm.weight" => Some("output_norm.weight".into()),
        "lm_head.weight" => Some("output.weight".into()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn name_mapping_round_trips() {
        for gguf in [
            "blk.0.attn_q.weight",
            "blk.7.attn_k_norm.weight",
            "blk.31.ffn_up.weight",
            "token_embd.weight",
            "output_norm.weight",
        ] {
            let hf = to_hf(gguf).expect(gguf);
            assert_eq!(to_gguf(&hf).as_deref(), Some(gguf), "hf = {hf}");
        }
        assert_eq!(
            to_hf("blk.3.attn_output.weight").as_deref(),
            Some("model.layers.3.self_attn.o_proj.weight")
        );
        assert!(to_hf("blk.3.weird.weight").is_none());
    }
}
