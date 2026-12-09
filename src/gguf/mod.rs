//! A GGUF (v1 / v2 / v3) reader for the GGUF releases of the Hy-MT family.
//!
//! candle ships [`candle_core::quantized::gguf_file`], but it only accepts the
//! quantisation types candle itself can execute. The Hy-MT GGUF checkpoints
//! published by Tencent use **`Q2_0C`** (ggml type 40, AngelSlim's "STQ" 2-bit
//! kernel, see [llama.cpp PR #19357]) and **`Q6_K`**, so the container has to be
//! parsed here:
//!
//! ```text
//! magic "GGUF" | version (2 or 3) | n_tensors | n_kv
//!   (string, value_type, value)*            metadata, e.g. hunyuan-dense.block_count
//!   (string, n_dims, dims*, ggml_type, off)* tensor table
//!   <padding to general.alignment>
//!   tensor data, addressed by `offset` from here
//! ```
//!
//! Everything is loaded through `mmap`; only the tensors you ask for are
//! dequantised (see [`dequant`]). Weights are presented with their *torch*
//! shape (GGUF stores `ne0` first, i.e. the reverse of `safetensors`), so the
//! rest of the crate does not need to care about the container.
//!
//! [llama.cpp PR #19357]: https://github.com/ggml-org/llama.cpp/pull/19357

pub mod config;
pub mod dequant;
pub mod tokenizer;
pub mod weights;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::error::{Error, Result};
pub use dequant::GgmlType;

/// A metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// `uint8`
    U8(u8),
    /// `int8`
    I8(i8),
    /// `uint16`
    U16(u16),
    /// `int16`
    I16(i16),
    /// `uint32`
    U32(u32),
    /// `int32`
    I32(i32),
    /// `float32`
    F32(f32),
    /// `bool`
    Bool(bool),
    /// `string`
    Str(String),
    /// `array`
    Array(Vec<Value>),
    /// `uint64`
    U64(u64),
    /// `int64`
    I64(i64),
    /// `float64`
    F64(f64),
}

impl Value {
    /// Human readable type name, used in error messages.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::U8(_) => "uint8",
            Self::I8(_) => "int8",
            Self::U16(_) => "uint16",
            Self::I16(_) => "int16",
            Self::U32(_) => "uint32",
            Self::I32(_) => "int32",
            Self::F32(_) => "float32",
            Self::Bool(_) => "bool",
            Self::Str(_) => "string",
            Self::Array(_) => "array",
            Self::U64(_) => "uint64",
            Self::I64(_) => "int64",
            Self::F64(_) => "float64",
        }
    }

    /// The value as `u64` when it is an integer (non negative).
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// The value as `f64` when it is numeric.
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F32(v) => Some(v as f64),
            Self::F64(v) => Some(v),
            Self::U8(v) => Some(v as f64),
            Self::U16(v) => Some(v as f64),
            Self::U32(v) => Some(v as f64),
            Self::U64(v) => Some(v as f64),
            Self::I8(v) => Some(v as f64),
            Self::I16(v) => Some(v as f64),
            Self::I32(v) => Some(v as f64),
            Self::I64(v) => Some(v as f64),
            _ => None,
        }
    }

    /// The value as a string slice.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// The value as an array.
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Self::Array(values) => Some(values.as_slice()),
            _ => None,
        }
    }

    /// The value as a `Vec<String>` (arrays of strings).
    pub fn as_str_array(&self) -> Option<Vec<&str>> {
        self.as_array()?
            .iter()
            .map(|v| v.as_str())
            .collect::<Option<Vec<_>>>()
    }

    /// The value as a `Vec<u64>` (arrays of integers).
    pub fn as_u64_array(&self) -> Option<Vec<u64>> {
        self.as_array()?.iter().map(|v| v.as_u64()).collect()
    }
}

/// One entry of the tensor table.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Name as stored in the file (llama.cpp naming, e.g. `blk.0.attn_q.weight`).
    pub name: String,
    /// Dimensions exactly as stored (innermost first).
    pub dims: Vec<usize>,
    /// Quantisation type.
    pub dtype: GgmlType,
    /// Offset of the tensor data, relative to the start of the data section.
    pub offset: u64,
}

impl TensorInfo {
    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.dims.iter().product()
    }

    /// Dimensions in torch order (`safetensors` convention): outermost first.
    pub fn torch_shape(&self) -> Vec<usize> {
        let mut dims = self.dims.clone();
        dims.reverse();
        dims
    }

    /// Number of bytes occupied in the file.
    pub fn nbytes(&self) -> Result<usize> {
        dequant::tensor_nbytes(self.dtype, self.numel())
    }
}

/// A memory mapped GGUF file.
#[derive(Debug)]
pub struct GgufFile {
    path: PathBuf,
    mmap: Mmap,
    version: u32,
    metadata: Vec<(String, Value)>,
    tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
    data_offset: usize,
}

impl GgufFile {
    /// Opens and parses a `.gguf` file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = std::fs::File::open(path)?;
        // SAFETY: the file is only read through the mapping; a concurrent
        // modification of the checkpoint would be a user error.
        let mmap = unsafe { Mmap::map(&file)? };
        let mut reader = Reader {
            buf: &mmap,
            pos: 0,
            path,
        };
        let version = reader.magic_and_version()?;
        let n_tensors = reader.u64()? as usize;
        let n_kv = reader.u64()? as usize;
        let mut metadata = Vec::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = reader.string()?;
            let value = reader.value(0)?;
            metadata.push((key, value));
        }
        let mut tensors = Vec::with_capacity(n_tensors);
        let mut index = HashMap::with_capacity(n_tensors);
        for i in 0..n_tensors {
            let name = reader.string()?;
            let n_dims = reader.u32()? as usize;
            if n_dims > 8 {
                return Err(reader.err(format!("tensor '{name}' has {n_dims} dimensions")));
            }
            let dims = (0..n_dims)
                .map(|_| reader.u64().map(|d| d as usize))
                .collect::<Result<Vec<_>>>()?;
            let dtype = reader.u32()?;
            let dtype = GgmlType::from_u32(dtype)
                .ok_or_else(|| reader.err(format!("tensor '{name}' has unknown type {dtype}")))?;
            let offset = reader.u64()?;
            index.insert(name.clone(), i);
            tensors.push(TensorInfo {
                name,
                dims,
                dtype,
                offset,
            });
        }
        let alignment = metadata
            .iter()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| v.as_u64())
            .unwrap_or(32)
            .max(1) as usize;
        let data_offset = reader.pos.div_ceil(alignment) * alignment;
        if data_offset > mmap.len() {
            return Err(reader.err("tensor data offset is past the end of the file"));
        }
        Ok(Self {
            path: path.to_path_buf(),
            mmap,
            version,
            metadata,
            tensors,
            index,
            data_offset,
        })
    }

    /// Path of the file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Format version (1, 2 or 3).
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Every metadata entry, in file order.
    pub fn metadata(&self) -> &[(String, Value)] {
        &self.metadata
    }

    /// Looks up a metadata key.
    pub fn meta(&self, key: &str) -> Option<&Value> {
        self.metadata
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    /// Metadata as `u64`.
    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.meta(key)?.as_u64()
    }

    /// Metadata as `f64`.
    pub fn meta_f64(&self, key: &str) -> Option<f64> {
        self.meta(key)?.as_f64()
    }

    /// Metadata as `&str`.
    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.meta(key)?.as_str()
    }

    /// The `general.architecture` value (`"hunyuan-dense"` for Hy-MT2).
    pub fn architecture(&self) -> Option<&str> {
        self.meta_str("general.architecture")
    }

    /// The tensor table.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Looks up a tensor by its GGUF name.
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|i| &self.tensors[*i])
    }

    /// The dequantisable bytes of a tensor.
    pub fn tensor_bytes(&self, info: &TensorInfo) -> Result<&[u8]> {
        let start = self
            .data_offset
            .checked_add(info.offset as usize)
            .ok_or_else(|| Error::invalid_arg("gguf: tensor offset overflow"))?;
        let len = info.nbytes()?;
        self.mmap.get(start..start + len).ok_or_else(|| {
            Error::InvalidGguf {
                path: self.path.display().to_string(),
                reason: format!(
                    "tensor '{}' needs bytes {start}..{} but the file is {} bytes",
                    info.name,
                    start + len,
                    self.mmap.len()
                ),
            }
        })
    }
}

/// Returns the single `.gguf` file of `dir`, if any.
///
/// Sharded checkpoints (several `*-00001-of-0000N.gguf` files) are rejected for
/// now: every Hy-MT GGUF release is a single file.
pub fn find_gguf(dir: impl AsRef<Path>) -> Result<Option<PathBuf>> {
    let dir = dir.as_ref();
    if dir.is_file() {
        return Ok((dir.extension().and_then(|e| e.to_str()) == Some("gguf")).then(|| dir.to_path_buf()));
    }
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("gguf"))
        .collect();
    paths.sort();
    match paths.len() {
        0 => Ok(None),
        1 => Ok(Some(paths.remove(0))),
        _ => Err(Error::unsupported(format!(
            "{} contains {} .gguf files; sharded GGUF checkpoints are not supported",
            dir.display(),
            paths.len()
        ))),
    }
}

/// Whether `dir` holds a GGUF checkpoint.
pub fn is_gguf_dir(dir: impl AsRef<Path>) -> bool {
    matches!(find_gguf(dir), Ok(Some(_)))
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
    path: &'a Path,
}

impl<'a> Reader<'a> {
    fn err(&self, reason: impl Into<String>) -> Error {
        Error::InvalidGguf {
            path: self.path.display().to_string(),
            reason: reason.into(),
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| self.err("offset overflow"))?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| self.err(format!("unexpected end of file at byte {}", self.pos)))?;
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }

    fn i16(&mut self) -> Result<i16> {
        Ok(self.u16()? as i16)
    }

    fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }

    fn i64(&mut self) -> Result<i64> {
        Ok(self.u64()? as i64)
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|e| self.err(format!("invalid utf-8 string: {e}")))
    }

    fn magic_and_version(&mut self) -> Result<u32> {
        let magic = self.u32()?;
        if magic != 0x4655_4747 && magic != 0x4747_5546 {
            return Err(self.err(format!("bad magic 0x{magic:08x} (not a GGUF file)")));
        }
        let version = self.u32()?;
        match version {
            // v1 uses 32-bit string lengths, which this reader does not handle;
            // every Hy-MT release is v3.
            2 | 3 => Ok(version),
            1 => Err(self.err("GGUF v1 files are not supported (v2/v3 only)")),
            other => Err(self.err(format!("unsupported GGUF version {other}"))),
        }
    }

    fn value(&mut self, depth: usize) -> Result<Value> {
        let tag = self.u32()?;
        self.value_of(tag, depth)
    }

    /// Reads a value whose type was already given (array elements).
    fn value_of(&mut self, tag: u32, depth: usize) -> Result<Value> {
        if depth > 4 {
            return Err(self.err("metadata arrays nested too deeply"));
        }
        let value = match tag {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.i8()?),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.i16()?),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.i32()?),
            6 => Value::F32(self.f32()?),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let element_type = self.u32()?;
                let len = self.u64()? as usize;
                if len > self.buf.len() {
                    return Err(self.err(format!("array of {len} elements is larger than the file")));
                }
                let mut values = Vec::with_capacity(len.min(1024));
                for _ in 0..len {
                    values.push(self.value_of(element_type, depth + 1)?);
                }
                Value::Array(values)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.i64()?),
            12 => Value::F64(self.f64()?),
            other => return Err(self.err(format!("unknown metadata element type {other}"))),
        };
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_accessors() {
        assert_eq!(Value::U32(7).as_u64(), Some(7));
        assert_eq!(Value::I32(-1).as_u64(), None);
        assert_eq!(Value::F64(1.5).as_f64(), Some(1.5));
        assert_eq!(Value::Str("x".into()).as_str(), Some("x"));
        let arr = Value::Array(vec![Value::U8(1), Value::U8(2)]);
        assert_eq!(arr.as_u64_array(), Some(vec![1, 2]));
    }

    #[test]
    fn tensor_shape_and_size() {
        let info = TensorInfo {
            name: "blk.0.attn_q.weight".into(),
            dims: vec![2048, 2048],
            dtype: GgmlType::Q2_0C,
            offset: 0,
        };
        assert_eq!(info.numel(), 4_194_304);
        assert_eq!(info.torch_shape(), vec![2048, 2048]);
        assert_eq!(info.nbytes().unwrap(), 4_194_304 / 512 * 130);

        let info = TensorInfo {
            name: "blk.0.attn_k.weight".into(),
            dims: vec![2048, 512],
            dtype: GgmlType::Q6K,
            offset: 0,
        };
        assert_eq!(info.torch_shape(), vec![512, 2048]);
        assert_eq!(info.nbytes().unwrap(), 1_048_576 / 256 * 210);
    }
}
