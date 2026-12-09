//! Prints the metadata, tensor layout and tokenizer of a GGUF checkpoint.
//!
//! ```bash
//! cargo run --release --example gguf_info -- /path/to/Hy-MT2-1.8B-2Bit-GGUF
//! ```

use std::collections::BTreeMap;

use hy_mt::gguf::{self, GgufFile, Value};
use hy_mt::{Config, Error, Result, Tokenizer};

fn main() -> Result<()> {
    let dir = std::env::args().nth(1).ok_or_else(|| {
        Error::InvalidArgument("usage: gguf_info <model-dir-or-file.gguf>".into())
    })?;
    let path = gguf::find_gguf(&dir)?.ok_or_else(|| {
        Error::InvalidModelDir {
            dir: dir.clone(),
            reason: "no *.gguf file found".into(),
        }
    })?;
    let file = GgufFile::open(&path)?;

    println!("file:       {}", path.display());
    println!("version:    {}", file.version());
    println!("tensors:    {}", file.tensors().len());
    println!("metadata:   {} keys", file.metadata().len());

    println!("\narchitecture");
    let arch = file.architecture().unwrap_or("<unknown>");
    for (key, value) in file.metadata() {
        if !key.starts_with("general.") && !key.starts_with(arch) {
            continue;
        }
        let rendered = match value {
            Value::Array(values) => format!("[{} elements]", values.len()),
            Value::Str(s) if s.len() > 80 => format!("{}…", &s[..80]),
            other => format!("{other:?}"),
        };
        println!("  {key:44} {rendered}");
    }

    println!("\ntensor types");
    let mut per_type: BTreeMap<&str, (usize, u64, usize)> = BTreeMap::new();
    for info in file.tensors() {
        let entry = per_type.entry(info.dtype.name()).or_default();
        entry.0 += 1;
        entry.1 += info.numel() as u64;
        entry.2 += info.nbytes()?;
    }
    for (name, (count, numel, bytes)) in per_type {
        println!(
            "  {name:8} {count:4} tensors {:>12} weights {:>10.1} MiB ({:.2} bpw)",
            human(numel),
            bytes as f64 / (1024.0 * 1024.0),
            bytes as f64 * 8.0 / numel as f64,
        );
    }

    let cfg = Config::from_gguf(&file)?;
    println!("\nconfig");
    println!(
        "  hidden {hidden} · layers {layers} · heads {heads}/{kv} · head_dim {hd} · ffn {ffn}",
        hidden = cfg.hidden_size,
        layers = cfg.num_hidden_layers,
        heads = cfg.num_attention_heads,
        kv = cfg.num_key_value_heads(),
        hd = cfg.head_dim(),
        ffn = cfg.intermediate_size,
    );
    println!(
        "  vocab {vocab} · eps {eps} · rope base {base:.6e} · tied embeddings {tied}",
        vocab = cfg.vocab_size,
        eps = cfg.rms_norm_eps,
        base = cfg.rope_base(),
        tied = cfg.tied_embeddings(),
    );

    let tokenizer = Tokenizer::from_dir(&dir)?;
    println!("\ntokenizer");
    println!(
        "  {} tokens · chat format {:?} · bos {:?} · eos {:?}",
        tokenizer.vocab_size(),
        tokenizer.chat_format(),
        tokenizer.special().bos,
        tokenizer.special().eos,
    );
    let sample = "将以下文本翻译为英语：今天天气真好。";
    let ids = tokenizer.encode(sample, false)?;
    println!("  {sample}");
    println!("    {} tokens: {ids:?}", ids.len());
    println!("    decoded: {:?}", tokenizer.decode(&ids, true)?);
    Ok(())
}

fn human(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.2}B", n as f64 / 1e9)
    } else if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1e6)
    } else {
        n.to_string()
    }
}
