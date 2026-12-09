//! GGUF integration tests.
//!
//! They run against the reference checkpoints when they are available (either in
//! `HYMT_GGUF_DIR`, a `:`-separated list, or at their default download
//! locations) and are skipped otherwise, so `cargo test` stays green on
//! machines without the weights.

use std::path::PathBuf;

use hy_mt::chat::Message;
use hy_mt::gguf::{self, GgufFile, GgmlType};
use hy_mt::{Config, Tokenizer, Translator};

fn model_dirs() -> Vec<PathBuf> {
    if let Ok(list) = std::env::var("HYMT_GGUF_DIR") {
        return list
            .split(':')
            .map(PathBuf::from)
            .filter(|dir| dir.is_dir())
            .collect();
    }
    // Convenience defaults for this checkout; `HYMT_GGUF_DIR` overrides them.
    [
        "/home/kkch/下载/Tencent-Hunyuan/Hy-MT2-1.8B-2Bit-GGUF",
        "/home/kkch/下载/Tencent-Hunyuan/Hy-MT2-1.8B-1.25Bit-GGUF",
        "/home/kkch/下载/tencent-community/Hy-MT1.5-1.8B-1.25bit-GGUF",
    ]
    .into_iter()
    .map(PathBuf::from)
    .filter(|dir| dir.is_dir())
    .collect()
}

#[test]
fn reads_metadata_and_config() {
    let dirs = model_dirs();
    if dirs.is_empty() {
        eprintln!("skipping: no GGUF checkpoint found");
        return;
    }
    for dir in dirs {
        eprintln!("checking {}", dir.display());
        let path = gguf::find_gguf(&dir).unwrap().expect("one .gguf file");
        let file = GgufFile::open(&path).unwrap();

        assert_eq!(file.version(), 3);
        assert_eq!(file.architecture(), Some("hunyuan-dense"));
        assert_eq!(file.tensors().len(), 354);

        let embed = file.tensor_info("token_embd.weight").unwrap();
        assert_eq!(embed.torch_shape(), vec![120_818, 2048]);
        assert_eq!(embed.dtype.name(), "Q6_K");

        let q = file.tensor_info("blk.0.attn_q.weight").unwrap();
        assert_eq!(q.torch_shape(), vec![2048, 2048]);
        // The 2-bit release stores `Q2_0C` (512 weights / 130 bytes), the
        // 1.25-bit release `STQ1_0` (256 weights / 42 bytes).
        match q.dtype {
            GgmlType::Q2_0C => assert_eq!(q.nbytes().unwrap(), 2048 * 2048 / 512 * 130),
            GgmlType::Stq1_0 | GgmlType::Stq1_0Upstream => {
                assert_eq!(q.nbytes().unwrap(), 2048 * 2048 / 256 * 42)
            }
            other => panic!("unexpected weight type {}", other.name()),
        }

        let cfg = Config::from_gguf(&file).unwrap();
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.num_hidden_layers, 32);
        assert_eq!(cfg.num_attention_heads, 16);
        assert_eq!(cfg.num_key_value_heads(), 4);
        assert_eq!(cfg.head_dim(), 128);
        assert_eq!(cfg.vocab_size, 120_818);
        assert_eq!(cfg.intermediate_size, 6144);
        assert!(cfg.tied_embeddings());
        assert!(cfg.use_qk_norm);
        assert_eq!(cfg.eos_ids(), vec![120_020]);
        assert_eq!(cfg.bos_token_id, Some(120_000));
        // GGUF stores the effective RoPE base: no extra NTK stretch here.
        assert!((cfg.rope_base() - 11_158_840.0).abs() < 1.0);
        cfg.validate().unwrap();
    }
}

#[test]
fn rebuilds_the_tokenizer() {
    let dirs = model_dirs();
    if dirs.is_empty() {
        eprintln!("skipping: no GGUF checkpoint found");
        return;
    }
    for dir in dirs {
        eprintln!("checking {}", dir.display());
        let tokenizer = Tokenizer::from_dir(&dir).unwrap();

        assert_eq!(tokenizer.chat_format(), Some(hy_mt::ChatFormat::Hy18B));
        assert_eq!(tokenizer.vocab_size(), 120_818);
        assert_eq!(tokenizer.token_to_id("<｜hy_User｜>"), Some(120_006));
        assert_eq!(tokenizer.token_to_id("<｜hy_Assistant｜>"), Some(120_007));
        assert_eq!(tokenizer.special().eos, Some(120_020));
        assert_eq!(tokenizer.special().bos, Some(120_000));

        for text in [
            "今天天气真好。",
            "Hello, world!",
            "3.14159 and 12345 digits",
            "emoji 🙂 and 中文 mixed with English",
            "line one\nline two",
        ] {
            let ids = tokenizer.encode(text, false).unwrap();
            assert!(!ids.is_empty(), "no tokens for {text:?}");
            let back = tokenizer.decode(&ids, true).unwrap();
            assert_eq!(back, text, "round trip failed for {text:?}");
            assert!(
                ids.iter().all(|id| (*id as usize) < tokenizer.vocab_size()),
                "token id out of range for {text:?}"
            );
        }

        // The `.gguf` file itself is accepted as well as its directory.
        let gguf_path = gguf::find_gguf(&dir).unwrap().unwrap();
        let from_file = Tokenizer::from_dir(&gguf_path).unwrap();
        assert_eq!(from_file.vocab_size(), tokenizer.vocab_size());
        assert_eq!(
            from_file.encode("今天天气真好。", false).unwrap(),
            tokenizer.encode("今天天气真好。", false).unwrap()
        );

        // Chat prompts keep the control tokens atomic.
        let prompt = hy_mt::ChatFormat::Hy18B
            .render(&[Message::user("你好")], true)
            .unwrap();
        let ids = tokenizer.encode_with_markers(&prompt).unwrap();
        assert_eq!(ids.first(), Some(&120_000));
        assert!(ids.contains(&120_006), "user marker missing");
        assert_eq!(ids.last(), Some(&120_007));
    }
}

#[test]
#[ignore = "loads the full 1.8B checkpoints (several GB of RAM each)"]
fn translates_with_the_reference_checkpoints() {
    let dirs = model_dirs();
    if dirs.is_empty() {
        eprintln!("skipping: no GGUF checkpoint found");
        return;
    }
    for dir in dirs {
        eprintln!("loading {}", dir.display());
        let mut translator = Translator::builder(&dir)
            .verbose(true)
            .warmup(false)
            .load()
            .unwrap();
        let out = translator
            .translate("今天天气真好，我们一起去公园散步吧。", "en")
            .unwrap();
        eprintln!("translation: {}", out.text);
        assert!(!out.text.is_empty());
        // HY-MT2 says "The weather is really nice today…", HY-MT1.5 says
        // "It's a great day today…"; both end with the park.
        let lower = out.text.to_ascii_lowercase();
        assert!(
            lower.contains("walk") || lower.contains("park"),
            "unexpected translation from {}: {}",
            dir.display(),
            out.text
        );
    }
}
