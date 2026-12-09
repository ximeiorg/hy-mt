//! GGUF integration tests.
//!
//! They run against the reference checkpoint when it is available (either in
//! `HYMT_GGUF_DIR` or at its default download location) and are skipped
//! otherwise, so `cargo test` stays green on machines without the weights.

use std::path::PathBuf;

use hy_mt::chat::Message;
use hy_mt::gguf::{self, GgufFile};
use hy_mt::{Config, Tokenizer, Translator};

fn model_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("HYMT_GGUF_DIR") {
        let dir = PathBuf::from(dir);
        return dir.is_dir().then_some(dir);
    }
    let default =
        PathBuf::from("/home/kkch/下载/Tencent-Hunyuan/Hy-MT2-1.8B-2Bit-GGUF");
    default.is_dir().then_some(default)
}

#[test]
fn reads_metadata_and_config() {
    let Some(dir) = model_dir() else {
        eprintln!("skipping: GGUF checkpoint not found");
        return;
    };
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
    assert_eq!(q.dtype.name(), "Q2_0C");
    // A 512-weight block costs 130 bytes (2 + 512/4).
    assert_eq!(q.nbytes().unwrap(), 2048 * 2048 / 512 * 130);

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

#[test]
fn rebuilds_the_tokenizer() {
    let Some(dir) = model_dir() else {
        eprintln!("skipping: GGUF checkpoint not found");
        return;
    };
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

#[test]
#[ignore = "loads the full 1.8B checkpoint (several GB of RAM)"]
fn translates_with_the_2bit_checkpoint() {
    let Some(dir) = model_dir() else {
        eprintln!("skipping: GGUF checkpoint not found");
        return;
    };
    let mut translator = Translator::builder(&dir)
        .verbose(true)
        .warmup(false)
        .load()
        .unwrap();
    let out = translator.translate("今天天气真好。", "en").unwrap();
    eprintln!("translation: {}", out.text);
    assert!(!out.text.is_empty());
    assert!(
        out.text.to_ascii_lowercase().contains("weather")
            || out.text.to_ascii_lowercase().contains("nice"),
        "unexpected translation: {}",
        out.text
    );
}
