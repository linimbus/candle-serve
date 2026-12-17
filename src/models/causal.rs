use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::{embedding, linear_no_bias, Embedding, Linear, Module};
use rand::{rngs::StdRng, SeedableRng};
use serde::Deserialize;
use serde_json::Value;
use std::path::Path;
use tokenizers::Tokenizer;

use super::sampling::{sample, SamplingParams};
use super::template::ChatTemplate;
use super::weights::{detect_prefix, load_vb};

#[derive(Debug, Deserialize)]
struct HfCausalConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    vocab_size: usize,
    #[serde(default)]
    rms_norm_eps: Option<f64>,
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    max_position_embeddings: Option<usize>,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    #[serde(default)]
    attention_bias: Option<bool>,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    rope_scaling: Option<Value>,
}

#[derive(Debug, Clone)]
struct CausalConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    vocab_size: usize,
    rms_norm_eps: f64,
    attention_bias: bool,
    tie_word_embeddings: bool,
    head_dim: usize,
    max_seq_len: usize,
}

struct Rope {
    cos: Tensor,
    sin: Tensor,
    max_seq: usize,
}

impl Rope {
    fn new(
        head_dim: usize,
        max_seq: usize,
        theta: f64,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let inv_freq: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|i| (1.0 / theta.powf(i as f64 / head_dim as f64)) as f32)
            .collect();
        let half = inv_freq.len();
        let mut cos = Vec::with_capacity(max_seq * head_dim);
        let mut sin = Vec::with_capacity(max_seq * head_dim);
        for pos in 0..max_seq {
            for f in &inv_freq {
                let a = pos as f32 * f;
                cos.push(a.cos());
                sin.push(a.sin());
            }
            // Duplicate to match the rotate_half layout.
            for f in &inv_freq {
                let a = pos as f32 * f;
                cos.push(a.cos());
                sin.push(a.sin());
            }
        }
        debug_assert_eq!(cos.len(), max_seq * half * 2);
        Ok(Self {
            cos: Tensor::from_vec(cos, (max_seq, head_dim), device)?.to_dtype(dtype)?,
            sin: Tensor::from_vec(sin, (max_seq, head_dim), device)?.to_dtype(dtype)?,
            max_seq,
        })
    }

    fn apply(&self, x: &Tensor, offset: usize) -> Result<Tensor> {
        let seq = x.dim(2)?;
        if offset + seq > self.max_seq {
            bail!(
                "position {} exceeds model context length {}",
                offset + seq,
                self.max_seq
            );
        }
        let cos = self
            .cos
            .narrow(0, offset, seq)?
            .unsqueeze(0)?
            .unsqueeze(0)?;
        let sin = self
            .sin
            .narrow(0, offset, seq)?
            .unsqueeze(0)?
            .unsqueeze(0)?;
        let half = x.dim(3)? / 2;
        let x1 = x.narrow(3, 0, half)?;
        let x2 = x.narrow(3, half, half)?;
        let rotated = Tensor::cat(&[&x2.neg()?, &x1], 3)?;
        Ok((x.broadcast_mul(&cos)? + rotated.broadcast_mul(&sin)?)?)
    }
}

struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    n_heads: usize,
    n_kv_heads: usize,
    n_rep: usize,
    head_dim: usize,
    scale: f64,
    cache: Option<(Tensor, Tensor)>,
}

impl Attention {
    fn forward(
        &mut self,
        x: &Tensor,
        rope: &Rope,
        start_pos: usize,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, seq, _) = x.dims3()?;
        let q = self
            .q_proj
            .forward(x)?
            .reshape((b, seq, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape((b, seq, self.n_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, seq, self.n_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = rope.apply(&q, start_pos)?;
        let k = rope.apply(&k, start_pos)?;

        let (k, v) = match self.cache.take() {
            Some((past_k, past_v)) => (
                Tensor::cat(&[&past_k, &k], 2)?,
                Tensor::cat(&[&past_v, &v], 2)?,
            ),
            None => (k, v),
        };
        self.cache = Some((k.clone(), v.clone()));

        let k = repeat_kv(&k, self.n_rep)?;
        let v = repeat_kv(&v, self.n_rep)?;

        let mut scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * self.scale)?;
        if let Some(mask) = mask {
            scores = scores.broadcast_add(mask)?;
        }
        let probs = candle_nn::ops::softmax(&scores, D::Minus1)?;
        let ctx = probs.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((
            b,
            seq,
            self.n_heads * self.head_dim,
        ))?;
        Ok(self.o_proj.forward(&ctx)?)
    }

    fn reset(&mut self) {
        self.cache = None;
    }
}

fn repeat_kv(x: &Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (b, h, s, d) = x.dims4()?;
    let x = x
        .unsqueeze(2)?
        .broadcast_as((b, h, n_rep, s, d))?
        .contiguous()?
        .reshape((b, h * n_rep, s, d))?;
    Ok(x)
}

struct Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl Mlp {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = self.gate_proj.forward(x)?.silu()?;
        let up = self.up_proj.forward(x)?;
        Ok(self.down_proj.forward(&(gate * up)?)?)
    }
}

/// RMSNorm implemented from primitive ops rather than candle_nn::RmsNorm,
/// because the fused kernel is not available on every backend (notably Metal).
struct RmsNormLayer {
    weight: Tensor,
    eps: f64,
}

impl RmsNormLayer {
    fn load(size: usize, eps: f64, vb: candle_nn::VarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get(size, "weight")?,
            eps,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Accumulate in f32: f16 RMSNorm loses too much precision on small models.
        let dtype = x.dtype();
        let x32 = x.to_dtype(DType::F32)?;
        let weight = self.weight.to_dtype(DType::F32)?;
        let mean_sq = x32.sqr()?.mean_keepdim(D::Minus1)?;
        let denom = mean_sq.affine(1.0, self.eps)?.sqrt()?;
        let norm = x32.broadcast_div(&denom)?.broadcast_mul(&weight)?;
        Ok(norm.to_dtype(dtype)?)
    }
}

struct Layer {
    input_layernorm: RmsNormLayer,
    post_attention_layernorm: RmsNormLayer,
    attention: Attention,
    mlp: Mlp,
}

impl Layer {
    fn forward(
        &mut self,
        x: &Tensor,
        rope: &Rope,
        start_pos: usize,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let h = self.input_layernorm.forward(x)?;
        let h = self.attention.forward(&h, rope, start_pos, mask)?;
        let x = (x + h)?;
        let h = self.post_attention_layernorm.forward(&x)?;
        let h = self.mlp.forward(&h)?;
        Ok((x + h)?)
    }

    fn reset(&mut self) {
        self.attention.reset();
    }
}

pub struct GenerateOutput {
    pub text: String,
    pub completion_tokens: usize,
    pub finish_reason: &'static str,
}

pub struct CausalModel {
    embed_tokens: Embedding,
    layers: Vec<Layer>,
    norm: RmsNormLayer,
    lm_head: Option<Linear>,
    config: CausalConfig,
    rope: Rope,
    tokenizer: Tokenizer,
    template: ChatTemplate,
    stop_ids: Vec<u32>,
    family: String,
    device: Device,
    dtype: DType,
}

impl CausalModel {
    pub fn load(
        path: &Path,
        device: &Device,
        dtype: DType,
        family_override: Option<&str>,
        requested_max_seq: Option<usize>,
    ) -> Result<Self> {
        let cfg_text = std::fs::read_to_string(path.join("config.json"))
            .with_context(|| format!("missing {}/config.json", path.display()))?;
        let hf: HfCausalConfig = serde_json::from_str(&cfg_text)
            .with_context(|| format!("invalid {}/config.json", path.display()))?;

        let family = family_override
            .map(str::to_string)
            .or_else(|| hf.model_type.clone())
            .unwrap_or_else(|| "llama".to_string());
        if family != "qwen2" && family != "llama" {
            bail!("unsupported causal model family '{family}' (supported: qwen2, llama)");
        }
        if let Some(act) = &hf.hidden_act {
            if act != "silu" {
                bail!("unsupported hidden_act '{act}' (supported: silu)");
            }
        }
        if let Some(rs) = &hf.rope_scaling {
            if !rs.is_null() {
                tracing::warn!(
                    ?rs,
                    "rope_scaling is configured but not implemented; using base RoPE"
                );
            }
        }

        let head_dim = hf
            .head_dim
            .unwrap_or(hf.hidden_size / hf.num_attention_heads);
        let n_kv_heads = hf.num_key_value_heads.unwrap_or(hf.num_attention_heads);
        if n_kv_heads == 0 || hf.num_attention_heads % n_kv_heads != 0 {
            bail!("invalid num_key_value_heads {n_kv_heads}");
        }
        let max_positions = hf.max_position_embeddings.unwrap_or(4096);
        let max_seq_len = requested_max_seq
            .unwrap_or(max_positions)
            .min(max_positions);

        let rope_theta = hf.rope_theta.unwrap_or(10_000.0);
        let rope = Rope::new(head_dim, max_seq_len, rope_theta, dtype, device)?;

        let vb = load_vb(path, dtype, device)?;
        let prefix = detect_prefix(&vb, &["model.embed_tokens.weight"])?;
        let vb = if prefix.is_empty() {
            vb
        } else {
            vb.pp(prefix.trim_end_matches('.'))
        };
        let vb_model = vb.pp("model");

        let embed_tokens = embedding(hf.vocab_size, hf.hidden_size, vb_model.pp("embed_tokens"))?;
        let norm = RmsNormLayer::load(
            hf.hidden_size,
            hf.rms_norm_eps.unwrap_or(1e-6),
            vb_model.pp("norm"),
        )?;

        let attention_bias = hf.attention_bias.unwrap_or(family == "qwen2");
        let n_rep = hf.num_attention_heads / n_kv_heads;

        let mut layers = Vec::with_capacity(hf.num_hidden_layers);
        for i in 0..hf.num_hidden_layers {
            let lb = vb_model.pp(format!("layers.{i}"));
            let ab = lb.pp("self_attn");
            let attention = Attention {
                q_proj: linear_maybe_bias(
                    hf.hidden_size,
                    hf.hidden_size,
                    attention_bias,
                    ab.pp("q_proj"),
                )?,
                k_proj: linear_maybe_bias(
                    hf.hidden_size,
                    n_kv_heads * head_dim,
                    attention_bias,
                    ab.pp("k_proj"),
                )?,
                v_proj: linear_maybe_bias(
                    hf.hidden_size,
                    n_kv_heads * head_dim,
                    attention_bias,
                    ab.pp("v_proj"),
                )?,
                o_proj: linear_no_bias(
                    hf.num_attention_heads * head_dim,
                    hf.hidden_size,
                    ab.pp("o_proj"),
                )?,
                n_heads: hf.num_attention_heads,
                n_kv_heads,
                n_rep,
                head_dim,
                scale: 1.0 / (head_dim as f64).sqrt(),
                cache: None,
            };
            layers.push(Layer {
                input_layernorm: RmsNormLayer::load(
                    hf.hidden_size,
                    hf.rms_norm_eps.unwrap_or(1e-6),
                    lb.pp("input_layernorm"),
                )?,
                post_attention_layernorm: RmsNormLayer::load(
                    hf.hidden_size,
                    hf.rms_norm_eps.unwrap_or(1e-6),
                    lb.pp("post_attention_layernorm"),
                )?,
                attention,
                mlp: Mlp {
                    gate_proj: linear_no_bias(
                        hf.hidden_size,
                        hf.intermediate_size,
                        lb.pp("mlp.gate_proj"),
                    )?,
                    up_proj: linear_no_bias(
                        hf.hidden_size,
                        hf.intermediate_size,
                        lb.pp("mlp.up_proj"),
                    )?,
                    down_proj: linear_no_bias(
                        hf.intermediate_size,
                        hf.hidden_size,
                        lb.pp("mlp.down_proj"),
                    )?,
                },
            });
        }

        let tie = hf.tie_word_embeddings.unwrap_or(false);
        let lm_head = if tie || !vb.contains_tensor("lm_head.weight") {
            None
        } else {
            Some(linear_no_bias(
                hf.hidden_size,
                hf.vocab_size,
                vb.pp("lm_head"),
            )?)
        };

        let tokenizer = Tokenizer::from_file(path.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer.json: {e}"))?;
        let template = ChatTemplate::load(path, &family)?;

        let mut stop_ids = Vec::new();
        if let Ok(text) = std::fs::read_to_string(path.join("generation_config.json")) {
            if let Ok(v) = serde_json::from_str::<Value>(&text) {
                collect_eos_value(&mut stop_ids, v.get("eos_token_id"));
            }
        }
        if let Ok(text) = std::fs::read_to_string(path.join("config.json")) {
            if let Ok(v) = serde_json::from_str::<Value>(&text) {
                collect_eos_value(&mut stop_ids, v.get("eos_token_id"));
            }
        }
        for token in ["<|im_end|>", "<|endoftext|>", "</s>", "<|eot_id|>"] {
            if let Some(id) = tokenizer.token_to_id(token) {
                stop_ids.push(id);
            }
        }
        stop_ids.sort_unstable();
        stop_ids.dedup();

        let config = CausalConfig {
            hidden_size: hf.hidden_size,
            intermediate_size: hf.intermediate_size,
            num_hidden_layers: hf.num_hidden_layers,
            num_attention_heads: hf.num_attention_heads,
            num_key_value_heads: n_kv_heads,
            vocab_size: hf.vocab_size,
            rms_norm_eps: hf.rms_norm_eps.unwrap_or(1e-6),
            attention_bias,
            tie_word_embeddings: tie,
            head_dim,
            max_seq_len,
        };

        tracing::info!(
            family = %family,
            hidden = config.hidden_size,
            layers = config.num_hidden_layers,
            heads = config.num_attention_heads,
            kv_heads = config.num_key_value_heads,
            max_seq_len,
            tied_embeddings = config.tie_word_embeddings,
            "causal model loaded"
        );

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            config,
            rope,
            tokenizer,
            template,
            stop_ids,
            family,
            device: device.clone(),
            dtype,
        })
    }

    pub fn max_seq_len(&self) -> usize {
        self.config.max_seq_len
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn render_chat(&self, messages: &[(String, String)]) -> Result<String> {
        self.template.render(messages)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenization failed: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn reset_cache(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
    }

    fn forward(&mut self, tokens: &Tensor, start_pos: usize) -> Result<Tensor> {
        let (b, seq) = tokens.dims2()?;
        if b != 1 {
            bail!("only batch size 1 is supported");
        }
        let mask = if seq > 1 {
            // Build on CPU: tril2 is not implemented by every accelerator backend.
            let tril = Tensor::tril2(seq, DType::F32, &Device::Cpu)?;
            let upper = (Tensor::ones_like(&tril)? - tril)?;
            Some(
                (upper * -1e9)?
                    .to_dtype(self.dtype)?
                    .to_device(&self.device)?
                    .unsqueeze(0)?
                    .unsqueeze(0)?,
            )
        } else {
            None
        };

        let mut x = self.embed_tokens.forward(tokens)?;
        let rope = &self.rope;
        for layer in &mut self.layers {
            x = layer.forward(&x, rope, start_pos, mask.as_ref())?;
        }
        let x = self.norm.forward(&x)?;
        let last = x.i((.., seq - 1, ..))?;
        let logits = match &self.lm_head {
            Some(head) => head.forward(&last)?,
            None => last
                .contiguous()?
                .matmul(&self.embed_tokens.embeddings().t()?)?,
        };
        Ok(logits)
    }

    pub fn generate<F>(
        &mut self,
        prompt: &[u32],
        params: &SamplingParams,
        extra_stop_ids: &[u32],
        stop_strings: &[String],
        mut on_delta: F,
    ) -> Result<GenerateOutput>
    where
        F: FnMut(&str) -> Result<()>,
    {
        if prompt.is_empty() {
            bail!("prompt is empty after tokenization");
        }
        if params.max_tokens == 0 {
            bail!("max_tokens must be greater than 0");
        }
        let room = self.config.max_seq_len.saturating_sub(prompt.len());
        if room == 0 {
            bail!(
                "prompt is {} tokens, which already fills the {}-token context window",
                prompt.len(),
                self.config.max_seq_len
            );
        }
        let max_new = params.max_tokens.min(room);
        if max_new < params.max_tokens {
            tracing::warn!(
                requested = params.max_tokens,
                allowed = max_new,
                "max_tokens capped by the model context window"
            );
        }

        self.reset_cache();
        let input = Tensor::from_vec(prompt.to_vec(), (1, prompt.len()), &self.device)?;
        let logits = self.forward(&input, 0)?;
        let mut last_logits = logits.squeeze(0)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;

        let mut rng: StdRng = match params.seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => StdRng::from_entropy(),
        };

        let mut generated: Vec<u32> = Vec::with_capacity(max_new);
        let mut emitted = String::new();
        let mut finish_reason = "length";

        for step in 0..max_new {
            let next = sample(&mut last_logits, &generated, params, &mut rng);
            if self.stop_ids.contains(&next) || extra_stop_ids.contains(&next) {
                finish_reason = "stop";
                break;
            }
            generated.push(next);

            let decoded = self.tokenizer.decode(&generated, true).unwrap_or_default();
            let (visible, hit_stop) = truncate_at_stop(&decoded, stop_strings);
            // Byte-level BPE can split a UTF-8 character across tokens. While the
            // character is incomplete, decode() yields U+FFFD at the very end; hold
            // that tail back until the next token completes it.
            let stable = visible.trim_end_matches('\u{FFFD}');
            if stable.starts_with(&emitted) && stable.len() > emitted.len() {
                let delta = &stable[emitted.len()..];
                emitted.push_str(delta);
                on_delta(delta)?;
            }
            if hit_stop {
                finish_reason = "stop";
                break;
            }
            if step + 1 >= max_new {
                break;
            }

            let input = Tensor::from_vec(vec![next], (1, 1), &self.device)?;
            let logits = self.forward(&input, prompt.len() + step)?;
            last_logits = logits.squeeze(0)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        }

        // Always decode the complete sequence for the final response. This avoids
        // accumulating transient U+FFFD characters from incremental decoding.
        let final_decoded = self.tokenizer.decode(&generated, true).unwrap_or_default();
        let (final_visible, _) = truncate_at_stop(&final_decoded, stop_strings);
        let text = final_visible.trim_end_matches('\u{FFFD}').to_string();
        if text.starts_with(&emitted) && text.len() > emitted.len() {
            on_delta(&text[emitted.len()..])?;
        }

        Ok(GenerateOutput {
            text,
            completion_tokens: generated.len(),
            finish_reason,
        })
    }

    pub fn describe(&self) -> serde_json::Value {
        serde_json::json!({
            "family": self.family,
            "hidden_size": self.config.hidden_size,
            "intermediate_size": self.config.intermediate_size,
            "num_hidden_layers": self.config.num_hidden_layers,
            "num_attention_heads": self.config.num_attention_heads,
            "num_key_value_heads": self.config.num_key_value_heads,
            "vocab_size": self.config.vocab_size,
            "max_seq_len": self.config.max_seq_len,
            "head_dim": self.config.head_dim,
            "rms_norm_eps": self.config.rms_norm_eps,
            "attention_bias": self.config.attention_bias,
            "tie_word_embeddings": self.config.tie_word_embeddings,
        })
    }
}

fn linear_maybe_bias(
    in_dim: usize,
    out_dim: usize,
    bias: bool,
    vb: candle_nn::VarBuilder,
) -> Result<Linear> {
    Ok(candle_nn::linear_b(in_dim, out_dim, bias, vb)?)
}

fn truncate_at_stop<'a>(text: &'a str, stops: &[String]) -> (&'a str, bool) {
    let mut best: Option<usize> = None;
    for s in stops {
        if s.is_empty() {
            continue;
        }
        if let Some(pos) = text.find(s) {
            best = Some(best.map_or(pos, |b| b.min(pos)));
        }
    }
    match best {
        Some(pos) => (&text[..pos], true),
        None => (text, false),
    }
}

fn collect_eos_value(ids: &mut Vec<u32>, value: Option<&Value>) {
    match value {
        Some(Value::Number(n)) => {
            if let Some(v) = n.as_u64() {
                ids.push(v as u32);
            }
        }
        Some(Value::Array(items)) => {
            for item in items {
                if let Some(v) = item.as_u64() {
                    ids.push(v as u32);
                }
            }
        }
        _ => {}
    }
}
