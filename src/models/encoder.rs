use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::{embedding, linear, ops::softmax, Embedding, Linear, Module};
use serde::Deserialize;
use std::path::Path;
use tokenizers::{tokenizer::Tokenizer, TruncationDirection, TruncationParams, TruncationStrategy};

use super::weights::{detect_prefix, load_vb, maybe_pp};
use crate::config::Pooling;

#[derive(Debug, Deserialize)]
struct HfEncoderConfig {
    hidden_size: usize,
    num_attention_heads: usize,
    num_hidden_layers: usize,
    intermediate_size: usize,
    vocab_size: usize,
    #[serde(default = "default_eps")]
    layer_norm_eps: f64,
    #[serde(default)]
    max_position_embeddings: Option<usize>,
    #[serde(default)]
    type_vocab_size: Option<usize>,
    #[serde(default)]
    pad_token_id: Option<u32>,
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    hidden_act: Option<String>,
}

fn default_eps() -> f64 {
    1e-5
}

struct EncoderConfig {
    hidden_size: usize,
    num_attention_heads: usize,
    num_hidden_layers: usize,
    intermediate_size: usize,
    vocab_size: usize,
    layer_norm_eps: f64,
    max_position_embeddings: usize,
    type_vocab_size: usize,
    pad_token_id: u32,
    position_offset: usize,
}

/// LayerNorm from primitive ops (the fused kernel is missing on Metal).
struct LayerNormLayer {
    weight: Tensor,
    bias: Tensor,
    eps: f64,
}

impl LayerNormLayer {
    fn load(size: usize, eps: f64, vb: candle_nn::VarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get(size, "weight")?,
            bias: vb.get(size, "bias")?,
            eps,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = x.dtype();
        let x32 = if dtype == DType::F32 {
            x.clone()
        } else {
            x.to_dtype(DType::F32)?
        };
        let mean = x32.mean_keepdim(D::Minus1)?;
        let centered = x32.broadcast_sub(&mean)?;
        let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
        let denom = var.affine(1.0, self.eps)?.sqrt()?;
        let norm = centered.broadcast_div(&denom)?;
        let weight = self.weight.to_dtype(DType::F32)?;
        let bias = self.bias.to_dtype(DType::F32)?;
        let out = norm.broadcast_mul(&weight)?.broadcast_add(&bias)?;
        if dtype == DType::F32 {
            Ok(out)
        } else {
            Ok(out.to_dtype(dtype)?)
        }
    }
}

struct Embeddings {
    word: Embedding,
    position: Embedding,
    token_type: Embedding,
    layer_norm: LayerNormLayer,
}

impl Embeddings {
    fn forward(&self, tokens: &Tensor, positions: &Tensor, token_types: &Tensor) -> Result<Tensor> {
        let x = self.word.forward(tokens)?;
        let x = (x + self.position.forward(positions)?)?;
        let x = (x + self.token_type.forward(token_types)?)?;
        self.layer_norm.forward(&x)
    }
}

struct Attention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    n_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn forward(&self, x: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (b, seq, _) = x.dims3()?;
        let q = self
            .query
            .forward(x)?
            .reshape((b, seq, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .key
            .forward(x)?
            .reshape((b, seq, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .value
            .forward(x)?
            .reshape((b, seq, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
        let scores = scores.broadcast_add(mask)?;
        let probs = softmax(&scores, D::Minus1)?;
        let ctx = probs.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((
            b,
            seq,
            self.n_heads * self.head_dim,
        ))?;
        Ok(self.output.forward(&ctx)?)
    }
}

struct FeedForward {
    intermediate: Linear,
    output: Linear,
}

impl FeedForward {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.intermediate.forward(x)?.gelu_erf()?;
        Ok(self.output.forward(&h)?)
    }
}

struct EncoderLayer {
    attention: Attention,
    ln1: LayerNormLayer,
    ffn: FeedForward,
    ln2: LayerNormLayer,
}

impl EncoderLayer {
    fn forward(&self, x: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let h = self.attention.forward(x, mask)?;
        let x = self.ln1.forward(&(x + h)?)?;
        let h = self.ffn.forward(&x)?;
        self.ln2.forward(&(x + h)?)
    }
}

pub struct EncoderModel {
    embeddings: Embeddings,
    layers: Vec<EncoderLayer>,
    config: EncoderConfig,
    tokenizer: Tokenizer,
    pooling: Pooling,
    normalize: bool,
    max_seq_len: usize,
    device: Device,
    dtype: DType,
}

pub struct EmbedResult {
    pub vectors: Vec<Vec<f32>>,
    pub prompt_tokens: usize,
}

impl EncoderModel {
    pub fn load(
        path: &Path,
        device: &Device,
        dtype: DType,
        pooling: Pooling,
        normalize: bool,
        requested_max_seq: Option<usize>,
    ) -> Result<Self> {
        let cfg_text = std::fs::read_to_string(path.join("config.json"))
            .with_context(|| format!("missing {}/config.json", path.display()))?;
        let hf: HfEncoderConfig = serde_json::from_str(&cfg_text)
            .with_context(|| format!("invalid {}/config.json", path.display()))?;

        if let Some(act) = &hf.hidden_act {
            if act != "gelu" && act != "gelu_new" {
                bail!("unsupported hidden_act '{act}' (this encoder supports gelu)");
            }
        }

        let model_type = hf.model_type.unwrap_or_default();
        let position_offset = if model_type == "xlm-roberta" { 2 } else { 0 };
        let max_positions = hf.max_position_embeddings.unwrap_or(514);
        let usable = max_positions.saturating_sub(position_offset).max(1);
        let max_seq_len = requested_max_seq.unwrap_or(usable).min(usable);

        let vb = load_vb(path, dtype, device)?;
        let prefix = detect_prefix(&vb, &["embeddings.word_embeddings.weight"])?;
        let vb = maybe_pp(&vb, &prefix);
        let eps = hf.layer_norm_eps;

        let embeddings = Embeddings {
            word: embedding(
                hf.vocab_size,
                hf.hidden_size,
                vb.pp("embeddings.word_embeddings"),
            )?,
            position: embedding(
                max_positions,
                hf.hidden_size,
                vb.pp("embeddings.position_embeddings"),
            )?,
            token_type: embedding(
                hf.type_vocab_size.unwrap_or(1),
                hf.hidden_size,
                vb.pp("embeddings.token_type_embeddings"),
            )?,
            layer_norm: LayerNormLayer::load(hf.hidden_size, eps, vb.pp("embeddings.LayerNorm"))?,
        };

        let head_dim = hf.hidden_size / hf.num_attention_heads;
        if head_dim * hf.num_attention_heads != hf.hidden_size {
            bail!(
                "hidden_size {} is not divisible by num_attention_heads {}",
                hf.hidden_size,
                hf.num_attention_heads
            );
        }

        let mut layers = Vec::with_capacity(hf.num_hidden_layers);
        for i in 0..hf.num_hidden_layers {
            let lb = vb.pp(format!("encoder.layer.{i}"));
            let ab = lb.pp("attention");
            let sb = ab.pp("self");
            let attention = Attention {
                query: linear(hf.hidden_size, hf.hidden_size, sb.pp("query"))?,
                key: linear(hf.hidden_size, hf.hidden_size, sb.pp("key"))?,
                value: linear(hf.hidden_size, hf.hidden_size, sb.pp("value"))?,
                output: linear(hf.hidden_size, hf.hidden_size, ab.pp("output.dense"))?,
                n_heads: hf.num_attention_heads,
                head_dim,
            };
            layers.push(EncoderLayer {
                attention,
                ln1: LayerNormLayer::load(hf.hidden_size, eps, ab.pp("output.LayerNorm"))?,
                ffn: FeedForward {
                    intermediate: linear(
                        hf.hidden_size,
                        hf.intermediate_size,
                        lb.pp("intermediate.dense"),
                    )?,
                    output: linear(hf.intermediate_size, hf.hidden_size, lb.pp("output.dense"))?,
                },
                ln2: LayerNormLayer::load(hf.hidden_size, eps, lb.pp("output.LayerNorm"))?,
            });
        }

        let mut tokenizer = Tokenizer::from_file(path.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer.json: {e}"))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: max_seq_len,
                strategy: TruncationStrategy::LongestFirst,
                stride: 0,
                direction: TruncationDirection::Right,
            }))
            .map_err(|e| anyhow::anyhow!("failed to configure tokenizer truncation: {e}"))?;

        let default_pad = if model_type == "xlm-roberta" { 1 } else { 0 };
        let config = EncoderConfig {
            hidden_size: hf.hidden_size,
            num_attention_heads: hf.num_attention_heads,
            num_hidden_layers: hf.num_hidden_layers,
            intermediate_size: hf.intermediate_size,
            vocab_size: hf.vocab_size,
            layer_norm_eps: eps,
            max_position_embeddings: max_positions,
            type_vocab_size: hf.type_vocab_size.unwrap_or(1),
            pad_token_id: hf.pad_token_id.unwrap_or(default_pad),
            position_offset,
        };

        tracing::info!(
            hidden = config.hidden_size,
            layers = config.num_hidden_layers,
            heads = config.num_attention_heads,
            max_seq_len,
            ?pooling,
            "encoder loaded"
        );

        Ok(Self {
            embeddings,
            layers,
            config,
            tokenizer,
            pooling,
            normalize,
            max_seq_len,
            device: device.clone(),
            dtype,
        })
    }

    pub fn embedding_dim(&self) -> usize {
        self.config.hidden_size
    }

    pub fn tokenize(&self, text: &str, add_special: bool) -> Result<(Vec<u32>, Vec<String>)> {
        let enc = self
            .tokenizer
            .encode(text, add_special)
            .map_err(|e| anyhow::anyhow!("tokenization failed: {e}"))?;
        Ok((enc.get_ids().to_vec(), enc.get_tokens().to_vec()))
    }

    pub fn embed(
        &self,
        texts: &[String],
        dimensions: Option<usize>,
        normalize: Option<bool>,
    ) -> Result<EmbedResult> {
        if texts.is_empty() {
            bail!("input must contain at least one string");
        }
        if texts.len() > 64 {
            bail!("too many inputs in one request (max 64)");
        }

        let mut token_ids: Vec<Vec<u32>> = Vec::with_capacity(texts.len());
        let mut prompt_tokens = 0usize;
        for text in texts {
            let enc = self
                .tokenizer
                .encode(text.as_str(), true)
                .map_err(|e| anyhow::anyhow!("tokenization failed: {e}"))?;
            prompt_tokens += enc.get_ids().len();
            token_ids.push(enc.get_ids().to_vec());
        }

        let seq_len = token_ids.iter().map(Vec::len).max().unwrap_or(0).max(1);
        let batch = token_ids.len();
        let pad = self.config.pad_token_id;
        let mut flat_ids = Vec::with_capacity(batch * seq_len);
        let mut flat_mask = Vec::with_capacity(batch * seq_len);
        for ids in &token_ids {
            flat_ids.extend_from_slice(ids);
            flat_ids.extend(std::iter::repeat_n(pad, seq_len - ids.len()));
            flat_mask.extend(std::iter::repeat_n(1f32, ids.len()));
            flat_mask.extend(std::iter::repeat_n(0f32, seq_len - ids.len()));
        }

        let tokens = Tensor::from_vec(flat_ids, (batch, seq_len), &self.device)?;
        let mask = Tensor::from_vec(flat_mask, (batch, seq_len), &self.device)?;
        let features = self.forward(&tokens, &mask)?;
        let pooled = self.pool(&features, &mask)?;

        let normalize = normalize.unwrap_or(self.normalize);
        let mut pooled = if let Some(dim) = dimensions {
            if dim == 0 || dim > pooled.dim(1)? {
                bail!("dimensions must be between 1 and {}", pooled.dim(1)?);
            }
            pooled.narrow(D::Minus1, 0, dim)?
        } else {
            pooled
        };
        if normalize {
            pooled = l2_normalize(&pooled)?;
        }
        let vectors = pooled.to_dtype(DType::F32)?.to_vec2::<f32>()?;

        Ok(EmbedResult {
            vectors,
            prompt_tokens,
        })
    }

    fn forward(&self, tokens: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (b, seq) = tokens.dims2()?;
        let positions: Vec<u32> = (0..seq)
            .map(|i| (i + self.config.position_offset) as u32)
            .collect();
        let positions =
            Tensor::from_vec(positions, (1, seq), &self.device)?.broadcast_as((b, seq))?;
        let token_types = Tensor::zeros((b, seq), DType::U32, &self.device)?;
        let mut x = self.embeddings.forward(tokens, &positions, &token_types)?;

        // (b, seq) 0/1 mask -> additive (b, 1, 1, seq) mask
        let additive = ((1.0 - mask)? * -1e9)?
            .unsqueeze(1)?
            .unsqueeze(2)?
            .to_dtype(self.dtype)?;

        for layer in &self.layers {
            x = layer.forward(&x, &additive)?;
        }
        Ok(x)
    }

    fn pool(&self, features: &Tensor, mask: &Tensor) -> Result<Tensor> {
        match self.pooling {
            Pooling::Cls => Ok(features.i((.., 0, ..))?),
            Pooling::Mean => {
                let mask = mask.unsqueeze(2)?; // (b, seq, 1)
                let summed = features.broadcast_mul(&mask)?.sum(1)?;
                let counts = mask.sum(1)?.clamp(1f32, f32::MAX)?;
                Ok(summed.broadcast_div(&counts)?)
            }
            Pooling::Last => {
                let mask_vec = mask.to_vec2::<f32>()?;
                let mut rows = Vec::with_capacity(mask_vec.len());
                for (i, m) in mask_vec.iter().enumerate() {
                    let Some(last) = m.iter().rposition(|v| *v > 0.0) else {
                        bail!("cannot pool an empty sequence");
                    };
                    rows.push(
                        features
                            .narrow(0, i, 1)?
                            .narrow(1, last, 1)?
                            .squeeze(0)?
                            .squeeze(0)?,
                    );
                }
                Ok(Tensor::stack(&rows, 0)?)
            }
        }
    }

    pub fn describe(&self) -> serde_json::Value {
        serde_json::json!({
            "hidden_size": self.config.hidden_size,
            "intermediate_size": self.config.intermediate_size,
            "num_hidden_layers": self.config.num_hidden_layers,
            "num_attention_heads": self.config.num_attention_heads,
            "max_seq_len": self.max_seq_len,
            "max_position_embeddings": self.config.max_position_embeddings,
            "vocab_size": self.config.vocab_size,
            "type_vocab_size": self.config.type_vocab_size,
            "layer_norm_eps": self.config.layer_norm_eps,
            "pooling": self.pooling,
            "normalize": self.normalize,
        })
    }
}

fn l2_normalize(x: &Tensor) -> Result<Tensor> {
    let norm = x
        .sqr()?
        .sum_keepdim(D::Minus1)?
        .sqrt()?
        .clamp(1e-12, f32::MAX)?;
    Ok(x.broadcast_div(&norm)?)
}
