pub mod causal;
pub mod encoder;
pub mod sampling;
pub mod template;
pub mod weights;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device};
use std::path::Path;

use crate::config::{Family, ModelKind, ModelSpec};
use causal::CausalModel;
use encoder::EncoderModel;

pub enum LoadedModel {
    Encoder(Box<EncoderModel>),
    Causal(Box<CausalModel>),
}

impl LoadedModel {
    pub fn describe(&self) -> serde_json::Value {
        match self {
            Self::Encoder(m) => m.describe(),
            Self::Causal(m) => m.describe(),
        }
    }
}

pub fn load_model(
    spec: &ModelSpec,
    path: &Path,
    device: &Device,
    dtype: DType,
) -> Result<LoadedModel> {
    if !path.join("config.json").is_file() {
        bail!(
            "model '{}' is not downloaded: {} is missing. Run `candle-serve download` first.",
            spec.id,
            path.join("config.json").display()
        );
    }

    let cfg_text = std::fs::read_to_string(path.join("config.json"))?;
    let cfg: serde_json::Value = serde_json::from_str(&cfg_text)
        .with_context(|| format!("invalid {}/config.json", path.display()))?;
    let model_type = cfg
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or_default();

    let family = spec.family.unwrap_or(Family::Auto);
    let family_name = match family {
        Family::Auto => model_type.to_string(),
        Family::Bert => "bert".to_string(),
        Family::XlmRoberta => "xlm-roberta".to_string(),
        Family::Qwen2 => "qwen2".to_string(),
        Family::Llama => "llama".to_string(),
    };

    match spec.kind {
        ModelKind::Embedding => {
            if family_name != "xlm-roberta" && family_name != "bert" {
                bail!(
                    "model '{}' has model_type '{}', but embedding models must be bert or xlm-roberta",
                    spec.id,
                    family_name
                );
            }
            let model = EncoderModel::load(
                path,
                device,
                dtype,
                spec.pooling,
                spec.normalize,
                spec.max_seq_len,
            )
            .with_context(|| format!("failed to load embedding model '{}'", spec.id))?;
            Ok(LoadedModel::Encoder(Box::new(model)))
        }
        ModelKind::Chat => {
            if family_name != "qwen2" && family_name != "llama" {
                bail!(
                    "model '{}' has model_type '{}', but chat models must be qwen2 or llama",
                    spec.id,
                    family_name
                );
            }
            let model =
                CausalModel::load(path, device, dtype, Some(&family_name), spec.max_seq_len)
                    .with_context(|| format!("failed to load chat model '{}'", spec.id))?;
            Ok(LoadedModel::Causal(Box::new(model)))
        }
    }
}
