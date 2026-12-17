use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    #[serde(default = "default_models_dir")]
    pub models_dir: PathBuf,
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub defaults: Defaults,
    #[serde(default)]
    pub models: Vec<ModelSpec>,
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("cannot read config file {}", path.display()))?;
        let mut cfg: Config =
            toml::from_str(&text).with_context(|| format!("invalid TOML in {}", path.display()))?;

        // Relative models_dir is resolved against the config file directory, which makes
        // `candle-serve --config config/config.toml` work from any current directory.
        if cfg.models_dir.is_relative() {
            let base = path.parent().unwrap_or_else(|| Path::new("."));
            cfg.models_dir = base.join(&cfg.models_dir);
        }
        cfg.models_dir = normalize_path(&cfg.models_dir);
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.models.is_empty() {
            bail!("config contains no [[models]] entries");
        }
        let mut seen = HashSet::new();
        let mut ids = HashSet::new();
        for m in &self.models {
            if m.id.trim().is_empty() {
                bail!("model id cannot be empty");
            }
            if !seen.insert(m.id.clone()) {
                bail!("duplicate model id '{}'", m.id);
            }
            ids.insert(m.id.clone());
            for alias in &m.aliases {
                if !seen.insert(alias.clone()) {
                    bail!("duplicate model id/alias '{alias}'");
                }
            }
        }
        if let Some(id) = &self.defaults.embedding {
            self.model(id)
                .with_context(|| format!("defaults.embedding points to unknown model '{id}'"))?;
        }
        if let Some(id) = &self.defaults.chat {
            self.model(id)
                .with_context(|| format!("defaults.chat points to unknown model '{id}'"))?;
        }
        Ok(())
    }

    pub fn model(&self, name: &str) -> Option<&ModelSpec> {
        self.models
            .iter()
            .find(|m| m.id == name || m.aliases.iter().any(|a| a == name))
    }

    pub fn model_path(&self, spec: &ModelSpec) -> PathBuf {
        let p = Path::new(&spec.path);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.models_dir.join(p)
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ServerConfig {
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub cors: bool,
    /// 0 means unlimited. LRU eviction keeps memory usage bounded.
    #[serde(default = "default_max_loaded")]
    pub max_loaded_models: usize,
    #[serde(default = "default_body_limit")]
    pub body_limit_mb: usize,
    /// auto | cpu | metal | cuda | cuda:N
    #[serde(default = "default_device")]
    pub device: String,
    #[serde(default)]
    pub dtype: ModelDtype,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: default_host(),
            port: default_port(),
            api_key: None,
            cors: false,
            max_loaded_models: default_max_loaded(),
            body_limit_mb: default_body_limit(),
            device: default_device(),
            dtype: ModelDtype::Auto,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Defaults {
    pub embedding: Option<String>,
    pub chat: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelSpec {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: ModelKind,
    /// Absolute path or path relative to `models_dir`.
    pub path: String,
    /// Auto-detected from config.json when omitted.
    #[serde(default)]
    pub family: Option<Family>,
    #[serde(default)]
    pub dtype: Option<ModelDtype>,
    #[serde(default)]
    pub max_seq_len: Option<usize>,
    #[serde(default)]
    pub pooling: Pooling,
    #[serde(default = "default_true")]
    pub normalize: bool,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub default_max_tokens: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    Embedding,
    Chat,
}

impl ModelKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Embedding => "embedding",
            Self::Chat => "chat",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Family {
    Auto,
    Bert,
    XlmRoberta,
    Qwen2,
    Llama,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ModelDtype {
    #[default]
    Auto,
    F32,
    F16,
    Bf16,
}

impl ModelDtype {
    pub fn to_candle(self, device: &candle_core::Device) -> candle_core::DType {
        use candle_core::{DType, Device};
        match self {
            Self::F32 => DType::F32,
            Self::F16 => DType::F16,
            Self::Bf16 => DType::BF16,
            Self::Auto => match device {
                Device::Cpu => DType::F32,
                _ => DType::F16,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Pooling {
    #[default]
    Cls,
    Mean,
    Last,
}

fn default_models_dir() -> PathBuf {
    PathBuf::from("models")
}
fn default_host() -> String {
    "0.0.0.0".to_string()
}
fn default_port() -> u16 {
    8080
}
fn default_max_loaded() -> usize {
    2
}
fn default_body_limit() -> usize {
    16
}
fn default_device() -> String {
    "auto".to_string()
}
fn default_true() -> bool {
    true
}

fn normalize_path(path: &Path) -> PathBuf {
    // std has no canonicalize for paths that may not exist yet; do a light normalization.
    use std::path::Component;
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(c);
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_models_dir_relative_to_config() {
        let dir = std::env::temp_dir().join(format!("candle-serve-config-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        std::fs::write(
            &path,
            r#"
models_dir = "../models"
[defaults]
embedding = "m"
[[models]]
id = "m"
type = "embedding"
path = "bge-m3"
"#,
        )
        .unwrap();
        let cfg = Config::load(&path).unwrap();
        assert_eq!(cfg.models_dir, dir.parent().unwrap().join("models"));
        assert_eq!(
            cfg.model_path(&cfg.models[0]),
            dir.parent().unwrap().join("models/bge-m3")
        );
        std::fs::remove_dir_all(dir).ok();
    }
}
