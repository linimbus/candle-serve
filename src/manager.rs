use anyhow::{bail, Context, Result};
use candle_core::Device;
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use crate::{
    config::{Config, ModelKind, ModelSpec},
    models::{load_model, LoadedModel},
};

pub struct ModelHandle {
    pub spec: ModelSpec,
    pub path: PathBuf,
    pub model: Mutex<LoadedModel>,
    pub loaded_at: Instant,
    last_used_ms: AtomicU64,
}

impl ModelHandle {
    pub fn touch(&self) {
        self.last_used_ms.store(now_ms(), Ordering::Relaxed);
    }

    pub fn loaded_seconds(&self) -> u64 {
        self.loaded_at.elapsed().as_secs()
    }
}

pub struct ModelManager {
    config: Arc<Config>,
    device: Device,
    loaded: Mutex<HashMap<String, Arc<ModelHandle>>>,
    load_lock: Mutex<()>,
}

impl ModelManager {
    pub fn new(config: Arc<Config>) -> Result<Self> {
        let device = create_device(&config.server.device)?;
        tracing::info!(?device, "compute device ready");
        Ok(Self {
            config,
            device,
            loaded: Mutex::new(HashMap::new()),
            load_lock: Mutex::new(()),
        })
    }

    pub fn device_label(&self) -> String {
        match &self.device {
            Device::Cpu => "cpu".to_string(),
            Device::Cuda(_) => "cuda".to_string(),
            Device::Metal(_) => "metal".to_string(),
        }
    }

    /// Resolve a model name (id or alias) and optionally check its kind.
    pub fn resolve_spec(&self, name: Option<&str>, kind: ModelKind) -> Result<ModelSpec> {
        let name = match name {
            Some(n) if !n.trim().is_empty() => n.trim().to_string(),
            _ => {
                let default = match kind {
                    ModelKind::Embedding => self.config.defaults.embedding.as_ref(),
                    ModelKind::Chat => self.config.defaults.chat.as_ref(),
                };
                match default {
                    Some(id) => id.clone(),
                    None => bail!(
                        "no `model` was provided and defaults.{} is not configured",
                        kind.as_str()
                    ),
                }
            }
        };
        let spec = self
            .config
            .model(&name)
            .with_context(|| {
                let available: Vec<&str> = self
                    .config
                    .models
                    .iter()
                    .filter(|m| m.kind == kind)
                    .map(|m| m.id.as_str())
                    .collect();
                format!(
                    "unknown model '{}'; available {} models: {}",
                    name,
                    kind.as_str(),
                    available.join(", ")
                )
            })?
            .clone();
        if spec.kind != kind {
            bail!(
                "model '{}' is a {} model, not a {} model",
                spec.id,
                spec.kind.as_str(),
                kind.as_str()
            );
        }
        Ok(spec)
    }

    pub fn get(&self, spec: &ModelSpec) -> Result<Arc<ModelHandle>> {
        if let Some(handle) = self
            .loaded
            .lock()
            .map_err(|_| anyhow::anyhow!("model registry lock poisoned"))?
            .get(&spec.id)
            .cloned()
        {
            handle.touch();
            return Ok(handle);
        }

        let _guard = self
            .load_lock
            .lock()
            .map_err(|_| anyhow::anyhow!("model load lock poisoned"))?;

        // Another request may have loaded it while we waited.
        if let Some(handle) = self
            .loaded
            .lock()
            .map_err(|_| anyhow::anyhow!("model registry lock poisoned"))?
            .get(&spec.id)
            .cloned()
        {
            handle.touch();
            return Ok(handle);
        }

        let path = self.config.model_path(spec);
        let dtype_spec = spec.dtype.unwrap_or(self.config.server.dtype);
        let dtype = dtype_spec.to_candle(&self.device);
        tracing::info!(
            id = %spec.id,
            path = %path.display(),
            ?dtype,
            "loading model (first request may take a while)"
        );
        let started = Instant::now();
        let loaded = load_model(spec, &path, &self.device, dtype)?;
        tracing::info!(
            id = %spec.id,
            elapsed_ms = started.elapsed().as_millis(),
            "model ready"
        );

        let handle = Arc::new(ModelHandle {
            spec: spec.clone(),
            path,
            model: Mutex::new(loaded),
            loaded_at: Instant::now(),
            last_used_ms: AtomicU64::new(now_ms()),
        });

        let mut map = self
            .loaded
            .lock()
            .map_err(|_| anyhow::anyhow!("model registry lock poisoned"))?;
        map.insert(spec.id.clone(), handle.clone());
        self.evict_locked(&mut map, &spec.id);
        Ok(handle)
    }

    fn evict_locked(&self, map: &mut HashMap<String, Arc<ModelHandle>>, keep: &str) {
        let limit = self.config.server.max_loaded_models;
        if limit == 0 {
            return;
        }
        while map.len() > limit {
            let victim = map
                .iter()
                .filter(|(id, _)| id.as_str() != keep)
                .min_by_key(|(_, h)| h.last_used_ms.load(Ordering::Relaxed))
                .map(|(id, _)| id.clone());
            match victim {
                Some(id) => {
                    map.remove(&id);
                    tracing::info!(id = %id, "evicted model from memory (max_loaded_models)");
                }
                None => break,
            }
        }
    }

    pub fn loaded_info(&self) -> Vec<serde_json::Value> {
        let Ok(map) = self.loaded.lock() else {
            return Vec::new();
        };
        let mut out: Vec<_> = map
            .values()
            .map(|h| {
                let details = h.model.try_lock().ok().map(|m| m.describe());
                serde_json::json!({
                    "id": h.spec.id,
                    "type": h.spec.kind.as_str(),
                    "path": h.path.display().to_string(),
                    "uptime_seconds": h.loaded_seconds(),
                    "details": details,
                })
            })
            .collect();
        out.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
        out
    }

    pub fn is_loaded(&self, id: &str) -> bool {
        self.loaded
            .lock()
            .map(|m| m.contains_key(id))
            .unwrap_or(false)
    }
}

fn create_device(name: &str) -> Result<Device> {
    match name.trim().to_ascii_lowercase().as_str() {
        "cpu" => Ok(Device::Cpu),
        "auto" => {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            {
                if let Ok(d) = Device::new_metal(0) {
                    tracing::info!("Metal backend enabled");
                    return Ok(d);
                }
            }
            #[cfg(feature = "cuda")]
            {
                if let Ok(d) = Device::new_cuda(0) {
                    tracing::info!("CUDA backend enabled");
                    return Ok(d);
                }
            }
            Ok(Device::Cpu)
        }
        "metal" => {
            #[cfg(feature = "metal")]
            {
                Ok(Device::new_metal(0)?)
            }
            #[cfg(not(feature = "metal"))]
            {
                bail!("this binary was built without the `metal` feature")
            }
        }
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                Ok(Device::new_cuda(0)?)
            }
            #[cfg(not(feature = "cuda"))]
            {
                bail!("this binary was built without the `cuda` feature")
            }
        }
        other if other.starts_with("cuda:") => {
            let ordinal: usize = other[5..]
                .parse()
                .with_context(|| format!("invalid device '{name}'"))?;
            #[cfg(feature = "cuda")]
            {
                Ok(Device::new_cuda(ordinal)?)
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = ordinal;
                bail!("this binary was built without the `cuda` feature")
            }
        }
        other => bail!("unknown device '{other}' (expected auto, cpu, metal, cuda or cuda:N)"),
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
