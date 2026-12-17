use anyhow::{bail, Context, Result};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use std::path::{Path, PathBuf};

/// Load a Candle `VarBuilder` from a model directory.
///
/// Preference order:
/// 1. one or more `*.safetensors` files (including sharded checkpoints)
/// 2. `pytorch_model.bin` / sharded `pytorch_model-*.bin` (via Candle's pth reader)
pub fn load_vb(path: &Path, dtype: DType, device: &Device) -> Result<VarBuilder<'static>> {
    let mut safetensors = Vec::new();
    let mut pth = Vec::new();
    for entry in std::fs::read_dir(path)
        .with_context(|| format!("cannot read model directory {}", path.display()))?
    {
        let entry = entry?;
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        match p.extension().and_then(|e| e.to_str()) {
            Some("safetensors") => safetensors.push(p),
            Some("bin") => {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
                if name.starts_with("pytorch_model") {
                    pth.push(p);
                }
            }
            _ => {}
        }
    }
    safetensors.sort();
    pth.sort();

    if !safetensors.is_empty() {
        tracing::info!(files = safetensors.len(), "loading safetensors weights");
        // SAFETY: the files are only read through mmap and are kept alive by the VarBuilder.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&safetensors, dtype, device)? };
        return Ok(vb);
    }

    if !pth.is_empty() {
        let bin = prefer_single_file(&pth, "pytorch_model.bin");
        tracing::info!(file = %bin.display(), "loading PyTorch weights (pytorch_model.bin)");
        let vb = VarBuilder::from_pth(&bin, dtype, device).with_context(|| {
            format!(
                "failed to read {}. If Candle cannot parse this checkpoint, convert it to \
                 safetensors (see scripts/convert_to_safetensors.py)",
                bin.display()
            )
        })?;
        return Ok(vb);
    }

    bail!(
        "no model weights found in {} (expected *.safetensors or pytorch_model.bin)",
        path.display()
    )
}

fn prefer_single_file(files: &[PathBuf], name: &str) -> PathBuf {
    files
        .iter()
        .find(|p| p.file_name().and_then(|n| n.to_str()) == Some(name))
        .cloned()
        .unwrap_or_else(|| files[0].clone())
}

/// Detect an optional state-dict prefix such as `roberta.` or `model.`.
pub fn detect_prefix(vb: &VarBuilder, probes: &[&str]) -> Result<String> {
    for prefix in ["", "roberta.", "model.", "transformer."] {
        for probe in probes {
            let key = format!("{prefix}{probe}");
            if vb.contains_tensor(&key) {
                return Ok(prefix.to_string());
            }
        }
    }
    bail!(
        "could not find any of {:?} in the checkpoint; check that the model directory is complete",
        probes
    )
}

pub fn maybe_pp<'a>(vb: &VarBuilder<'a>, prefix: &str) -> VarBuilder<'a> {
    if prefix.is_empty() {
        vb.clone()
    } else {
        vb.pp(prefix.trim_end_matches('.'))
    }
}

pub fn available_weight_files(path: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(path) else {
        return Vec::new();
    };
    let mut files: Vec<String> = entries
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            let name = p.file_name()?.to_str()?.to_string();
            if name.ends_with(".safetensors") || name.starts_with("pytorch_model") {
                Some(name)
            } else {
                None
            }
        })
        .collect();
    files.sort();
    files
}
