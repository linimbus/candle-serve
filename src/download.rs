use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use indicatif::{ProgressBar, ProgressStyle};
use reqwest::{header, Client, StatusCode};
use std::{
    path::{Path, PathBuf},
    time::Duration,
};
use tokio::io::AsyncWriteExt;

const CORE_MODELS: &[(&str, &str, &str, &[&str])] = &[
    (
        "bge-m3",
        "BAAI/bge-m3",
        "bge-m3",
        &[
            "config.json",
            "pytorch_model.bin",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "sentencepiece.bpe.model",
            "1_Pooling/config.json",
            "modules.json",
            "sentence_bert_config.json",
            "config_sentence_transformers.json",
        ],
    ),
    (
        "xlm-roberta-base",
        "FacebookAI/xlm-roberta-base",
        "xlm-roberta-base",
        &[
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "sentencepiece.bpe.model",
        ],
    ),
    (
        "qwen2.5-0.5b-instruct",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "qwen2.5-0.5b-instruct",
        &[
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
        ],
    ),
    (
        "smollm2-360m-instruct",
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        "smollm2-360m-instruct",
        &[
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
        ],
    ),
];

const ALIASES: &[(&str, &str)] = &[
    ("qwen2.5-0.3b", "qwen2.5-0.5b-instruct"),
    ("qwen2.5-0.3b-instruct", "qwen2.5-0.5b-instruct"),
    ("qwen2.5-0.5b", "qwen2.5-0.5b-instruct"),
    ("smollm2", "smollm2-360m-instruct"),
    ("xlm-r", "xlm-roberta-base"),
    ("xlm-roberta", "xlm-roberta-base"),
];

#[derive(Debug, Clone, Default)]
pub struct DownloadOptions {
    pub output: PathBuf,
    pub models: Option<String>,
    pub endpoint: String,
    pub revision: String,
    pub proxy: Option<String>,
    pub force: bool,
    pub repo: Option<String>,
    pub dir: Option<String>,
    pub files: Option<String>,
}

pub async fn run(opts: DownloadOptions) -> Result<()> {
    let endpoint = opts.endpoint.trim_end_matches('/').to_string();
    let proxy = opts
        .proxy
        .clone()
        .or_else(|| std::env::var("HTTPS_PROXY").ok())
        .or_else(|| std::env::var("https_proxy").ok())
        .or_else(|| std::env::var("HTTP_PROXY").ok())
        .or_else(|| std::env::var("http_proxy").ok())
        .filter(|p| !p.trim().is_empty());

    let mut builder = Client::builder()
        .user_agent(concat!("candle-serve/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(6 * 60 * 60))
        .redirect(reqwest::redirect::Policy::limited(10));
    if let Some(proxy) = &proxy {
        println!("using proxy: {proxy}");
        builder = builder.proxy(reqwest::Proxy::all(proxy).context("invalid proxy URL")?);
    }
    let client = builder.build()?;
    let token = std::env::var("HF_TOKEN")
        .ok()
        .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok());

    let specs: Vec<DownloadSpec> = if let Some(repo) = &opts.repo {
        let dir = opts
            .dir
            .clone()
            .unwrap_or_else(|| repo.split('/').next_back().unwrap_or("model").to_string());
        let files = match &opts.files {
            Some(f) => f
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect(),
            None => fetch_repo_files(&client, &endpoint, repo, &opts.revision, token.as_deref())
                .await
                .with_context(|| {
                    "could not list repository files automatically; pass --files a,b,c"
                })?,
        };
        vec![(dir.clone(), repo.clone(), dir, files)]
    } else {
        select_core(&opts.models)?
    };

    std::fs::create_dir_all(&opts.output)
        .with_context(|| format!("cannot create {}", opts.output.display()))?;
    println!("download endpoint: {endpoint}");
    println!("output directory:  {}", opts.output.display());
    println!();

    for (id, repo, dir, files) in specs {
        let target = opts.output.join(&dir);
        std::fs::create_dir_all(&target)?;
        println!("== {id}  ({repo}) ==");
        let mut skipped = 0usize;
        for (idx, file) in files.iter().enumerate() {
            let dest = target.join(file);
            let url = format!(
                "{endpoint}/{repo}/resolve/{}/{file}?download=true",
                opts.revision
            );
            print!("[{}/{}] {file} ... ", idx + 1, files.len());
            let result = download_file(&client, &url, &dest, opts.force, token.as_deref()).await;
            match result {
                Ok(DownloadStatus::Downloaded) => println!("done"),
                Ok(DownloadStatus::AlreadyPresent) => {
                    println!("already present");
                    skipped += 1;
                }
                Err(e) => {
                    println!("FAILED");
                    return Err(e).with_context(|| {
                        format!("failed to download {repo}/{file}; try --proxy or --endpoint")
                    });
                }
            }
        }
        println!(
            "== {id} ready: {} ({} files already present) ==\n",
            target.display(),
            skipped
        );
    }

    println!(
        "All requested models are ready in {}",
        opts.output.display()
    );
    println!("Start the server with: candle-serve serve --config config/config.toml");
    Ok(())
}

type DownloadSpec = (String, String, String, Vec<String>);

fn select_core(models: &Option<String>) -> Result<Vec<DownloadSpec>> {
    let requested = models
        .as_deref()
        .unwrap_or("all")
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>();
    let all = requested.iter().any(|m| m == "all" || m == "*");

    let mut out = Vec::new();
    for (id, repo, dir, files) in CORE_MODELS {
        let selected = all
            || requested.iter().any(|r| {
                r == id
                    || ALIASES
                        .iter()
                        .any(|(alias, target)| r == alias && target == id)
            });
        if selected {
            out.push((
                id.to_string(),
                repo.to_string(),
                dir.to_string(),
                files.iter().map(|f| f.to_string()).collect(),
            ));
        }
    }
    if out.is_empty() {
        let known: Vec<&str> = CORE_MODELS.iter().map(|(id, ..)| *id).collect();
        bail!(
            "unknown model selection '{}'; known models: {}",
            requested.join(","),
            known.join(", ")
        );
    }
    Ok(out)
}

async fn fetch_repo_files(
    client: &Client,
    endpoint: &str,
    repo: &str,
    revision: &str,
    token: Option<&str>,
) -> Result<Vec<String>> {
    let url = format!("{endpoint}/api/models/{repo}/tree/{revision}?recursive=true");
    let mut req = client.get(url);
    if let Some(token) = token {
        req = req.bearer_auth(token);
    }
    let resp = req.send().await?;
    if !resp.status().is_success() {
        bail!("HTTP {} while listing {repo}", resp.status());
    }
    let items: Vec<serde_json::Value> = resp.json().await?;
    let mut files: Vec<String> = items
        .iter()
        .filter(|v| v.get("type").and_then(|t| t.as_str()) == Some("file"))
        .filter_map(|v| v.get("path").and_then(|p| p.as_str()).map(str::to_string))
        .filter(|p| needed_file(p))
        .collect();
    // Prefer safetensors when a repository ships both formats.
    if files.iter().any(|f| f.ends_with(".safetensors")) {
        files.retain(|f| !f.ends_with(".bin"));
    }
    files.sort();
    if files.is_empty() {
        bail!("no supported model files found in {repo}");
    }
    Ok(files)
}

fn needed_file(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    matches!(
        name,
        "config.json"
            | "generation_config.json"
            | "tokenizer.json"
            | "tokenizer_config.json"
            | "special_tokens_map.json"
            | "added_tokens.json"
            | "vocab.json"
            | "merges.txt"
            | "sentencepiece.bpe.model"
            | "spiece.model"
            | "chat_template.jinja"
    ) || name.ends_with(".safetensors")
        || name.ends_with(".safetensors.index.json")
        || name == "pytorch_model.bin"
        || (name.starts_with("pytorch_model-") && name.ends_with(".bin"))
}

enum DownloadStatus {
    Downloaded,
    AlreadyPresent,
}

async fn download_file(
    client: &Client,
    url: &str,
    dest: &Path,
    force: bool,
    token: Option<&str>,
) -> Result<DownloadStatus> {
    if force && dest.exists() {
        std::fs::remove_file(dest)?;
    }
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }

    let mut last_err: Option<anyhow::Error> = None;
    for attempt in 0..5 {
        match download_once(client, url, dest, token).await {
            Ok(Some(status)) => return Ok(status),
            Ok(None) => return Ok(DownloadStatus::AlreadyPresent),
            Err(e) => {
                last_err = Some(e);
                if attempt < 4 {
                    println!("retry {} ... ", attempt + 1);
                    tokio::time::sleep(Duration::from_secs(2u64.pow(attempt as u32))).await;
                }
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("download failed")))
}

async fn download_once(
    client: &Client,
    url: &str,
    dest: &Path,
    token: Option<&str>,
) -> Result<Option<DownloadStatus>> {
    let local_len = tokio::fs::metadata(dest)
        .await
        .map(|m| m.len())
        .unwrap_or(0);
    let mut req = client.get(url).header(header::ACCEPT_ENCODING, "identity");
    if local_len > 0 {
        req = req.header(header::RANGE, format!("bytes={local_len}-"));
    }
    if let Some(token) = token {
        req = req.bearer_auth(token);
    }
    let resp = req.send().await?;
    let status = resp.status();

    if status == StatusCode::RANGE_NOT_SATISFIABLE {
        return Ok(None);
    }
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        let snippet = body.chars().take(200).collect::<String>();
        bail!("HTTP {status}: {snippet}");
    }

    let resuming = status == StatusCode::PARTIAL_CONTENT && local_len > 0;
    let total = content_range_total(&resp).or_else(|| {
        resp.content_length()
            .map(|l| l + if resuming { local_len } else { 0 })
    });
    let start = if resuming { local_len } else { 0 };

    if !resuming && local_len > 0 {
        // Server ignored the Range header; restart from the beginning.
        tokio::fs::remove_file(dest).await.ok();
    }

    if let Some(total) = total {
        if start >= total {
            return Ok(None);
        }
    }

    let pb = match total {
        Some(total) => {
            let pb = ProgressBar::new(total);
            pb.set_position(start);
            pb.set_style(
                ProgressStyle::with_template(
                    "    {bar:28.cyan/blue} {bytes}/{total_bytes} ({eta})",
                )
                .unwrap()
                .progress_chars("=>-"),
            );
            pb
        }
        None => {
            let pb = ProgressBar::new_spinner();
            pb.set_style(ProgressStyle::with_template("    {spinner} {bytes}").unwrap());
            pb
        }
    };

    let mut file = if resuming {
        tokio::fs::OpenOptions::new()
            .append(true)
            .open(dest)
            .await?
    } else {
        tokio::fs::File::create(dest).await?
    };

    let mut stream = resp.bytes_stream();
    let mut written = start;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        file.write_all(&chunk).await?;
        written += chunk.len() as u64;
        pb.set_position(written);
    }
    file.flush().await?;
    pb.finish_and_clear();

    if let Some(total) = total {
        if written != total {
            bail!("incomplete download: wrote {written} of {total} bytes");
        }
    }
    Ok(Some(DownloadStatus::Downloaded))
}

fn content_range_total(resp: &reqwest::Response) -> Option<u64> {
    let value = resp.headers().get(header::CONTENT_RANGE)?.to_str().ok()?;
    let total = value.rsplit('/').next()?;
    total.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_model_files() {
        assert!(needed_file("config.json"));
        assert!(needed_file("model.safetensors"));
        assert!(needed_file("model-00001-of-00002.safetensors"));
        assert!(needed_file("nested/tokenizer.json"));
        assert!(!needed_file("README.md"));
        assert!(!needed_file("onnx/model.onnx"));
    }

    #[test]
    fn alias_selection_maps_qwen_03b() {
        let specs = select_core(&Some("qwen2.5-0.3b".to_string())).unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].0, "qwen2.5-0.5b-instruct");
    }
}
