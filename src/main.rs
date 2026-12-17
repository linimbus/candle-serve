mod api;
mod config;
mod download;
mod error;
mod manager;
mod models;
mod server;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};
use tracing_subscriber::EnvFilter;

use config::Config;

#[derive(Parser)]
#[command(
    name = "candle-serve",
    version,
    about = "Local small-model inference server built on Rust Candle",
    long_about = None
)]
struct Cli {
    /// Path to config.toml
    #[arg(
        long,
        global = true,
        default_value = "config/config.toml",
        env = "CANDLE_SERVE_CONFIG"
    )]
    config: PathBuf,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Start the HTTP API server
    Serve {
        #[arg(long)]
        host: Option<String>,
        #[arg(long)]
        port: Option<u16>,
        #[arg(long)]
        api_key: Option<String>,
        /// auto | cpu | metal | cuda | cuda:N
        #[arg(long)]
        device: Option<String>,
    },
    /// Download model weights (default: all bundled models)
    Download {
        /// Output directory
        #[arg(long, default_value = "models")]
        output: PathBuf,
        /// Comma separated ids, or "all" (default: all)
        #[arg(long)]
        models: Option<String>,
        /// Hugging Face compatible endpoint (e.g. https://hf-mirror.com)
        #[arg(long, default_value = "https://huggingface.co", env = "HF_ENDPOINT")]
        endpoint: String,
        #[arg(long, default_value = "main")]
        revision: String,
        /// Proxy for downloads, e.g. http://192.168.3.3:8090
        #[arg(long, env = "HTTPS_PROXY")]
        proxy: Option<String>,
        /// Re-download files that already exist
        #[arg(long)]
        force: bool,
        /// Download an arbitrary repository (requires --dir, or derives it from the repo name)
        #[arg(long)]
        repo: Option<String>,
        /// Local directory name for --repo
        #[arg(long)]
        dir: Option<String>,
        /// Comma separated files for --repo (otherwise listed from the HF API)
        #[arg(long)]
        files: Option<String>,
    },
    /// List configured models and whether their files are present
    Models,
    /// Validate the config and check model files
    Check,
}

#[tokio::main]
async fn main() {
    init_tracing();
    if let Err(e) = run().await {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

async fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Serve {
            host,
            port,
            api_key,
            device,
        } => {
            server::serve(server::ServeOptions {
                config: cli.config,
                host,
                port,
                api_key,
                device,
            })
            .await
        }
        Command::Download {
            output,
            models,
            endpoint,
            revision,
            proxy,
            force,
            repo,
            dir,
            files,
        } => {
            download::run(download::DownloadOptions {
                output,
                models,
                endpoint,
                revision,
                proxy,
                force,
                repo,
                dir,
                files,
            })
            .await
        }
        Command::Models => list_models(&cli.config),
        Command::Check => check_models(&cli.config),
    }
}

fn list_models(config_path: &Path) -> Result<()> {
    let config = Config::load(config_path)?;
    println!("models_dir: {}\n", config.models_dir.display());
    for m in &config.models {
        let path = config.model_path(m);
        let ready = model_ready(&path);
        println!(
            "{:<28} {:<10} {:<8} {}",
            m.id,
            m.kind.as_str(),
            if ready { "ready" } else { "missing" },
            path.display()
        );
    }
    Ok(())
}

fn check_models(config_path: &Path) -> Result<()> {
    let config = Config::load(config_path)?;
    println!(
        "config:     {}",
        std::fs::canonicalize(config_path)?.display()
    );
    println!("models_dir: {}\n", config.models_dir.display());
    let mut failures = 0usize;
    for m in &config.models {
        let path = config.model_path(m);
        let mut problems = Vec::new();
        if !path.join("config.json").is_file() {
            problems.push("config.json missing".to_string());
        }
        if !path.join("tokenizer.json").is_file() {
            problems.push("tokenizer.json missing".to_string());
        }
        let weights = models::weights::available_weight_files(&path);
        if weights.is_empty() {
            problems.push("no *.safetensors or pytorch_model.bin".to_string());
        }
        if m.kind == config::ModelKind::Chat && !path.join("tokenizer_config.json").is_file() {
            problems.push("tokenizer_config.json missing (chat template)".to_string());
        }
        if problems.is_empty() {
            println!("OK   {:<28} {}", m.id, path.display());
        } else {
            failures += 1;
            println!("FAIL {:<28} {}", m.id, path.display());
            for p in problems {
                println!("       - {p}");
            }
        }
    }
    if failures > 0 {
        bail!(
            "{failures} model(s) are not ready; run `candle-serve download --output {}`",
            config.models_dir.display()
        );
    }
    Ok(())
}

fn model_ready(path: &Path) -> bool {
    path.join("config.json").is_file()
        && path.join("tokenizer.json").is_file()
        && !models::weights::available_weight_files(path).is_empty()
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("candle_serve=info,tower_http=info"));
    use std::io::IsTerminal;
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .with_ansi(std::io::stdout().is_terminal())
        .compact()
        .init();
}
