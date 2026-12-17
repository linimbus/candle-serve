use anyhow::{Context, Result};
use axum::{
    extract::DefaultBodyLimit,
    middleware,
    routing::{get, post},
    Router,
};
use std::{path::PathBuf, sync::Arc};
use tower_http::{
    cors::{Any, CorsLayer},
    trace::TraceLayer,
};

use crate::{
    api::{self, AppState},
    config::Config,
    manager::ModelManager,
};

pub struct ServeOptions {
    pub config: PathBuf,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub api_key: Option<String>,
    pub device: Option<String>,
}

pub async fn serve(opts: ServeOptions) -> Result<()> {
    let mut config = Config::load(&opts.config)?;
    if let Some(host) = opts
        .host
        .or_else(|| std::env::var("CANDLE_SERVE_HOST").ok())
    {
        config.server.host = host;
    }
    if let Some(port) = opts.port.or_else(|| {
        std::env::var("CANDLE_SERVE_PORT")
            .ok()
            .and_then(|p| p.parse().ok())
    }) {
        config.server.port = port;
    }
    if let Some(key) = opts
        .api_key
        .or_else(|| std::env::var("CANDLE_SERVE_API_KEY").ok())
    {
        config.server.api_key = Some(key);
    }
    if let Some(device) = opts
        .device
        .or_else(|| std::env::var("CANDLE_SERVE_DEVICE").ok())
    {
        config.server.device = device;
    }
    if let Some(dir) = std::env::var_os("CANDLE_SERVE_MODELS_DIR") {
        config.models_dir = PathBuf::from(dir);
    }

    let config = Arc::new(config);
    let manager = Arc::new(ModelManager::new(config.clone())?);
    let state = AppState {
        config: config.clone(),
        manager,
        api_key: config
            .server
            .api_key
            .as_ref()
            .filter(|k| !k.trim().is_empty())
            .map(|k| Arc::from(k.as_str())),
        started: std::time::Instant::now(),
    };

    let protected = Router::new()
        .route("/v1/models", get(api::list_models))
        .route("/v1/embeddings", post(api::embeddings))
        .route("/v1/chat/completions", post(api::chat_completions))
        .route("/v1/completions", post(api::completions))
        .route("/v1/tokenize", post(api::tokenize))
        .route_layer(middleware::from_fn_with_state(state.clone(), api::auth_mw));

    let mut app = Router::new()
        .route("/", get(api::root))
        .route("/health", get(api::health))
        .merge(protected);
    if config.server.cors {
        app = app.layer(
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any),
        );
    }
    let app = app
        .layer(TraceLayer::new_for_http())
        .layer(DefaultBodyLimit::max(
            config.server.body_limit_mb.max(1) * 1024 * 1024,
        ))
        .with_state(state);

    let addr = format!("{}:{}", config.server.host, config.server.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("cannot bind {addr}"))?;
    let local = listener.local_addr()?;
    tracing::info!("candle-serve listening on http://{local}");
    tracing::info!("models dir: {}", config.models_dir.display());
    if config.server.api_key.is_some() {
        tracing::info!("API key authentication enabled");
    }

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("HTTP server failed")?;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    tracing::info!("shutdown signal received");
}
