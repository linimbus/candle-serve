use axum::{
    extract::State,
    http::Request,
    middleware::Next,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    Json,
};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    convert::Infallible,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::{
    config::{Config, ModelKind, ModelSpec},
    error::AppError,
    manager::{ModelHandle, ModelManager},
    models::{sampling::SamplingParams, LoadedModel},
};

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<Config>,
    pub manager: Arc<ModelManager>,
    pub api_key: Option<Arc<str>>,
    pub started: std::time::Instant,
}

#[derive(Debug, Deserialize)]
pub struct EmbeddingRequest {
    pub input: EmbeddingInput,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub encoding_format: Option<String>,
    #[serde(default)]
    pub dimensions: Option<usize>,
    #[serde(default)]
    pub normalize: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Text(String),
    Texts(Vec<String>),
}

impl EmbeddingInput {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::Text(s) => vec![s],
            Self::Texts(v) => v,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<MessageContent>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct ContentPart {
    #[serde(rename = "type", default)]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
}

impl ChatMessage {
    fn text(&self) -> String {
        match &self.content {
            None => String::new(),
            Some(MessageContent::Text(s)) => s.clone(),
            Some(MessageContent::Parts(parts)) => parts
                .iter()
                .filter(|p| p.kind.is_empty() || p.kind == "text")
                .filter_map(|p| p.text.clone())
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StopInput {
    One(String),
    Many(Vec<String>),
}

impl StopInput {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s],
            Self::Many(v) => v,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopInput>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
}

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    pub prompt: PromptInput,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopInput>,
    #[serde(default)]
    pub stream: bool,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum PromptInput {
    One(String),
    Many(Vec<String>),
}

impl PromptInput {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s],
            Self::Many(v) => v,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct TokenizeRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub text: String,
    #[serde(default)]
    pub add_special_tokens: Option<bool>,
}

pub async fn root() -> Json<Value> {
    Json(json!({
        "name": "candle-serve",
        "version": env!("CARGO_PKG_VERSION"),
        "endpoints": [
            "GET  /health",
            "GET  /v1/models",
            "POST /v1/embeddings",
            "POST /v1/chat/completions",
            "POST /v1/completions",
            "POST /v1/tokenize"
        ]
    }))
}

pub async fn health(State(state): State<AppState>) -> Json<Value> {
    // Touch the manager so eviction timestamps do not depend on /health.
    let _ = &state.manager;
    Json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "device": state.manager.device_label(),
        "uptime_seconds": state.started.elapsed().as_secs(),
        "models_configured": state.config.models.len(),
        "models_loaded": state.manager.loaded_info(),
    }))
}

pub async fn list_models(State(state): State<AppState>) -> Json<Value> {
    let data: Vec<Value> = state
        .config
        .models
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "object": "model",
                "created": 0,
                "owned_by": "candle-serve",
                "type": m.kind.as_str(),
                "loaded": state.manager.is_loaded(&m.id),
            })
        })
        .collect();
    Json(json!({"object": "list", "data": data}))
}

pub async fn embeddings(
    State(state): State<AppState>,
    Json(req): Json<EmbeddingRequest>,
) -> Result<Response, AppError> {
    let spec = state
        .manager
        .resolve_spec(req.model.as_deref(), ModelKind::Embedding)
        .map_err(|e| AppError::bad_request(e.to_string()))?;
    let handle = get_handle(&state, &spec).await?;
    let texts = req.input.into_vec();
    if texts.is_empty() {
        return Err(AppError::bad_request("input must not be empty"));
    }
    if texts.len() > 64 {
        return Err(AppError::bad_request(
            "too many inputs in one request (max 64)",
        ));
    }
    let dimensions = req.dimensions;
    if let Some(dim) = dimensions {
        let max_dim = {
            let guard = handle
                .model
                .lock()
                .map_err(|_| AppError::internal("model lock poisoned"))?;
            match &*guard {
                LoadedModel::Encoder(model) => model.embedding_dim(),
                _ => return Err(AppError::bad_request("model is not an embedding model")),
            }
        };
        if dim == 0 || dim > max_dim {
            return Err(AppError::bad_request(format!(
                "dimensions must be between 1 and {max_dim}"
            )));
        }
    }
    let normalize = req.normalize;
    let base64 = req
        .encoding_format
        .as_deref()
        .map(|f| f.eq_ignore_ascii_case("base64"))
        .unwrap_or(false);
    if let Some(fmt) = req.encoding_format.as_deref() {
        if !fmt.eq_ignore_ascii_case("float") && !fmt.eq_ignore_ascii_case("base64") {
            return Err(AppError::bad_request(
                "encoding_format must be 'float' or 'base64'",
            ));
        }
    }

    let (vectors, prompt_tokens) = tokio::task::spawn_blocking(move || {
        let guard = handle
            .model
            .lock()
            .map_err(|_| anyhow::anyhow!("model lock poisoned"))?;
        match &*guard {
            LoadedModel::Encoder(model) => {
                let result = model.embed(&texts, dimensions, normalize)?;
                Ok((result.vectors, result.prompt_tokens))
            }
            _ => anyhow::bail!("model is not an embedding model"),
        }
    })
    .await
    .map_err(|e| AppError::internal(format!("embedding task failed: {e}")))??;

    let data: Vec<Value> = vectors
        .into_iter()
        .enumerate()
        .map(|(index, vector)| {
            let embedding = if base64 {
                let mut bytes = Vec::with_capacity(vector.len() * 4);
                for v in &vector {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                Value::String(B64.encode(bytes))
            } else {
                json!(vector)
            };
            json!({
                "object": "embedding",
                "index": index,
                "embedding": embedding,
            })
        })
        .collect();

    Ok(Json(json!({
        "object": "list",
        "data": data,
        "model": spec.id,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "total_tokens": prompt_tokens,
        }
    }))
    .into_response())
}

pub async fn chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatRequest>,
) -> Result<Response, AppError> {
    if req.messages.is_empty() {
        return Err(AppError::bad_request("messages must not be empty"));
    }
    let spec = state
        .manager
        .resolve_spec(req.model.as_deref(), ModelKind::Chat)
        .map_err(|e| AppError::bad_request(e.to_string()))?;
    let handle = get_handle(&state, &spec).await?;

    let messages: Vec<(String, String)> = req
        .messages
        .iter()
        .map(|m| (m.role.clone(), m.text()))
        .collect();
    let stops = req
        .stop
        .map(StopInput::into_vec)
        .unwrap_or_default()
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>();

    let defaults = SamplingParams::default();
    let mut params = SamplingParams {
        max_tokens: req
            .max_tokens
            .or(req.max_completion_tokens)
            .or(spec.default_max_tokens)
            .unwrap_or(defaults.max_tokens),
        temperature: req.temperature.unwrap_or(defaults.temperature),
        top_p: req.top_p.unwrap_or(defaults.top_p),
        top_k: req.top_k.unwrap_or(defaults.top_k),
        repetition_penalty: req
            .repetition_penalty
            .unwrap_or(defaults.repetition_penalty),
        seed: req.seed,
    };
    if params.max_tokens == 0 {
        return Err(AppError::bad_request("max_tokens must be greater than 0"));
    }

    let id = completion_id("chatcmpl");
    let created = now_secs();
    let model_name = spec.id.clone();

    if req.stream {
        let include_usage = req
            .stream_options
            .as_ref()
            .map(|o| o.include_usage)
            .unwrap_or(false);
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let model_name_stream = model_name.clone();
        let id_stream = id.clone();

        tokio::task::spawn_blocking(move || {
            let result = (|| -> anyhow::Result<()> {
                let mut guard = handle
                    .model
                    .lock()
                    .map_err(|_| anyhow::anyhow!("model lock poisoned"))?;
                let model = match &mut *guard {
                    LoadedModel::Causal(m) => m,
                    _ => anyhow::bail!("model is not a chat model"),
                };
                let (prompt, prompt_tokens) = prepare_prompt(model, &messages, params.max_tokens)?;
                params.max_tokens = params
                    .max_tokens
                    .min(model.max_seq_len().saturating_sub(prompt.len()).max(1));

                send_chunk(
                    &tx,
                    json!({
                        "id": id_stream,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name_stream,
                        "choices": [{
                            "index": 0,
                            "delta": {"role": "assistant", "content": ""},
                            "finish_reason": null
                        }]
                    }),
                )?;

                let out = model.generate(&prompt, &params, &[], &stops, |delta| {
                    send_chunk(
                        &tx,
                        json!({
                            "id": id_stream,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name_stream,
                            "choices": [{
                                "index": 0,
                                "delta": {"content": delta},
                                "finish_reason": null
                            }]
                        }),
                    )
                })?;

                send_chunk(
                    &tx,
                    json!({
                        "id": id_stream,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name_stream,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": out.finish_reason
                        }]
                    }),
                )?;
                if include_usage {
                    let usage = json!({
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": out.completion_tokens,
                        "total_tokens": prompt_tokens + out.completion_tokens,
                    });
                    send_chunk(
                        &tx,
                        json!({
                            "id": id_stream,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name_stream,
                            "choices": [],
                            "usage": usage,
                        }),
                    )?;
                }
                let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
                Ok(())
            })();

            if let Err(e) = result {
                tracing::warn!(error = %e, "streaming chat failed");
                let _ = send_chunk(
                    &tx,
                    json!({"error": {"message": e.to_string(), "type": "server_error"}}),
                );
                let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
            }
        });

        let stream = ReceiverStream::new(rx);
        return Ok(Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response());
    }

    let (out, prompt_tokens) = tokio::task::spawn_blocking(move || {
        let mut guard = handle
            .model
            .lock()
            .map_err(|_| anyhow::anyhow!("model lock poisoned"))?;
        let model = match &mut *guard {
            LoadedModel::Causal(m) => m,
            _ => anyhow::bail!("model is not a chat model"),
        };
        let (prompt, prompt_tokens) = prepare_prompt(model, &messages, params.max_tokens)?;
        params.max_tokens = params
            .max_tokens
            .min(model.max_seq_len().saturating_sub(prompt.len()).max(1));
        let out = model.generate(&prompt, &params, &[], &stops, |_| Ok(()))?;
        Ok((out, prompt_tokens))
    })
    .await
    .map_err(|e| AppError::internal(format!("inference task failed: {e}")))??;

    Ok(Json(json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": out.text},
            "finish_reason": out.finish_reason,
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": out.completion_tokens,
            "total_tokens": prompt_tokens + out.completion_tokens,
        }
    }))
    .into_response())
}

pub async fn completions(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Result<Response, AppError> {
    if req.stream {
        return Err(AppError::bad_request(
            "streaming is only supported on /v1/chat/completions",
        ));
    }
    let spec = state
        .manager
        .resolve_spec(req.model.as_deref(), ModelKind::Chat)
        .map_err(|e| AppError::bad_request(e.to_string()))?;
    let handle = get_handle(&state, &spec).await?;
    let prompts = req.prompt.into_vec();
    if prompts.is_empty() || prompts.iter().all(|p| p.trim().is_empty()) {
        return Err(AppError::bad_request("prompt must not be empty"));
    }
    let stops = req
        .stop
        .map(StopInput::into_vec)
        .unwrap_or_default()
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>();
    let defaults = SamplingParams::default();
    let params = SamplingParams {
        max_tokens: req.max_tokens.unwrap_or(defaults.max_tokens).max(1),
        temperature: req.temperature.unwrap_or(defaults.temperature),
        top_p: req.top_p.unwrap_or(defaults.top_p),
        top_k: req.top_k.unwrap_or(defaults.top_k),
        repetition_penalty: req
            .repetition_penalty
            .unwrap_or(defaults.repetition_penalty),
        seed: req.seed,
    };
    let id = completion_id("cmpl");
    let created = now_secs();
    let model_name = spec.id.clone();

    let (choices, prompt_tokens, completion_tokens) = tokio::task::spawn_blocking(move || {
        let mut guard = handle
            .model
            .lock()
            .map_err(|_| anyhow::anyhow!("model lock poisoned"))?;
        let model = match &mut *guard {
            LoadedModel::Causal(m) => m,
            _ => anyhow::bail!("model is not a chat model"),
        };
        let mut choices = Vec::with_capacity(prompts.len());
        let mut total_prompt = 0usize;
        let mut total_completion = 0usize;
        for (index, text) in prompts.iter().enumerate() {
            let mut ids = model.encode(text)?;
            let max_seq = model.max_seq_len();
            if ids.len() >= max_seq {
                ids = ids.split_off(ids.len() - (max_seq - 1));
            }
            total_prompt += ids.len();
            let mut p = params.clone();
            p.max_tokens = p.max_tokens.min(max_seq.saturating_sub(ids.len()).max(1));
            let out = model.generate(&ids, &p, &[], &stops, |_| Ok(()))?;
            total_completion += out.completion_tokens;
            choices.push(json!({
                "text": out.text,
                "index": index,
                "logprobs": null,
                "finish_reason": out.finish_reason,
            }));
        }
        Ok((choices, total_prompt, total_completion))
    })
    .await
    .map_err(|e| AppError::internal(format!("inference task failed: {e}")))??;

    Ok(Json(json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model_name,
        "choices": choices,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    }))
    .into_response())
}

pub async fn tokenize(
    State(state): State<AppState>,
    Json(req): Json<TokenizeRequest>,
) -> Result<Response, AppError> {
    let spec = match req.model.as_deref() {
        Some(name) => state
            .config
            .model(name)
            .cloned()
            .ok_or_else(|| AppError::bad_request(format!("unknown model '{name}'")))?,
        None => state
            .manager
            .resolve_spec(None, ModelKind::Chat)
            .map_err(|e| AppError::bad_request(e.to_string()))?,
    };
    let handle = get_handle(&state, &spec).await?;
    let add_special = req.add_special_tokens.unwrap_or(false);
    let text = req.text;
    let (ids, pieces) =
        tokio::task::spawn_blocking(move || -> anyhow::Result<(Vec<u32>, Vec<String>)> {
            let guard = handle
                .model
                .lock()
                .map_err(|_| anyhow::anyhow!("model lock poisoned"))?;
            match &*guard {
                LoadedModel::Causal(m) => {
                    let enc = m
                        .tokenizer()
                        .encode(text.as_str(), add_special)
                        .map_err(|e| anyhow::anyhow!("tokenization failed: {e}"))?;
                    Ok((enc.get_ids().to_vec(), enc.get_tokens().to_vec()))
                }
                LoadedModel::Encoder(m) => m.tokenize(&text, add_special),
            }
        })
        .await
        .map_err(|e| AppError::internal(format!("tokenize task failed: {e}")))??;

    Ok(Json(json!({"model": spec.id, "ids": ids, "tokens": pieces})).into_response())
}

pub async fn auth_mw(
    State(state): State<AppState>,
    req: Request<axum::body::Body>,
    next: Next,
) -> Response {
    if let Some(expected) = &state.api_key {
        let header = req
            .headers()
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok());
        let ok = header
            .map(|h| h.strip_prefix("Bearer ").map(str::trim) == Some(expected.as_ref()))
            .unwrap_or(false);
        if !ok {
            return AppError::Unauthorized(
                "missing or invalid Authorization header (expected: Bearer <api_key>)".to_string(),
            )
            .into_response();
        }
    }
    next.run(req).await
}

async fn get_handle(state: &AppState, spec: &ModelSpec) -> Result<Arc<ModelHandle>, AppError> {
    let manager = state.manager.clone();
    let spec = spec.clone();
    tokio::task::spawn_blocking(move || manager.get(&spec))
        .await
        .map_err(|e| AppError::internal(format!("model load task failed: {e}")))?
        .map_err(AppError::from)
}

fn prepare_prompt(
    model: &crate::models::causal::CausalModel,
    messages: &[(String, String)],
    max_tokens: usize,
) -> anyhow::Result<(Vec<u32>, usize)> {
    let text = model.render_chat(messages)?;
    let mut ids = model.encode(&text)?;
    let max_seq = model.max_seq_len();
    let keep = max_seq.saturating_sub(max_tokens.max(1)).max(1);
    if ids.len() > keep {
        let dropped = ids.len() - keep;
        tracing::warn!(
            dropped,
            kept = keep,
            "chat prompt is longer than the context window; dropping the oldest tokens"
        );
        ids = ids.split_off(dropped);
    }
    let prompt_tokens = ids.len();
    Ok((ids, prompt_tokens))
}

fn send_chunk(tx: &mpsc::Sender<Result<Event, Infallible>>, value: Value) -> anyhow::Result<()> {
    tx.blocking_send(Ok(Event::default().data(value.to_string())))
        .map_err(|_| anyhow::anyhow!("client disconnected"))
}

fn completion_id(prefix: &str) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}{}", now_secs(), n)
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn message_content_parts_are_flattened() {
        let m: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "hello"},
                {"type": "text", "text": "world"}
            ]
        }))
        .unwrap();
        assert_eq!(m.text(), "hello\nworld");
    }

    #[test]
    fn stop_accepts_string_or_array() {
        let one: StopInput = serde_json::from_value(serde_json::json!("\n\n")).unwrap();
        assert_eq!(one.into_vec(), vec!["\n\n"]);
        let many: StopInput = serde_json::from_value(serde_json::json!(["a", "b"])).unwrap();
        assert_eq!(many.into_vec(), vec!["a", "b"]);
    }
}
