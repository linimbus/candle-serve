use anyhow::{Context, Result};
use minijinja::{context, Environment, Error as JinjaError, ErrorKind, UndefinedBehavior};
use serde_json::Value;
use std::path::Path;

/// Renders a Hugging Face `chat_template` (Jinja) from tokenizer_config.json.
pub struct ChatTemplate {
    env: Environment<'static>,
    has_template: bool,
    family: String,
    bos: String,
    eos: String,
}

impl ChatTemplate {
    pub fn load(model_dir: &Path, family: &str) -> Result<Self> {
        let cfg_path = model_dir.join("tokenizer_config.json");
        let mut template: Option<String> = None;
        let mut bos = String::new();
        let mut eos = String::new();

        if let Ok(text) = std::fs::read_to_string(&cfg_path) {
            let v: Value = serde_json::from_str(&text)
                .with_context(|| format!("invalid {}", cfg_path.display()))?;
            bos = token_str(&v, "bos_token");
            eos = token_str(&v, "eos_token");
            template = match v.get("chat_template") {
                Some(Value::String(s)) => Some(s.clone()),
                Some(Value::Array(items)) => items
                    .iter()
                    .find(|item| {
                        item.get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("default")
                            == "default"
                    })
                    .or_else(|| items.first())
                    .and_then(|item| item.get("template").and_then(Value::as_str))
                    .map(str::to_string),
                _ => None,
            };
        }

        let mut env = Environment::new();
        env.set_undefined_behavior(UndefinedBehavior::Chainable);
        env.add_function(
            "raise_exception",
            |msg: String| -> std::result::Result<String, JinjaError> {
                Err(JinjaError::new(ErrorKind::InvalidOperation, msg))
            },
        );
        env.add_function("strftime_now", |_fmt: String| -> String {
            let secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            secs.to_string()
        });

        let has_template = if let Some(t) = &template {
            match env.add_template_owned("chat", t.clone()) {
                Ok(()) => true,
                Err(e) => {
                    tracing::warn!(error = %e, "invalid chat_template, using built-in fallback");
                    false
                }
            }
        } else {
            false
        };

        Ok(Self {
            env,
            has_template,
            family: family.to_string(),
            bos,
            eos,
        })
    }

    pub fn render(&self, messages: &[(String, String)]) -> Result<String> {
        if self.has_template {
            let msgs: Vec<Value> = messages
                .iter()
                .map(|(role, content)| serde_json::json!({"role": role, "content": content}))
                .collect();
            let ctx = context! {
                messages => msgs,
                add_generation_prompt => true,
                bos_token => self.bos.as_str(),
                eos_token => self.eos.as_str(),
                tools => Vec::<Value>::new(),
            };
            let out = self.env.get_template("chat").and_then(|t| t.render(&ctx));
            match out {
                Ok(s) => return Ok(s),
                Err(e) => {
                    tracing::warn!(error = %e, "chat template failed, using built-in fallback");
                }
            }
        }
        Ok(self.fallback(messages))
    }

    fn fallback(&self, messages: &[(String, String)]) -> String {
        let default_system = match self.family.as_str() {
            "qwen2" => "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
            "llama" => "You are a helpful AI assistant named SmolLM, trained by Hugging Face.",
            _ => "You are a helpful assistant.",
        };
        let mut out = String::new();
        let mut idx = 0;
        if messages.first().map(|m| m.0.as_str()) != Some("system") {
            out.push_str(&format!("<|im_start|>system\n{default_system}<|im_end|>\n"));
        } else if let Some((_, content)) = messages.first() {
            out.push_str(&format!("<|im_start|>system\n{content}<|im_end|>\n"));
            idx = 1;
        }
        for (role, content) in &messages[idx..] {
            out.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
        }
        out.push_str("<|im_start|>assistant\n");
        out
    }
}

fn token_str(v: &Value, key: &str) -> String {
    match v.get(key) {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Object(o)) => o
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn falls_back_to_chatml() {
        let dir =
            std::env::temp_dir().join(format!("candle-serve-template-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), "{}").unwrap();
        let t = ChatTemplate::load(&dir, "qwen2").unwrap();
        let out = t
            .render(&[("user".to_string(), "hello".to_string())])
            .unwrap();
        assert!(out.contains("<|im_start|>user\nhello<|im_end|>"));
        assert!(out.ends_with("<|im_start|>assistant\n"));
        std::fs::remove_dir_all(dir).ok();
    }
}
