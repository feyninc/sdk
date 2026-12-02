use std::fmt;
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use reqwest::Method;
use reqwest::blocking::{Client as Http, RequestBuilder};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub const DEFAULT_BASE_URL: &str = "https://api.feyn.ai";

/// An API error. `code` is stable; `hint` says what to do about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    pub status: u16,
    pub message: String,
    pub code: Option<String>,
    pub hint: Option<String>,
}

impl ApiError {
    pub fn new(status: u16, message: impl Into<String>, code: &str, hint: Option<&str>) -> Self {
        Self {
            status,
            message: message.into(),
            code: Some(code.to_owned()),
            hint: hint.map(str::to_owned),
        }
    }

    pub fn to_json(&self) -> Value {
        json!({"error": {"status": self.status, "code": self.code, "message": self.message, "hint": self.hint}})
    }

    fn from_response(status: u16, reason: &str, body: &str) -> Self {
        let detail = serde_json::from_str::<Value>(body)
            .ok()
            .and_then(|parsed| parsed.get("error").cloned())
            .unwrap_or_else(|| json!({"message": body.chars().take(500).collect::<String>()}));
        let field = |name: &str| {
            detail
                .get(name)
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        };
        Self {
            status,
            message: field("message").unwrap_or(reason).to_owned(),
            code: field("code").or_else(|| field("type")).map(str::to_owned),
            hint: field("hint").map(str::to_owned),
        }
    }
}

impl fmt::Display for ApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.hint {
            Some(hint) => write!(f, "{} ({hint})", self.message),
            None => f.write_str(&self.message),
        }
    }
}

impl std::error::Error for ApiError {}

/// The `/v1/tune` HTTP API.
pub struct Client {
    http: Http,
    base_url: String,
    api_key: String,
}

impl Client {
    pub fn new(api_key: Option<String>, base_url: Option<String>) -> Result<Self, ApiError> {
        let api_key = api_key.filter(|key| !key.is_empty()).ok_or_else(|| {
            ApiError::new(
                401,
                "No Feyn API key.",
                "missing_api_key",
                Some("Set FEYN_API_KEY or pass --api-key."),
            )
        })?;
        let base_url = base_url
            .filter(|url| !url.is_empty())
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_owned())
            .trim_end_matches('/')
            .to_owned();
        let http = Http::builder()
            .user_agent(concat!("feyn-cli/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(600))
            .build()
            .map_err(|error| ApiError::new(0, error.to_string(), "network_error", None))?;
        Ok(Self {
            http,
            base_url,
            api_key,
        })
    }

    fn send(&self, request: RequestBuilder) -> Result<Value, ApiError> {
        let response = request.send().map_err(|error| {
            ApiError::new(
                0,
                format!("Could not reach {}: {error}", self.base_url),
                "network_error",
                None,
            )
        })?;
        let status = response.status();
        let body = response
            .text()
            .map_err(|error| ApiError::new(0, error.to_string(), "network_error", None))?;
        if status.is_success() {
            return Ok(if body.is_empty() {
                Value::Null
            } else {
                serde_json::from_str(&body).unwrap_or(Value::Null)
            });
        }
        Err(ApiError::from_response(
            status.as_u16(),
            status.canonical_reason().unwrap_or("error"),
            &body,
        ))
    }

    fn request(&self, method: Method, path: &str) -> RequestBuilder {
        self.http
            .request(method, format!("{}{path}", self.base_url))
            .bearer_auth(&self.api_key)
    }

    pub fn get(&self, path: &str, query: &[(&str, String)]) -> Result<Value, ApiError> {
        self.send(self.request(Method::GET, path).query(query))
    }

    pub fn post(
        &self,
        path: &str,
        body: Option<&Value>,
        idempotency_key: Option<&str>,
    ) -> Result<Value, ApiError> {
        let mut request = self.request(Method::POST, path);
        if let Some(body) = body {
            request = request.json(body);
        }
        if let Some(key) = idempotency_key {
            request = request.header("Idempotency-Key", key);
        }
        self.send(request)
    }

    /// Download a checkpoint's files into `dest`, checking each file's SHA-256.
    pub fn download_checkpoint(
        &self,
        run_id: &str,
        checkpoint_id: &str,
        dest: &Path,
    ) -> Result<Vec<PathBuf>, ApiError> {
        let links = self.post(
            &format!("/v1/tune/runs/{run_id}/checkpoints/{checkpoint_id}/download"),
            None,
            None,
        )?;
        let files = links
            .get("files")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        std::fs::create_dir_all(dest).map_err(|error| io_error(&error))?;
        files
            .iter()
            .map(|file| self.download_file(file, dest))
            .collect()
    }

    fn download_file(&self, file: &Value, dest: &Path) -> Result<PathBuf, ApiError> {
        let text = |name: &str| file.get(name).and_then(Value::as_str).unwrap_or_default();
        let name = Path::new(text("name")).file_name().ok_or_else(|| {
            ApiError::new(502, "checkpoint file has no name", "bad_checkpoint", None)
        })?;
        let path = dest.join(name);
        let mut response = self.http.get(text("url")).send().map_err(|error| {
            ApiError::new(
                0,
                format!("Could not download {}: {error}", name.display()),
                "network_error",
                None,
            )
        })?;
        if !response.status().is_success() {
            let status = response.status().as_u16();
            return Err(ApiError::new(
                status,
                format!("Could not download {}", name.display()),
                "download_failed",
                Some("The link may have expired. Retry the download."),
            ));
        }
        let mut writer = HashingWriter {
            file: File::create(&path).map_err(|error| io_error(&error))?,
            hasher: Sha256::new(),
        };
        let copied = io::copy(&mut response, &mut writer);
        let digest = format!("{:x}", writer.hasher.finalize());
        if copied.is_err() || digest != text("sha256") {
            let _ = std::fs::remove_file(&path);
            return Err(ApiError::new(
                502,
                format!("{} failed its checksum", name.display()),
                "checksum_mismatch",
                Some("Retry the download."),
            ));
        }
        Ok(path)
    }
}

fn io_error(error: &io::Error) -> ApiError {
    ApiError::new(0, error.to_string(), "io_error", None)
}

struct HashingWriter {
    file: File,
    hasher: Sha256,
}

impl Write for HashingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let written = self.file.write(buf)?;
        self.hasher.update(&buf[..written]);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}
