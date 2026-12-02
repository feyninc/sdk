//! The `feyn` command line.

pub mod api;
pub mod output;

use std::ffi::OsString;
use std::io::Write;
use std::path::PathBuf;

use clap::{Args, CommandFactory, Parser, Subcommand};
use clap_complete::Shell;
use serde_json::{Value, json};

use api::{ApiError, Client};
use output::{cell, details, size, table, time, usd};

#[derive(Parser)]
#[command(
    name = "feyn",
    version,
    about = "Feyn command line.",
    propagate_version = true
)]
struct Cli {
    #[command(flatten)]
    global: Global,
    #[command(subcommand)]
    command: Command,
}

#[derive(Args)]
struct Global {
    /// Print the raw API response as JSON.
    #[arg(long, global = true)]
    json: bool,
    /// API key.
    #[arg(long, global = true, env = "FEYN_API_KEY", hide_env_values = true)]
    api_key: Option<String>,
    /// API URL.
    #[arg(long, global = true, env = "FEYN_BASE_URL", default_value = api::DEFAULT_BASE_URL)]
    base_url: String,
}

#[derive(Subcommand)]
enum Command {
    /// Train LoRA adapters.
    #[command(subcommand)]
    Tune(Tune),
    /// Print a shell completion script, e.g. `feyn completions zsh > ~/.zfunc/_feyn`.
    Completions { shell: Shell },
}

#[derive(Subcommand)]
enum Tune {
    /// Models you can train.
    #[command(subcommand)]
    Models(Models),
    /// Price a job before you run it.
    Estimate(Estimate),
    /// Create, inspect and stop runs.
    #[command(subcommand)]
    Runs(Runs),
    /// List and download saved weights.
    #[command(subcommand)]
    Checkpoints(Checkpoints),
}

#[derive(Subcommand)]
enum Models {
    /// List models and prices.
    Ls,
}

#[derive(Args)]
struct Estimate {
    /// Base model, e.g. Qwen/Qwen3.5-9B.
    model: String,
    #[arg(long)]
    train_tokens: Option<u64>,
    #[arg(long)]
    prompt_tokens: Option<u64>,
    #[arg(long)]
    sample_tokens: Option<u64>,
    #[arg(long)]
    max_train_seconds: Option<f64>,
}

#[derive(Subcommand)]
enum Runs {
    /// List your runs, newest first.
    Ls {
        #[arg(long, default_value_t = 20)]
        limit: u32,
        #[arg(long)]
        cursor: Option<String>,
        /// Only runs in this project.
        #[arg(long)]
        project: Option<String>,
    },
    /// Show one run.
    Get { run_id: String },
    /// Create a run.
    Create(Create),
    /// Stop a run.
    Stop { run_id: String },
    /// Show a run's metric events.
    Metrics {
        run_id: String,
        /// Only events after this seq.
        #[arg(long, default_value_t = 0)]
        after: u64,
        /// Only events of this type, e.g. eval.
        #[arg(long)]
        event: Option<String>,
    },
}

#[derive(Args)]
struct Create {
    /// Base model, e.g. Qwen/Qwen3.5-9B.
    model: String,
    #[arg(long, default_value_t = 32)]
    rank: u32,
    /// Project the run belongs to [default: default].
    #[arg(long)]
    project: Option<String>,
    /// Stop the run when spend reaches this many USD.
    #[arg(long)]
    budget: Option<f64>,
    /// Stop after this many seconds without calls.
    #[arg(long)]
    idle_timeout: Option<u64>,
    /// Stop at this age in seconds.
    #[arg(long)]
    max_lifetime: Option<u64>,
    /// Reuse to make retries safe.
    #[arg(long)]
    idempotency_key: Option<String>,
}

#[derive(Subcommand)]
enum Checkpoints {
    /// List a run's or a project's checkpoints.
    Ls {
        /// Only this run's checkpoints.
        #[arg(long)]
        run: Option<String>,
        /// Checkpoints in this project [default: default].
        #[arg(long, conflicts_with = "run")]
        project: Option<String>,
    },
    /// Download a checkpoint's files.
    Download {
        run_id: String,
        /// E.g. `sampler_weights/final`.
        checkpoint_id: String,
        /// Directory to save into.
        #[arg(short, long, default_value = ".")]
        output: PathBuf,
    },
}

/// What a command printed: the raw value for `--json`, and the text for people.
struct Shown {
    text: String,
    data: Value,
}

/// Runs the CLI and returns its exit code: 0 on success, 1 for API errors, 2 for usage errors.
pub fn run<I, T>(args: I, out: &mut dyn Write, err: &mut dyn Write) -> i32
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(error) => {
            let rendered = error.render().to_string();
            let _ = if error.use_stderr() {
                write!(err, "{rendered}")
            } else {
                write!(out, "{rendered}")
            };
            return error.exit_code();
        }
    };
    let tune = match cli.command {
        Command::Tune(tune) => tune,
        Command::Completions { shell } => {
            clap_complete::generate(shell, &mut Cli::command(), "feyn", out);
            return 0;
        }
    };
    let result = Client::new(cli.global.api_key, Some(cli.global.base_url))
        .and_then(|client| tune_command(&client, tune));
    let written = match result {
        Ok(shown) if cli.global.json => writeln!(out, "{}", pretty(&shown.data)),
        Ok(shown) => writeln!(out, "{}", shown.text),
        Err(error) => {
            let _ = if cli.global.json {
                writeln!(out, "{}", pretty(&error.to_json()))
            } else {
                writeln!(err, "error: {error}")
            };
            return 1;
        }
    };
    i32::from(written.is_err())
}

fn pretty(value: &Value) -> String {
    serde_json::to_string_pretty(value).unwrap_or_default()
}

fn items<'a>(value: &'a Value, key: &str) -> &'a [Value] {
    value
        .get(key)
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

fn field<'a>(value: &'a Value, key: &str) -> &'a Value {
    value.get(key).unwrap_or(&Value::Null)
}

fn tune_command(client: &Client, command: Tune) -> Result<Shown, ApiError> {
    match command {
        Tune::Models(Models::Ls) => {
            let models = client.get("/v1/tune/models", &[])?["models"].take();
            let rate = |model: &Value, name: &str| {
                cell(field(field(model, "usd_per_million_tokens"), name))
            };
            let rows: Vec<Vec<String>> = models
                .as_array()
                .map_or(&[][..], Vec::as_slice)
                .iter()
                .map(|model| {
                    vec![
                        cell(field(model, "name")),
                        cell(field(model, "max_length")),
                        rate(model, "train"),
                        rate(model, "prompt"),
                        rate(model, "cached_prompt"),
                        rate(model, "sample"),
                    ]
                })
                .collect();
            let headers = [
                "MODEL",
                "CONTEXT",
                "TRAIN $/1M",
                "PROMPT $/1M",
                "CACHED $/1M",
                "SAMPLE $/1M",
            ];
            Ok(Shown {
                text: table(&headers, &rows),
                data: models,
            })
        }
        Tune::Estimate(spec) => {
            let mut body = json!({"base_model": spec.model});
            for (name, value) in [
                ("train_tokens", spec.train_tokens.map(Value::from)),
                ("prompt_tokens", spec.prompt_tokens.map(Value::from)),
                ("sample_tokens", spec.sample_tokens.map(Value::from)),
                ("max_train_seconds", spec.max_train_seconds.map(Value::from)),
            ] {
                if let Some(value) = value {
                    body[name] = value;
                }
            }
            let data = client.post("/v1/tune/estimate", Some(&body), None)?;
            Ok(Shown {
                text: details(&data, &["model"]),
                data,
            })
        }
        Tune::Runs(runs) => runs_command(client, runs),
        Tune::Checkpoints(checkpoints) => checkpoints_command(client, checkpoints),
    }
}

#[allow(clippy::too_many_lines)]
fn runs_command(client: &Client, command: Runs) -> Result<Shown, ApiError> {
    match command {
        Runs::Ls {
            limit,
            cursor,
            project,
        } => {
            let mut query = vec![("limit", limit.to_string())];
            query.extend(cursor.map(|cursor| ("cursor", cursor)));
            query.extend(project.map(|project| ("project", project)));
            let page = client.get("/v1/tune/runs", &query)?;
            let rows: Vec<Vec<String>> = items(&page, "runs")
                .iter()
                .map(|run| {
                    vec![
                        cell(field(run, "id")),
                        cell(field(run, "base_model")),
                        cell(field(run, "status")),
                        usd(field(run, "spend_usd")),
                        time(field(run, "created_at")),
                    ]
                })
                .collect();
            let mut text = table(&["ID", "MODEL", "STATUS", "SPEND", "CREATED"], &rows);
            if let Some(next) = page.get("next_cursor").and_then(Value::as_str) {
                text = format!("{text}\n\nMore: feyn tune runs ls --cursor {next}");
            }
            Ok(Shown { text, data: page })
        }
        Runs::Get { run_id } => {
            let data = client.get(&format!("/v1/tune/runs/{run_id}"), &[])?;
            Ok(Shown {
                text: details(&data, &[]),
                data,
            })
        }
        Runs::Create(create) => {
            let mut body = json!({"base_model": create.model, "lora_rank": create.rank});
            for (name, value) in [
                ("project", create.project.map(Value::from)),
                ("budget_usd", create.budget.map(Value::from)),
                ("idle_timeout_s", create.idle_timeout.map(Value::from)),
                ("max_lifetime_s", create.max_lifetime.map(Value::from)),
            ] {
                if let Some(value) = value {
                    body[name] = value;
                }
            }
            let key = create
                .idempotency_key
                .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
            let data = client.post("/v1/tune/runs", Some(&body), Some(&key))?;
            Ok(Shown {
                text: details(&data, &[]),
                data,
            })
        }
        Runs::Stop { run_id } => {
            let data = client.post(&format!("/v1/tune/runs/{run_id}/stop"), None, None)?;
            let text = format!(
                "{}  {}",
                cell(field(&data, "id")),
                cell(field(&data, "status"))
            );
            Ok(Shown { text, data })
        }
        Runs::Metrics {
            run_id,
            after,
            event,
        } => {
            let mut events = Vec::new();
            let mut after = after;
            loop {
                let page = client.get(
                    &format!("/v1/tune/runs/{run_id}/metrics"),
                    &[("after", after.to_string()), ("limit", "500".to_owned())],
                )?;
                events.extend(items(&page, "items").iter().cloned());
                match page.get("next").and_then(Value::as_u64) {
                    Some(next) if next > 0 => after = next,
                    _ => break,
                }
            }
            if let Some(event) = event {
                events.retain(|item| field(item, "event").as_str() == Some(event.as_str()));
            }
            let rows: Vec<Vec<String>> = events
                .iter()
                .map(|item| {
                    let mut rest = item.as_object().cloned().unwrap_or_default();
                    rest.remove("seq");
                    rest.remove("event");
                    vec![
                        cell(field(item, "seq")),
                        cell(field(item, "event")),
                        Value::Object(rest).to_string(),
                    ]
                })
                .collect();
            Ok(Shown {
                text: table(&["SEQ", "EVENT", "DATA"], &rows),
                data: Value::Array(events),
            })
        }
    }
}

fn checkpoints_command(client: &Client, command: Checkpoints) -> Result<Shown, ApiError> {
    match command {
        Checkpoints::Ls { run, project } => {
            let page = match (run, project) {
                (Some(run), _) => client.get(&format!("/v1/tune/runs/{run}/checkpoints"), &[])?,
                (None, project) => {
                    let query: Vec<(&str, String)> = project
                        .map(|project| ("project", project))
                        .into_iter()
                        .collect();
                    client.get("/v1/tune/checkpoints", &query)?
                }
            };
            let rows: Vec<Vec<String>> = items(&page, "checkpoints")
                .iter()
                .map(|checkpoint| {
                    vec![
                        cell(field(checkpoint, "id")),
                        cell(field(checkpoint, "run_id")),
                        cell(field(checkpoint, "kind")),
                        cell(field(checkpoint, "status")),
                        size(field(checkpoint, "size_bytes")),
                        time(field(checkpoint, "created_at")),
                    ]
                })
                .collect();
            let text = table(&["ID", "RUN", "KIND", "STATUS", "SIZE", "SAVED"], &rows);
            Ok(Shown {
                text,
                data: field(&page, "checkpoints").clone(),
            })
        }
        Checkpoints::Download {
            run_id,
            checkpoint_id,
            output,
        } => {
            let paths = client.download_checkpoint(&run_id, &checkpoint_id, &output)?;
            let text = paths
                .iter()
                .map(|path| format!("saved {}", path.display()))
                .collect::<Vec<_>>()
                .join("\n");
            let data = paths
                .iter()
                .map(|path| Value::from(path.display().to_string()))
                .collect();
            Ok(Shown {
                text,
                data: Value::Array(data),
            })
        }
    }
}
