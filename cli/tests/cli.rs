use mockito::{Matcher, Server, ServerGuard};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const ADAPTER: &[u8] = b"adapter weights";

struct Output {
    code: i32,
    out: String,
    err: String,
}

fn feyn(server: &ServerGuard, args: &[&str]) -> Output {
    let url = server.url();
    let mut command_line = vec!["feyn", "--api-key", "fn_test", "--base-url", url.as_str()];
    command_line.extend_from_slice(args);
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = feyn_cli::run(command_line, &mut out, &mut err);
    Output {
        code,
        out: String::from_utf8(out).unwrap(),
        err: String::from_utf8(err).unwrap(),
    }
}

fn run(id: &str) -> Value {
    json!({"id": id, "base_model": "Qwen/Qwen3.5-9B", "status": "stopped", "spend_usd": 1861.5, "created_at": 1_796_154_720.0, "project": "default"})
}

fn checkpoint(server: &ServerGuard, adapter: &[u8]) -> (Value, Value) {
    let listed = json!({"id": "sampler_weights/final", "run_id": "run_1", "kind": "adapter", "status": "ready", "size_bytes": 116_400_000, "created_at": 1_796_154_720.0});
    let links = json!({"files": [{
        "name": "adapter_model.safetensors",
        "size_bytes": adapter.len(),
        "sha256": format!("{:x}", Sha256::digest(ADAPTER)),
        "url": format!("{}/r2/adapter_model.safetensors?X-Amz-Signature=x", server.url()),
    }]});
    (listed, links)
}

#[test]
fn models_ls_prints_a_table_and_json() {
    let mut server = Server::new();
    let models = json!({"models": [{"name": "Qwen/Qwen3.5-9B", "max_length": 32768, "usd_per_million_tokens": {"train": 1.29, "prompt": 0.43, "cached_prompt": 0.11, "sample": 1.07}}]});
    server
        .mock("GET", "/v1/tune/models")
        .match_header("authorization", "Bearer fn_test")
        .match_header("user-agent", Matcher::Regex("^feyn-cli/".into()))
        .with_body(models.to_string())
        .expect(2)
        .create();
    let shown = feyn(&server, &["tune", "models", "ls"]);
    assert_eq!(shown.code, 0, "{}", shown.err);
    let lines: Vec<&str> = shown.out.lines().collect();
    assert_eq!(
        lines[0],
        "MODEL            CONTEXT  TRAIN $/1M  PROMPT $/1M  CACHED $/1M  SAMPLE $/1M"
    );
    assert_eq!(
        lines[1],
        "Qwen/Qwen3.5-9B  32768    1.29        0.43         0.11         1.07"
    );
    let json: Value =
        serde_json::from_str(&feyn(&server, &["tune", "models", "ls", "--json"]).out).unwrap();
    assert_eq!(json, models["models"]);
}

#[test]
fn runs_ls_formats_spend_and_time_and_pages() {
    let mut server = Server::new();
    server
        .mock("GET", "/v1/tune/runs")
        .match_query(Matcher::AllOf(vec![
            Matcher::UrlEncoded("limit".into(), "20".into()),
            Matcher::UrlEncoded("project".into(), "evals".into()),
        ]))
        .with_body(json!({"runs": [run("run_1")], "next_cursor": "c_2"}).to_string())
        .create();
    let shown = feyn(&server, &["tune", "runs", "ls", "--project", "evals"]);
    assert_eq!(
        shown.out,
        "ID     MODEL            STATUS   SPEND      CREATED\n\
         run_1  Qwen/Qwen3.5-9B  stopped  $1,861.50  2026-12-01 19:52\n\n\
         More: feyn tune runs ls --cursor c_2\n"
    );
}

#[test]
fn runs_create_sends_the_project_and_an_idempotency_key() {
    let mut server = Server::new();
    let created = server
        .mock("POST", "/v1/tune/runs")
        .match_header("idempotency-key", "retry-1")
        .match_body(Matcher::Json(
            json!({"base_model": "Qwen/Qwen3.5-9B", "lora_rank": 16, "project": "evals"}),
        ))
        .with_body(run("run_1").to_string())
        .create();
    let shown = feyn(
        &server,
        &[
            "tune",
            "runs",
            "create",
            "Qwen/Qwen3.5-9B",
            "--rank",
            "16",
            "--project",
            "evals",
            "--idempotency-key",
            "retry-1",
        ],
    );
    created.assert();
    assert_eq!(shown.code, 0, "{}", shown.err);
    assert!(shown.out.contains("id          run_1\n"), "{}", shown.out);
}

#[test]
fn runs_metrics_pages_and_filters_by_event() {
    let mut server = Server::new();
    server
        .mock("GET", "/v1/tune/runs/run_1/metrics")
        .match_query(Matcher::UrlEncoded("after".into(), "0".into()))
        .with_body(json!({"items": [{"seq": 1, "event": "train", "loss": 2.0}, {"seq": 2, "event": "eval", "loss": 1.5}], "next": 2}).to_string())
        .create();
    server
        .mock("GET", "/v1/tune/runs/run_1/metrics")
        .match_query(Matcher::UrlEncoded("after".into(), "2".into()))
        .with_body(
            json!({"items": [{"seq": 3, "event": "eval", "loss": 1.2}], "next": null}).to_string(),
        )
        .create();
    let shown = feyn(
        &server,
        &["tune", "runs", "metrics", "run_1", "--event", "eval"],
    );
    assert_eq!(
        shown.out,
        "SEQ  EVENT  DATA\n2    eval   {\"loss\":1.5}\n3    eval   {\"loss\":1.2}\n"
    );
}

#[test]
fn checkpoints_ls_and_download() {
    let mut server = Server::new();
    let (saved, links) = checkpoint(&server, ADAPTER);
    server
        .mock("GET", "/v1/tune/runs/run_1/checkpoints")
        .with_body(json!({"checkpoints": [saved]}).to_string())
        .create();
    server
        .mock(
            "POST",
            "/v1/tune/runs/run_1/checkpoints/sampler_weights/final/download",
        )
        .with_body(links.to_string())
        .create();
    server
        .mock("GET", "/r2/adapter_model.safetensors")
        .match_query(Matcher::Any)
        .match_header("authorization", Matcher::Missing)
        .with_body(ADAPTER)
        .create();
    let shown = feyn(&server, &["tune", "checkpoints", "ls", "--run", "run_1"]);
    let table: Vec<&str> = shown.out.lines().collect();
    assert_eq!(
        table[0],
        "ID                     RUN    KIND     STATUS  SIZE      SAVED"
    );
    assert_eq!(
        table[1],
        "sampler_weights/final  run_1  adapter  ready   116.4 MB  2026-12-01 19:52"
    );

    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().to_str().unwrap();
    let shown = feyn(
        &server,
        &[
            "tune",
            "checkpoints",
            "download",
            "run_1",
            "sampler_weights/final",
            "-o",
            dest,
        ],
    );
    assert_eq!(shown.code, 0, "{}", shown.err);
    assert_eq!(
        std::fs::read(dir.path().join("adapter_model.safetensors")).unwrap(),
        ADAPTER
    );
}

#[test]
fn download_rejects_a_bad_checksum() {
    let mut server = Server::new();
    let (_, links) = checkpoint(&server, ADAPTER);
    server
        .mock(
            "POST",
            "/v1/tune/runs/run_1/checkpoints/sampler_weights/final/download",
        )
        .with_body(links.to_string())
        .create();
    server
        .mock("GET", "/r2/adapter_model.safetensors")
        .match_query(Matcher::Any)
        .with_body("tampered")
        .create();
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().to_str().unwrap();
    let shown = feyn(
        &server,
        &[
            "tune",
            "checkpoints",
            "download",
            "run_1",
            "sampler_weights/final",
            "-o",
            dest,
        ],
    );
    assert_eq!(shown.code, 1);
    assert_eq!(
        shown.err,
        "error: adapter_model.safetensors failed its checksum (Retry the download.)\n"
    );
    assert!(!dir.path().join("adapter_model.safetensors").exists());
}

#[test]
fn api_errors_go_to_stderr_or_json() {
    let mut server = Server::new();
    server
        .mock("GET", "/v1/tune/runs/run_404")
        .with_status(404)
        .with_body(json!({"error": {"message": "run not found", "code": "not_found"}}).to_string())
        .create();
    server
        .mock("GET", "/v1/tune/runs")
        .match_query(Matcher::Any)
        .with_status(401)
        .with_body(
            json!({"error": {"message": "bad key", "type": "invalid_api_key", "hint": "check it"}})
                .to_string(),
        )
        .create();
    let shown = feyn(&server, &["tune", "runs", "get", "run_404"]);
    assert_eq!(
        (shown.code, shown.err.as_str()),
        (1, "error: run not found\n")
    );
    let shown = feyn(&server, &["tune", "runs", "ls", "--json"]);
    assert_eq!(shown.code, 1);
    let error: Value = serde_json::from_str(&shown.out).unwrap();
    assert_eq!(
        error,
        json!({"error": {"status": 401, "code": "invalid_api_key", "message": "bad key", "hint": "check it"}})
    );
}

#[test]
fn usage_errors_exit_2_and_help_exits_0() {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    assert_eq!(
        feyn_cli::run(["feyn", "tune", "jobs"], &mut out, &mut err),
        2
    );
    assert!(
        String::from_utf8(err)
            .unwrap()
            .contains("unrecognized subcommand 'jobs'")
    );
    let (mut out, mut err) = (Vec::new(), Vec::new());
    assert_eq!(
        feyn_cli::run(["feyn", "tune", "runs", "--help"], &mut out, &mut err),
        0
    );
    assert!(
        String::from_utf8(out)
            .unwrap()
            .contains("Create, inspect and stop runs")
    );
}
