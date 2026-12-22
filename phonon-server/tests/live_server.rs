//! Live GPU integration smoke test for phonon-server (/health, /v1/models, /v1/chat/completions JSON + SSE).
//!
//! Run serially on RTX 5080 (with no other GPU server running):
//!   cargo test --release -p phonon-server --test live_server -- --ignored --nocapture

use std::path::Path;

use phonon_engine::engine::{Engine, EngineOpts};
use phonon_engine::loader::KvMode;
use phonon_engine::tokenizer::Tok;
use phonon_server::{AppState, build_router};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

async fn http_request(addr: std::net::SocketAddr, req: &str) -> String {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    stream.write_all(req.as_bytes()).await.expect("write");
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.expect("read");
    String::from_utf8_lossy(&buf).into_owned()
}

#[tokio::test]
#[ignore = "loads real pack on RTX 5080 and exercises HTTP JSON + SSE endpoints"]
async fn live_server_health_models_json_and_sse() {
    let pack =
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/packs/qwen4-35b-a3b-nvfp4.phonon");
    let tok_dir = &Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../models/source/nvfp4-official/tokenizer-compat");

    let tok = Tok::load(tok_dir).expect("load tok");
    let engine = Engine::load(
        pack,
        Some(tok_dir),
        EngineOpts {
            kv_mode: KvMode::Nvfp4,
            max_seq_len: 8192,
            ..Default::default()
        },
    )
    .expect("load engine");

    let state = AppState::new(engine, tok, "qwen4-35b-a3b-nvfp4");
    let app = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().unwrap();

    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // 1. GET /health
    let r_health = http_request(
        addr,
        &format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
    )
    .await;
    assert!(
        r_health.starts_with("HTTP/1.1 200 OK"),
        "health failed: {r_health}"
    );
    assert!(r_health.contains("\"status\":\"ok\""));
    assert!(r_health.contains("\"context\":8192"));
    println!("GET /health -> OK");

    // 2. GET /v1/models
    let r_models = http_request(
        addr,
        &format!("GET /v1/models HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
    )
    .await;
    assert!(
        r_models.starts_with("HTTP/1.1 200 OK"),
        "models failed: {r_models}"
    );
    assert!(r_models.contains("\"id\":\"qwen4-35b-a3b-nvfp4\""));
    println!("GET /v1/models -> OK");

    // 3. POST /v1/chat/completions (non-streaming JSON)
    let body_json = r#"{"model":"qwen4-35b-a3b-nvfp4","messages":[{"role":"user","content":"Explain in one sentence what a phonon is."}],"max_tokens":32,"temperature":0.0,"stream":false}"#;
    let r_json = http_request(
        addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body_json.len(),
            body_json
        ),
    )
    .await;
    assert!(
        r_json.starts_with("HTTP/1.1 200 OK"),
        "json completion failed: {r_json}"
    );
    let json_body = r_json.split("\r\n\r\n").nth(1).unwrap();
    let v: serde_json::Value = serde_json::from_str(json_body).expect("valid json");
    let content = v["choices"][0]["message"]["content"].as_str().unwrap_or("");
    assert!(!content.trim().is_empty(), "empty completion content");
    assert!(v["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0);
    println!("POST /v1/chat/completions (JSON) -> OK: {:?}", content);

    // 4. POST /v1/chat/completions (SSE streaming)
    let body_sse = r#"{"model":"qwen4-35b-a3b-nvfp4","messages":[{"role":"user","content":"What is the capital of France? Answer in one short sentence."}],"max_tokens":24,"temperature":0.0,"stream":true}"#;
    let r_sse = http_request(
        addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body_sse.len(),
            body_sse
        ),
    )
    .await;
    assert!(r_sse.starts_with("HTTP/1.1 200 OK"), "sse failed: {r_sse}");
    assert!(
        r_sse.to_lowercase().contains("text/event-stream"),
        "missing SSE header: {r_sse}"
    );
    assert!(r_sse.contains("data: [DONE]"), "missing [DONE] sentinel");
    let mut assembled = String::new();
    let mut chunk_count = 0usize;
    for line in r_sse.lines() {
        if let Some(rest) = line.strip_prefix("data: ") {
            if rest == "[DONE]" {
                continue;
            }
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(rest)
                && let Some(c) = val["choices"][0]["delta"]["content"].as_str()
            {
                assembled.push_str(c);
                chunk_count += 1;
            }
        }
    }
    assert!(
        chunk_count >= 3,
        "expected multiple streamed chunks, got {chunk_count}"
    );
    assert!(!assembled.trim().is_empty(), "empty streamed content");
    println!(
        "POST /v1/chat/completions (SSE, {chunk_count} chunks) -> OK: {:?}",
        assembled
    );

    server_handle.abort();
}
