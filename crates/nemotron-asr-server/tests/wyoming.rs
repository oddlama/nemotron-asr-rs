//! The Wyoming event format.

use nemotron_asr_server::wyoming::{read_event, write_event};
use serde_json::json;
use tokio::io::BufReader;

#[tokio::test]
async fn events_round_trip() -> anyhow::Result<()> {
    let mut bytes = Vec::new();
    write_event(&mut bytes, "transcript", &json!({ "text": "Hallo" })).await?;
    let event = read_event(&mut BufReader::new(bytes.as_slice()))
        .await?
        .ok_or_else(|| anyhow::anyhow!("no event"))?;
    assert_eq!(event.kind, "transcript");
    assert_eq!(event.data.get("text"), Some(&json!("Hallo")));
    assert_eq!(event.payload, [] as [u8; 0]);
    Ok(())
}

#[tokio::test]
async fn merges_inline_and_separate_data_and_reads_payloads() -> anyhow::Result<()> {
    let data = br#"{"width":2,"channels":1}"#;
    let header = format!(
        r#"{{"type":"audio-chunk","data":{{"rate":16000}},"data_length":{},"payload_length":4}}"#,
        data.len()
    );
    let mut stream = header.into_bytes();
    stream.push(b'\n');
    stream.extend_from_slice(data);
    stream.extend_from_slice(&[1, 2, 3, 4]);
    let mut reader = BufReader::new(stream.as_slice());
    let event = read_event(&mut reader)
        .await?
        .ok_or_else(|| anyhow::anyhow!("no event"))?;
    assert_eq!(event.kind, "audio-chunk");
    assert_eq!(event.data.get("rate"), Some(&json!(16000)));
    assert_eq!(event.data.get("width"), Some(&json!(2)));
    assert_eq!(event.payload, [1, 2, 3, 4]);
    assert!(read_event(&mut reader).await?.is_none());
    Ok(())
}

#[tokio::test]
async fn refuses_oversized_payloads() {
    let stream = b"{\"type\":\"audio-chunk\",\"payload_length\":1000000000}\n";
    assert!(
        read_event(&mut BufReader::new(stream.as_slice()))
            .await
            .is_err()
    );
}
