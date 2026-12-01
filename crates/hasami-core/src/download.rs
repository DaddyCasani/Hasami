//! Robust download of model files.
//!
//! Guarantees:
//!
//! - **There is never a half-written model**: the bytes are written to `<file>.part`, the
//!   SHA-256 of the complete file is verified and only then is it atomically renamed to the final name.
//!   A `.part` is not an installed model (nobody looks for it as such).
//! - **Resuming**: if a `.part` from a previous attempt is left and the server supports `Range`,
//!   the download continues from the last byte. It only resumes when there is a real SHA-256 to
//!   validate the result against; with a placeholder it starts from zero.
//! - **Timeouts and retries**: connect and read timeouts, and up to
//!   [`DownloadPolicy::max_attempts`] attempts with exponential backoff on network errors,
//!   `408`, `429` and `5xx`. Other HTTP errors (`404`...) are not retried.
//! - **Integrity**: a real SHA-256 that does not match deletes the `.part` and returns an error (it
//!   is never installed). With a placeholder the computed hash is returned so it can be pinned.

use std::{
    ffi::OsString,
    path::{Path, PathBuf},
    time::Duration,
};

use reqwest::{StatusCode, header};
use tokio::io::AsyncWriteExt;

use crate::{
    error::{HasamiError, Result},
    models::{DownloadProgress, ModelEntry, sha256_file},
};

/// Suffix of in-progress download files.
pub const PART_SUFFIX: &str = ".part";

/// Timeouts and retry policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadPolicy {
    /// Total attempts (the first one included).
    pub max_attempts: u32,
    /// Wait before the first retry; it doubles on each one (1 s, 2 s...).
    pub base_delay: Duration,
    pub connect_timeout: Duration,
    /// Maximum time without receiving data.
    pub read_timeout: Duration,
}

impl Default for DownloadPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            base_delay: Duration::from_secs(1),
            connect_timeout: Duration::from_secs(30),
            read_timeout: Duration::from_secs(60),
        }
    }
}

impl DownloadPolicy {
    /// HTTP client with the timeouts of this policy.
    pub fn client(&self) -> reqwest::Client {
        reqwest::Client::builder()
            .user_agent(concat!("hasami/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(self.connect_timeout)
            .read_timeout(self.read_timeout)
            .build()
            .unwrap_or_default()
    }
}

/// Path of the temporary file of `dest` (`model.onnx` -> `model.onnx.part`).
pub fn part_path(dest: &Path) -> PathBuf {
    let mut name: OsString = dest.as_os_str().to_owned();
    name.push(PART_SUFFIX);
    PathBuf::from(name)
}

/// Already downloaded bytes that can be reused.
///
/// 0 if there is no `.part`, or if it is larger than the expected size (it cannot be a prefix).
pub fn resume_offset(part: &Path, expected_size: Option<u64>) -> u64 {
    let Ok(meta) = std::fs::metadata(part) else {
        return 0;
    };
    if !meta.is_file() || expected_size.is_some_and(|expected| meta.len() > expected) {
        return 0;
    }
    meta.len()
}

/// Wait before retry number `retry` (1 = first retry): `base * 2^(retry-1)`.
pub fn backoff_delay(base: Duration, retry: u32) -> Duration {
    base.saturating_mul(1u32 << retry.saturating_sub(1).min(16))
}

/// First byte of a `Content-Range: bytes 100-199/200`.
fn content_range_start(value: &str) -> Option<u64> {
    value
        .trim()
        .strip_prefix("bytes ")?
        .split(['-', '/'])
        .next()?
        .trim()
        .parse()
        .ok()
}

/// Verifies the complete `.part` and promotes it to the final name with an atomic `rename`.
///
/// - Real SHA-256 that does not match: deletes the `.part`, leaves `dest` alone and returns
///   [`HasamiError::ChecksumMismatch`].
/// - `expected = None` (placeholder): promotes it anyway and returns the computed hash.
pub async fn finalize(
    id: &str,
    part: &Path,
    dest: &Path,
    expected: Option<&str>,
) -> Result<String> {
    let actual = sha256_file(part).await?;
    if let Some(expected) = expected
        && actual != expected
    {
        let _ = tokio::fs::remove_file(part).await;
        return Err(HasamiError::ChecksumMismatch {
            id: id.to_owned(),
            expected: expected.to_owned(),
            actual,
        });
    }
    tokio::fs::rename(part, dest)
        .await
        .map_err(|e| HasamiError::io(dest, e))?;
    Ok(actual)
}

/// Result of an attempt: retryable (network down, 5xx...) or final.
enum Failure {
    Retry(HasamiError),
    Fatal(HasamiError),
}

fn is_retryable_status(status: StatusCode) -> bool {
    status.is_server_error()
        || status == StatusCode::TOO_MANY_REQUESTS
        || status == StatusCode::REQUEST_TIMEOUT
}

/// Progress notifier with the usual throttling (~256 KiB).
struct Progress<'a> {
    id: &'a str,
    total: Option<u64>,
    last_notified: u64,
    last_decile: u8,
    notify: &'a (dyn Fn(&DownloadProgress) + Send + Sync),
}

impl Progress<'_> {
    fn update(&mut self, downloaded: u64, finished: bool) {
        if !finished && downloaded - self.last_notified < 256 * 1024 {
            return;
        }
        self.last_notified = downloaded;
        let progress = DownloadProgress {
            id: self.id.to_owned(),
            downloaded,
            total: self.total,
            finished,
        };
        if let Some(pct) = progress.percent()
            && pct / 10 > self.last_decile
        {
            self.last_decile = pct / 10;
            tracing::info!(model = %self.id, percent = pct, "downloading");
        }
        (self.notify)(&progress);
    }
}

/// One download attempt into `part` (resuming if applicable).
async fn attempt(
    client: &reqwest::Client,
    entry: &ModelEntry,
    part: &Path,
    notify: &(dyn Fn(&DownloadProgress) + Send + Sync),
) -> std::result::Result<(), Failure> {
    let download = |source| HasamiError::Download {
        id: entry.id.clone(),
        source,
    };

    // Without a real hash a resumed file cannot be validated: start from zero.
    let mut offset = if entry.has_verified_sha256() {
        resume_offset(part, entry.size_bytes)
    } else {
        0
    };
    if offset > 0 && Some(offset) == entry.size_bytes {
        // It is already complete (the process died right before the rename): it only needs verifying.
        return Ok(());
    }

    let response = loop {
        let mut request = client.get(&entry.download_url);
        if offset > 0 {
            tracing::info!(model = %entry.id, offset, "resuming download");
            request = request.header(header::RANGE, format!("bytes={offset}-"));
        }
        let response = request.send().await.map_err(|e| {
            if e.is_builder() || e.is_redirect() || e.is_decode() {
                Failure::Fatal(download(e))
            } else {
                Failure::Retry(download(e))
            }
        })?;

        let status = response.status();
        if status == StatusCode::RANGE_NOT_SATISFIABLE && offset > 0 {
            // The `.part` does not fit the remote file: it is discarded and the download starts from zero.
            tracing::warn!(model = %entry.id, "the server rejected the range; restarting");
            let _ = tokio::fs::remove_file(part).await;
            offset = 0;
            continue;
        }
        if !status.is_success() {
            let err = download(response.error_for_status().unwrap_err());
            return Err(if is_retryable_status(status) {
                Failure::Retry(err)
            } else {
                Failure::Fatal(err)
            });
        }
        break response;
    };

    // 206 with the requested range: it is appended to the `.part`. 200: the server ignored `Range` and sends the
    // whole file, so it is overwritten.
    let resuming = offset > 0
        && response.status() == StatusCode::PARTIAL_CONTENT
        && response
            .headers()
            .get(header::CONTENT_RANGE)
            .and_then(|v| v.to_str().ok())
            .and_then(content_range_start)
            == Some(offset);
    if offset > 0 && !resuming {
        tracing::warn!(model = %entry.id, "the server does not resume; downloading from scratch");
    }
    let start = if resuming { offset } else { 0 };

    let mut file = if resuming {
        tokio::fs::OpenOptions::new().append(true).open(part).await
    } else {
        tokio::fs::File::create(part).await
    }
    .map_err(|e| Failure::Fatal(HasamiError::io(part, e)))?;

    let total = response
        .content_length()
        .map(|len| start + len)
        .or(entry.size_bytes);
    let mut progress = Progress {
        id: &entry.id,
        total,
        last_notified: start,
        last_decile: 0,
        notify,
    };

    let mut response = response;
    let mut downloaded = start;
    // Read errors keep the `.part` so the retry can resume.
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| Failure::Retry(download(e)))?
    {
        file.write_all(&chunk)
            .await
            .map_err(|e| Failure::Fatal(HasamiError::io(part, e)))?;
        downloaded += chunk.len() as u64;
        progress.update(downloaded, false);
    }
    file.flush()
        .await
        .map_err(|e| Failure::Fatal(HasamiError::io(part, e)))?;
    // The content must be on disk before the rename.
    file.sync_all()
        .await
        .map_err(|e| Failure::Fatal(HasamiError::io(part, e)))?;

    if let Some(expected) = total
        && downloaded != expected
    {
        return Err(Failure::Retry(HasamiError::DownloadIncomplete {
            id: entry.id.clone(),
            received: downloaded,
            expected,
        }));
    }
    progress.update(downloaded, true);
    Ok(())
}

/// Downloads `entry` to `dest` (via `dest.part`) with retries, resuming and verification.
///
/// Returns `(computed sha256, bytes)`.
pub(crate) async fn download_file(
    client: &reqwest::Client,
    entry: &ModelEntry,
    dest: &Path,
    policy: &DownloadPolicy,
    notify: &(dyn Fn(&DownloadProgress) + Send + Sync),
) -> Result<(String, u64)> {
    let part = part_path(dest);
    let max_attempts = policy.max_attempts.max(1);

    for attempt_no in 1..=max_attempts {
        match attempt(client, entry, &part, notify).await {
            Ok(()) => break,
            Err(Failure::Fatal(err)) => return Err(err),
            Err(Failure::Retry(err)) if attempt_no == max_attempts => {
                tracing::warn!(model = %entry.id, attempts = max_attempts, "download failed");
                return Err(err);
            }
            Err(Failure::Retry(err)) => {
                let delay = backoff_delay(policy.base_delay, attempt_no);
                tracing::warn!(
                    model = %entry.id,
                    attempt = attempt_no,
                    max_attempts,
                    retry_in = ?delay,
                    error = %err,
                    "download interrupted; retrying"
                );
                tokio::time::sleep(delay).await;
            }
        }
    }

    let expected = entry.has_verified_sha256().then_some(entry.sha256.as_str());
    let sha256 = finalize(&entry.id, &part, dest, expected).await?;
    if expected.is_some() {
        tracing::info!(model = %entry.id, sha256 = %sha256, "SHA-256 verified");
    } else {
        tracing::warn!(
            model = %entry.id,
            sha256 = %sha256,
            "no verified sha256 in models.json; pin this value"
        );
    }
    let bytes = tokio::fs::metadata(dest)
        .await
        .map_err(|e| HasamiError::io(dest, e))?
        .len();
    Ok((sha256, bytes))
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::models::{ModelCatalog, PLACEHOLDER_SHA256, sha256_bytes};

    // --- .part / rename / hash logic with local files (no network) ------------------------

    #[test]
    fn part_path_appends_the_suffix_to_the_full_name() {
        assert_eq!(
            part_path(Path::new("/m/BEN2_Base.onnx")),
            Path::new("/m/BEN2_Base.onnx.part")
        );
        assert_eq!(part_path(Path::new("/m/noext")), Path::new("/m/noext.part"));
    }

    #[test]
    fn resume_offset_uses_only_a_plausible_part() {
        let dir = tempfile::tempdir().unwrap();
        let part = dir.path().join("m.onnx.part");
        assert_eq!(resume_offset(&part, Some(100)), 0, "no .part");

        std::fs::write(&part, [0u8; 40]).unwrap();
        assert_eq!(resume_offset(&part, Some(100)), 40);
        assert_eq!(resume_offset(&part, None), 40);
        assert_eq!(resume_offset(&part, Some(40)), 40, "complete");
        assert_eq!(resume_offset(&part, Some(10)), 0, "larger than expected");
        assert_eq!(
            resume_offset(dir.path(), Some(100)),
            0,
            "a directory does not count"
        );
    }

    #[test]
    fn backoff_doubles_each_retry() {
        let base = Duration::from_secs(1);
        assert_eq!(backoff_delay(base, 1), Duration::from_secs(1));
        assert_eq!(backoff_delay(base, 2), Duration::from_secs(2));
        assert_eq!(backoff_delay(base, 3), Duration::from_secs(4));
        assert_eq!(backoff_delay(base, 0), Duration::from_secs(1));
    }

    #[test]
    fn parses_content_range_start() {
        assert_eq!(content_range_start("bytes 100-199/200"), Some(100));
        assert_eq!(content_range_start("bytes 0-9/*"), Some(0));
        assert_eq!(content_range_start("bytes */200"), None);
        assert_eq!(content_range_start("items 1-2/3"), None);
        assert_eq!(content_range_start(""), None);
    }

    #[test]
    fn retryable_statuses() {
        for code in [408u16, 429, 500, 502, 503, 504] {
            assert!(
                is_retryable_status(StatusCode::from_u16(code).unwrap()),
                "{code}"
            );
        }
        for code in [400u16, 401, 403, 404, 410] {
            assert!(
                !is_retryable_status(StatusCode::from_u16(code).unwrap()),
                "{code}"
            );
        }
    }

    #[tokio::test]
    async fn finalize_promotes_a_verified_part_atomically() {
        let dir = tempfile::tempdir().unwrap();
        let (part, dest) = (dir.path().join("m.onnx.part"), dir.path().join("m.onnx"));
        std::fs::write(&part, b"weights").unwrap();

        let sha = finalize("m", &part, &dest, Some(&sha256_bytes(b"weights")))
            .await
            .unwrap();
        assert_eq!(sha, sha256_bytes(b"weights"));
        assert_eq!(std::fs::read(&dest).unwrap(), b"weights");
        assert!(!part.exists(), "the .part disappears when promoted");
    }

    #[tokio::test]
    async fn finalize_mismatch_deletes_the_part_and_keeps_the_previous_model() {
        let dir = tempfile::tempdir().unwrap();
        let (part, dest) = (dir.path().join("m.onnx.part"), dir.path().join("m.onnx"));
        std::fs::write(&dest, b"previous model").unwrap();
        std::fs::write(&part, b"corrupt").unwrap();

        let err = finalize("m", &part, &dest, Some(&sha256_bytes(b"expected")))
            .await
            .unwrap_err();
        assert!(
            matches!(&err, HasamiError::ChecksumMismatch { actual, .. } if *actual == sha256_bytes(b"corrupt")),
            "{err}"
        );
        assert!(!part.exists(), "the corrupt .part is deleted");
        assert_eq!(
            std::fs::read(&dest).unwrap(),
            b"previous model",
            "an existing model is not overwritten by a corrupt one"
        );
    }

    #[tokio::test]
    async fn finalize_without_expected_hash_reports_the_computed_one() {
        let dir = tempfile::tempdir().unwrap();
        let (part, dest) = (dir.path().join("m.onnx.part"), dir.path().join("m.onnx"));
        std::fs::write(&part, b"unverified").unwrap();
        let sha = finalize("m", &part, &dest, None).await.unwrap();
        assert_eq!(sha, sha256_bytes(b"unverified"));
        assert!(dest.is_file() && !part.exists());
    }

    #[tokio::test]
    async fn finalize_fails_cleanly_when_the_part_is_missing() {
        let dir = tempfile::tempdir().unwrap();
        let err = finalize(
            "m",
            &dir.path().join("nope.part"),
            &dir.path().join("m.onnx"),
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, HasamiError::Io { .. }), "{err}");
    }

    // --- Download against a local HTTP server ------------------------------------------

    /// Response the test server returns to a request.
    struct Reply {
        status: u16,
        body: Vec<u8>,
        content_range: Option<String>,
        /// Declared `Content-Length` if it differs from the body (simulates a cut connection).
        declared_len: Option<usize>,
    }

    impl Reply {
        fn status(status: u16) -> Self {
            Self {
                status,
                body: Vec::new(),
                content_range: None,
                declared_len: None,
            }
        }

        /// 200 with the whole body, or 206 from `range` if they asked for it.
        fn serve(body: &[u8], range: Option<u64>) -> Self {
            match range {
                Some(from) => {
                    let from = from as usize;
                    Self {
                        status: 206,
                        body: body[from..].to_vec(),
                        content_range: Some(format!(
                            "bytes {from}-{}/{}",
                            body.len() - 1,
                            body.len()
                        )),
                        declared_len: None,
                    }
                }
                None => Self {
                    status: 200,
                    body: body.to_vec(),
                    content_range: None,
                    declared_len: None,
                },
            }
        }

        /// Announces the whole body but closes the connection after `sent` bytes.
        fn cut_after(body: &[u8], sent: usize) -> Self {
            Self {
                status: 200,
                body: body[..sent].to_vec(),
                content_range: None,
                declared_len: Some(body.len()),
            }
        }
    }

    struct TestServer {
        url: String,
        /// `Range` value (start byte) of each received request, in order.
        requests: Arc<Mutex<Vec<Option<u64>>>>,
    }

    impl TestServer {
        fn count(&self) -> usize {
            self.requests.lock().unwrap().len()
        }
        fn ranges(&self) -> Vec<Option<u64>> {
            self.requests.lock().unwrap().clone()
        }
    }

    /// `script(n, range)` decides the response to request number `n` (from 0).
    async fn spawn_server(
        script: impl Fn(usize, Option<u64>) -> Reply + Send + Sync + 'static,
    ) -> TestServer {
        use tokio::io::AsyncReadExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let log = requests.clone();
        let script = Arc::new(script);

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    return;
                };
                let (script, log) = (script.clone(), log.clone());
                tokio::spawn(async move {
                    let mut raw = Vec::new();
                    let mut buf = [0u8; 1024];
                    while !raw.windows(4).any(|w| w == b"\r\n\r\n") {
                        match sock.read(&mut buf).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => raw.extend_from_slice(&buf[..n]),
                        }
                    }
                    let head = String::from_utf8_lossy(&raw).to_lowercase();
                    let range = head.lines().find_map(|l| {
                        l.strip_prefix("range: bytes=")?
                            .trim_end_matches('-')
                            .parse::<u64>()
                            .ok()
                    });
                    let n = {
                        let mut log = log.lock().unwrap();
                        log.push(range);
                        log.len() - 1
                    };
                    let reply = script(n, range);

                    let mut out = format!(
                        "HTTP/1.1 {} X\r\nContent-Length: {}\r\nConnection: close\r\n",
                        reply.status,
                        reply.declared_len.unwrap_or(reply.body.len())
                    );
                    if let Some(cr) = &reply.content_range {
                        out.push_str(&format!("Content-Range: {cr}\r\n"));
                    }
                    out.push_str("\r\n");
                    let _ = sock.write_all(out.as_bytes()).await;
                    let _ = sock.write_all(&reply.body).await;
                    let _ = sock.shutdown().await;
                });
            }
        });
        TestServer {
            url: format!("http://{addr}/model.onnx"),
            requests,
        }
    }

    fn entry(url: &str, body: &[u8], verified: bool) -> ModelEntry {
        let mut entry = ModelCatalog::embedded().unwrap().models[0].clone();
        entry.download_url = url.to_owned();
        entry.size_bytes = Some(body.len() as u64);
        entry.sha256 = if verified {
            sha256_bytes(body)
        } else {
            PLACEHOLDER_SHA256.to_owned()
        };
        entry
    }

    fn fast_policy() -> DownloadPolicy {
        DownloadPolicy {
            base_delay: Duration::from_millis(1),
            ..DownloadPolicy::default()
        }
    }

    fn body(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 7 % 251) as u8).collect()
    }

    async fn run(entry: &ModelEntry, dest: &Path) -> Result<(String, u64)> {
        download_file(
            &reqwest::Client::new(),
            entry,
            dest,
            &fast_policy(),
            &|_| {},
        )
        .await
    }

    #[tokio::test]
    async fn full_download_verifies_and_leaves_no_part() {
        let data = body(300_000);
        let served = data.clone();
        let server = spawn_server(move |_, range| Reply::serve(&served, range)).await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.onnx");

        let (sha, bytes) = run(&entry(&server.url, &data, true), &dest).await.unwrap();
        assert_eq!((sha, bytes), (sha256_bytes(&data), data.len() as u64));
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert!(!part_path(&dest).exists());
        assert_eq!(server.ranges(), [None], "a single request, no Range");
    }

    #[tokio::test]
    async fn resumes_from_an_existing_part_with_a_range_request() {
        let data = body(300_000);
        let served = data.clone();
        let server = spawn_server(move |_, range| Reply::serve(&served, range)).await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.onnx");
        std::fs::write(part_path(&dest), &data[..120_000]).unwrap();

        run(&entry(&server.url, &data, true), &dest).await.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert_eq!(server.ranges(), [Some(120_000)]);
        assert!(!part_path(&dest).exists());
    }

    #[tokio::test]
    async fn restarts_when_the_server_ignores_range() {
        let data = body(200_000);
        let served = data.clone();
        // Always answers 200 with the whole file, even if a range is requested.
        let server = spawn_server(move |_, _| Reply::serve(&served, None)).await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.onnx");
        std::fs::write(part_path(&dest), &data[..50_000]).unwrap();

        run(&entry(&server.url, &data, true), &dest).await.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data, "no duplicated bytes");
    }

    #[tokio::test]
    async fn restarts_when_the_range_is_not_satisfiable() {
        let data = body(100_000);
        let served = data.clone();
        let server = spawn_server(move |_, range| match range {
            Some(_) => Reply::status(416),
            None => Reply::serve(&served, None),
        })
        .await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.onnx");
        std::fs::write(part_path(&dest), &data[..30_000]).unwrap();

        run(&entry(&server.url, &data, true), &dest).await.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert_eq!(server.ranges(), [Some(30_000), None]);
    }

    #[tokio::test]
    async fn never_resumes_without_a_verified_hash() {
        let data = body(80_000);
        let served = data.clone();
        let server = spawn_server(move |_, range| Reply::serve(&served, range)).await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.onnx");
        std::fs::write(part_path(&dest), b"junk from another version").unwrap();

        let (sha, _) = run(&entry(&server.url, &data, false), &dest).await.unwrap();
        assert_eq!(sha, sha256_bytes(&data), "the computed hash is reported");
        assert_eq!(
            server.ranges(),
            [None],
            "without a real hash it does not resume"
        );
        assert_eq!(std::fs::read(&dest).unwrap(), data);
    }

    #[tokio::test]
    async fn retries_transient_server_errors() {
        let data = body(50_000);
        let served = data.clone();
        let server = spawn_server(move |n, range| {
            if n < 2 {
                Reply::status(503)
            } else {
                Reply::serve(&served, range)
            }
        })
        .await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.onnx");

        run(&entry(&server.url, &data, true), &dest).await.unwrap();
        assert_eq!(server.count(), 3, "two failures and one success");
        assert_eq!(std::fs::read(&dest).unwrap(), data);
    }

    #[tokio::test]
    async fn gives_up_after_three_attempts() {
        let server = spawn_server(|_, _| Reply::status(503)).await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.onnx");

        let err = run(&entry(&server.url, b"x", true), &dest)
            .await
            .unwrap_err();
        assert!(matches!(err, HasamiError::Download { .. }), "{err}");
        assert_eq!(server.count(), 3);
        assert!(!dest.exists());
    }

    #[tokio::test]
    async fn does_not_retry_client_errors() {
        let server = spawn_server(|_, _| Reply::status(404)).await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.onnx");

        let err = run(&entry(&server.url, b"x", true), &dest)
            .await
            .unwrap_err();
        assert!(matches!(err, HasamiError::Download { .. }), "{err}");
        assert_eq!(server.count(), 1, "a 404 is not retried");
        assert!(!dest.exists() && !part_path(&dest).exists());
    }

    #[tokio::test]
    async fn resumes_after_a_connection_cut_mid_download() {
        let data = body(400_000);
        let served = data.clone();
        let server = spawn_server(move |n, range| {
            if n == 0 {
                Reply::cut_after(&served, 150_000)
            } else {
                Reply::serve(&served, range)
            }
        })
        .await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.onnx");

        run(&entry(&server.url, &data, true), &dest).await.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        let ranges = server.ranges();
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0], None);
        let resumed = ranges[1].expect("the retry resumes with Range");
        assert!(resumed > 0 && resumed <= 150_000, "resumes at {resumed}");
    }

    #[tokio::test]
    async fn corrupted_download_is_deleted_and_never_installed() {
        let data = body(60_000);
        let served = data.clone();
        let server = spawn_server(move |_, range| Reply::serve(&served, range)).await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.onnx");
        let mut entry = entry(&server.url, &data, true);
        entry.sha256 = sha256_bytes(b"another file");

        let err = run(&entry, &dest).await.unwrap_err();
        assert!(matches!(err, HasamiError::ChecksumMismatch { .. }), "{err}");
        assert!(!dest.exists() && !part_path(&dest).exists());
    }

    #[tokio::test]
    async fn complete_part_is_only_verified_and_promoted() {
        let data = body(10_000);
        let served = data.clone();
        let server = spawn_server(move |_, range| Reply::serve(&served, range)).await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.onnx");
        std::fs::write(part_path(&dest), &data).unwrap();

        run(&entry(&server.url, &data, true), &dest).await.unwrap();
        assert_eq!(server.count(), 0, "nothing needs to be requested");
        assert_eq!(std::fs::read(&dest).unwrap(), data);
    }
}
