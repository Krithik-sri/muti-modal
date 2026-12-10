#![allow(dead_code)] // wired into calibration runs in the next change
#![cfg(feature = "cameras")]
//! Full-resolution stills for calibration runs. The server's own decoded live frames are small (768x448);
//! calibration wants the camera's native picture. Sources, best first:
//!
//! 1. **ONVIF snapshot**: GetCapabilities -> GetProfiles (largest resolution) -> GetSnapshotUri, then an
//!    HTTP GET of that URI (Digest or Basic auth).
//! 2. **RTSP**: a second, short-lived stream opened at the full size.
//! 3. **Stream**: the live frames (the caller upscales them).
//!
//! SAFETY: the ONVIF client below implements read-only operations ONLY: GetCapabilities, GetProfiles and
//! GetSnapshotUri (plus the HTTP GET of the snapshot). It never sends PTZ, imaging, relay, reboot, set-*
//! or any other state-changing request, and has no generic "call this action" entry point.
use crate::site::{CamInfo, CaptureMode};
use base64::Engine as _;
use md5::Md5;
use sha1::{Digest, Sha1};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tamserve_boxes::camera::{self, Bell, Opening, Source};
use tamserve_boxes::config::DecodeSection;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(8);

/// A gray 8-bit picture, `w` x `h`, row-major.
#[derive(Clone, Debug)]
pub struct GrayFrame {
    pub w: u32,
    pub h: u32,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OnvifError {
    /// network or HTTP failure
    Http(String),
    /// wrong or missing credentials (SOAP NotAuthorized, HTTP 401)
    Auth(String),
    /// the camera does not offer the operation (ter:ActionNotSupported)
    NotSupported(String),
    /// any other SOAP Fault
    Fault(String),
    /// the answer was not what an ONVIF camera sends
    Parse(String),
    /// the snapshot is not a decodable image
    Image(String),
}

impl std::fmt::Display for OnvifError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OnvifError::Http(m) => write!(f, "http: {m}"),
            OnvifError::Auth(m) => write!(f, "authentication failed: {m}"),
            OnvifError::NotSupported(m) => write!(f, "snapshot not supported: {m}"),
            OnvifError::Fault(m) => write!(f, "SOAP fault: {m}"),
            OnvifError::Parse(m) => write!(f, "unexpected answer: {m}"),
            OnvifError::Image(m) => write!(f, "bad snapshot image: {m}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureError {
    Onvif(OnvifError),
    Rtsp(String),
    /// the mode asked for a source this camera is not set up for
    NotConfigured(String),
}

impl std::fmt::Display for CaptureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CaptureError::Onvif(e) => write!(f, "onvif: {e}"),
            CaptureError::Rtsp(m) => write!(f, "rtsp: {m}"),
            CaptureError::NotConfigured(m) => write!(f, "{m}"),
        }
    }
}
impl std::error::Error for CaptureError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceUsed {
    Onvif {
        w: u32,
        h: u32,
    },
    Rtsp {
        w: u32,
        h: u32,
    },
    /// no stills: use the server's live frames
    Stream,
}

#[derive(Debug, Clone)]
pub struct Grab {
    /// `None` for [`SourceUsed::Stream`]
    pub frames: Option<Vec<GrayFrame>>,
    pub used: SourceUsed,
    /// why earlier sources were skipped, and any resizing
    pub note: String,
}

/// "rtsp 1280×720 (onvif: snapshot not supported)"
pub fn describe(g: &Grab) -> String {
    let head = match g.used {
        SourceUsed::Onvif { w, h } => format!("onvif {w}×{h}"),
        SourceUsed::Rtsp { w, h } => format!("rtsp {w}×{h}"),
        SourceUsed::Stream => "stream".to_string(),
    };
    if g.note.is_empty() {
        head
    } else {
        format!("{head} ({})", g.note)
    }
}

// ---------------------------------------------------------------- XML (minimal, by local tag name)

/// An opening tag found by [`find_tag`]: its text between `<` and `>`, and where its content starts.
struct Tag<'a> {
    open: &'a str,
    start: usize,
    content: usize,
}

/// The first opening tag at or after `from` whose local name (prefix stripped) is `local`.
fn find_tag<'a>(xml: &'a str, local: &str, from: usize) -> Option<Tag<'a>> {
    let mut i = from;
    while let Some(p) = xml.get(i..)?.find('<') {
        let s = i + p;
        let end = s + xml[s..].find('>')?;
        let open = &xml[s + 1..end];
        i = end + 1;
        if open.starts_with('/') || open.starts_with('?') || open.starts_with('!') {
            continue;
        }
        let name = open.split(|c: char| c.is_whitespace() || c == '/').next().unwrap_or("");
        if name.rsplit(':').next() == Some(local) {
            return Some(Tag { open, start: s, content: end + 1 });
        }
    }
    None
}

/// The text of the first `<..:local>` at or after `from`.
fn tag_text(xml: &str, local: &str, from: usize) -> Option<String> {
    let t = find_tag(xml, local, from)?;
    if t.open.ends_with('/') {
        return None;
    }
    let e = xml[t.content..].find('<')?;
    Some(unescape(xml[t.content..t.content + e].trim()))
}

fn attr(open: &str, name: &str) -> Option<String> {
    let k = format!("{name}=");
    let mut from = 0;
    while let Some(p) = open[from..].find(&k) {
        let at = from + p;
        let boundary = at == 0 || open.as_bytes()[at - 1].is_ascii_whitespace();
        let rest = &open[at + k.len()..];
        from = at + k.len();
        if !boundary {
            continue;
        }
        let q = rest.chars().next()?;
        if q != '"' && q != '\'' {
            return None;
        }
        let e = rest[1..].find(q)?;
        return Some(unescape(&rest[1..1 + e]));
    }
    None
}

fn unescape(s: &str) -> String {
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace("&amp;", "&")
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// A SOAP Fault in `xml` as an error (None when it is not a fault).
fn fault_of(xml: &str) -> Option<OnvifError> {
    find_tag(xml, "Fault", 0)?;
    let reason = find_tag(xml, "Reason", 0).and_then(|t| tag_text(xml, "Text", t.start)).unwrap_or_default();
    let mut codes = vec![];
    let mut from = 0;
    while let Some(t) = find_tag(xml, "Value", from) {
        from = t.content;
        if let Some(v) = tag_text(xml, "Value", t.start) {
            codes.push(v);
        }
    }
    let code = codes.join("/");
    let msg = if reason.is_empty() { code.clone() } else { format!("{code}: {reason}") };
    Some(if code.contains("ActionNotSupported") {
        OnvifError::NotSupported(msg)
    } else if code.contains("NotAuthorized") || code.contains("Sender not Authorized") || code.contains("FailedAuthentication") {
        OnvifError::Auth(msg)
    } else {
        OnvifError::Fault(msg)
    })
}

// ---------------------------------------------------------------- WS-Security and digests

/// base64(sha1(nonce + created + password)): the WS-Security UsernameToken PasswordDigest.
///
/// Test vector (computed independently with Python hashlib):
/// nonce = bytes(range(16)), created = "2024-05-06T07:08:09Z", password = "secret"
/// -> "K8N+k9xitbOL0Kty1dVwqUAtz1o=" (nonce in the header: "AAECAwQFBgcICQoLDA0ODw==")
pub fn password_digest(nonce: &[u8], created: &str, password: &str) -> String {
    let mut h = Sha1::new();
    h.update(nonce);
    h.update(created.as_bytes());
    h.update(password.as_bytes());
    base64::engine::general_purpose::STANDARD.encode(h.finalize())
}

/// "%Y-%m-%dT%H:%M:%SZ" for a unix time (UTC).
fn utc_stamp(secs: u64) -> String {
    let (days, rem) = ((secs / 86400) as i64, secs % 86400);
    // civil from days (H. Hinnant)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

fn random_bytes<const N: usize>() -> [u8; N] {
    let mut b = [0u8; N];
    if getrandom::fill(&mut b).is_err() {
        // never reached on supported platforms; fall back to the clock so a request still goes out
        let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        for (i, x) in b.iter_mut().enumerate() {
            *x = (t >> ((i % 16) * 8)) as u8 ^ i as u8;
        }
    }
    b
}

fn security_header(user: &str, password: &str) -> String {
    let nonce: [u8; 16] = random_bytes();
    let created = utc_stamp(SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0));
    let digest = password_digest(&nonce, &created, password);
    let nonce_b64 = base64::engine::general_purpose::STANDARD.encode(nonce);
    format!(
        "<s:Header><wsse:Security s:mustUnderstand=\"1\" \
         xmlns:wsse=\"http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd\" \
         xmlns:wsu=\"http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-utility-1.0.xsd\">\
         <wsse:UsernameToken><wsse:Username>{}</wsse:Username>\
         <wsse:Password Type=\"http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0#PasswordDigest\">{digest}</wsse:Password>\
         <wsse:Nonce EncodingType=\"http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0#Base64Binary\">{nonce_b64}</wsse:Nonce>\
         <wsu:Created>{created}</wsu:Created></wsse:UsernameToken></wsse:Security></s:Header>",
        escape(user)
    )
}

fn md5_hex(s: &str) -> String {
    <Md5 as md5::Digest>::digest(s.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

/// The parameters of a `WWW-Authenticate: Digest ...` challenge.
fn challenge_params(h: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let mut rest = h.trim();
    while !rest.is_empty() {
        let Some(eq) = rest.find('=') else { break };
        let key = rest[..eq].trim().trim_start_matches(',').trim().to_ascii_lowercase();
        rest = rest[eq + 1..].trim_start();
        let val;
        if let Some(r) = rest.strip_prefix('"') {
            let e = r.find('"').unwrap_or(r.len());
            val = r[..e].to_string();
            rest = r.get(e + 1..).unwrap_or("");
        } else {
            let e = rest.find(',').unwrap_or(rest.len());
            val = rest[..e].trim().to_string();
            rest = &rest[e..];
        }
        rest = rest.trim_start_matches([',', ' ']);
        out.insert(key, val);
    }
    out
}

/// RFC 2617 Authorization header value for a Digest challenge (MD5, qop=auth, nc=00000001).
fn digest_authorization(
    challenge: &str,
    user: &str,
    password: &str,
    method: &str,
    uri: &str,
    cnonce: &str,
) -> Result<String, OnvifError> {
    let p = challenge_params(
        challenge.trim().strip_prefix("Digest").or_else(|| challenge.trim().strip_prefix("digest")).unwrap_or(challenge),
    );
    let (Some(realm), Some(nonce)) = (p.get("realm"), p.get("nonce")) else {
        return Err(OnvifError::Parse("digest challenge without realm/nonce".into()));
    };
    if let Some(a) = p.get("algorithm") {
        if !a.eq_ignore_ascii_case("MD5") {
            return Err(OnvifError::Parse(format!("digest algorithm {a} is not supported")));
        }
    }
    let ha1 = md5_hex(&format!("{user}:{realm}:{password}"));
    let ha2 = md5_hex(&format!("{method}:{uri}"));
    let qop_auth = p.get("qop").is_some_and(|q| q.split(',').any(|x| x.trim() == "auth"));
    let mut h = format!("Digest username=\"{user}\", realm=\"{realm}\", nonce=\"{nonce}\", uri=\"{uri}\"");
    if qop_auth {
        let resp = md5_hex(&format!("{ha1}:{nonce}:00000001:{cnonce}:auth:{ha2}"));
        h.push_str(&format!(", qop=auth, nc=00000001, cnonce=\"{cnonce}\", response=\"{resp}\""));
    } else {
        h.push_str(&format!(", response=\"{}\"", md5_hex(&format!("{ha1}:{nonce}:{ha2}"))));
    }
    if let Some(o) = p.get("opaque") {
        h.push_str(&format!(", opaque=\"{o}\""));
    }
    h.push_str(", algorithm=MD5");
    Ok(h)
}

// ---------------------------------------------------------------- ONVIF client (read-only)

fn agent() -> ureq::Agent {
    ureq::Agent::new_with_config(
        ureq::Agent::config_builder().timeout_global(Some(REQUEST_TIMEOUT)).http_status_as_error(false).proxy(None).build(),
    )
}

fn soap(url: &str, user: Option<&str>, password: Option<&str>, body: &str) -> Result<String, OnvifError> {
    let header = match (user, password) {
        (Some(u), Some(p)) => security_header(u, p),
        _ => String::new(),
    };
    let env = format!(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?><s:Envelope xmlns:s=\"http://www.w3.org/2003/05/soap-envelope\">{header}<s:Body>{body}</s:Body></s:Envelope>"
    );
    let mut resp = agent()
        .post(url)
        .header("Content-Type", "application/soap+xml; charset=utf-8")
        .send(env.as_str())
        .map_err(|e| OnvifError::Http(e.to_string()))?;
    let status = resp.status().as_u16();
    let text = resp.body_mut().read_to_string().map_err(|e| OnvifError::Http(e.to_string()))?;
    if let Some(f) = fault_of(&text) {
        return Err(f);
    }
    match status {
        200..=299 => Ok(text),
        401 | 403 => Err(OnvifError::Auth(format!("HTTP {status}"))),
        _ => Err(OnvifError::Http(format!("HTTP {status}"))),
    }
}

/// Device service: GetCapabilities (Category All) -> the Media service address.
fn get_capabilities(device: &str, user: Option<&str>, pass: Option<&str>) -> Result<String, OnvifError> {
    let xml = soap(
        device,
        user,
        pass,
        "<tds:GetCapabilities xmlns:tds=\"http://www.onvif.org/ver10/device/wsdl\"><tds:Category>All</tds:Category></tds:GetCapabilities>",
    )?;
    let m = find_tag(&xml, "Media", 0).ok_or_else(|| OnvifError::NotSupported("the camera has no Media service".into()))?;
    tag_text(&xml, "XAddr", m.start).ok_or_else(|| OnvifError::Parse("Media without XAddr".into()))
}

/// Media service: GetProfiles -> (token, width, height) of the profile with the largest resolution.
fn get_profiles(media: &str, user: Option<&str>, pass: Option<&str>) -> Result<(String, u32, u32), OnvifError> {
    let xml = soap(media, user, pass, "<trt:GetProfiles xmlns:trt=\"http://www.onvif.org/ver10/media/wsdl\"/>")?;
    let mut starts = vec![];
    let mut from = 0;
    while let Some(t) = find_tag(&xml, "Profiles", from) {
        starts.push((t.start, t.content, attr(t.open, "token")));
        from = t.content;
    }
    let mut best: Option<(String, u32, u32)> = None;
    for (i, (s, c, token)) in starts.iter().enumerate() {
        let end = starts.get(i + 1).map_or(xml.len(), |n| n.0);
        let chunk = &xml[*c..end];
        let dim = |n: &str| tag_text(chunk, n, 0).and_then(|v| v.parse::<u32>().ok());
        let _ = s;
        if let (Some(token), Some(w), Some(h)) = (token, dim("Width"), dim("Height")) {
            if best.as_ref().is_none_or(|b| u64::from(w) * u64::from(h) > u64::from(b.1) * u64::from(b.2)) {
                best = Some((token.clone(), w, h));
            }
        }
    }
    best.ok_or_else(|| OnvifError::Parse("no profile with a token and a resolution".into()))
}

/// Media service: GetSnapshotUri for a profile token.
fn get_snapshot_uri(media: &str, token: &str, user: Option<&str>, pass: Option<&str>) -> Result<String, OnvifError> {
    let xml = soap(
        media,
        user,
        pass,
        &format!(
            "<trt:GetSnapshotUri xmlns:trt=\"http://www.onvif.org/ver10/media/wsdl\"><trt:ProfileToken>{}</trt:ProfileToken></trt:GetSnapshotUri>",
            escape(token)
        ),
    )?;
    tag_text(&xml, "Uri", 0).filter(|u| u.starts_with("http")).ok_or_else(|| OnvifError::Parse("no snapshot Uri".into()))
}

#[derive(Clone)]
enum Cached {
    Uri(String),
    NotSupported(String),
}

fn cache() -> &'static Mutex<HashMap<String, Cached>> {
    static C: OnceLock<Mutex<HashMap<String, Cached>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

fn cache_key(cam: &CamInfo, device: &str) -> String {
    format!("{}|{device}", cam.name)
}

/// The snapshot URI of a camera (cached for the life of the process, as is "not supported").
fn snapshot_uri(cam: &CamInfo, device: &str) -> Result<String, OnvifError> {
    let key = cache_key(cam, device);
    match cache().lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned() {
        Some(Cached::Uri(u)) => return Ok(u),
        Some(Cached::NotSupported(r)) => return Err(OnvifError::NotSupported(r)),
        None => {}
    }
    let (u, p) = (cam.user.as_deref(), cam.password.as_deref());
    let r = (|| {
        let media = get_capabilities(device, u, p)?;
        let (token, _, _) = get_profiles(&media, u, p)?;
        get_snapshot_uri(&media, &token, u, p)
    })();
    match &r {
        Ok(uri) => {
            cache().lock().unwrap_or_else(|e| e.into_inner()).insert(key, Cached::Uri(uri.clone()));
        }
        Err(OnvifError::NotSupported(why)) => {
            cache().lock().unwrap_or_else(|e| e.into_inner()).insert(key, Cached::NotSupported(why.clone()));
        }
        Err(_) => {}
    }
    r
}

fn forget(cam: &CamInfo, device: &str) {
    cache().lock().unwrap_or_else(|e| e.into_inner()).remove(&cache_key(cam, device));
}

/// `/path?query` of a URL.
fn request_target(url: &str) -> &str {
    let r = url.split_once("://").map_or(url, |x| x.1);
    r.find('/').map_or("/", |i| &r[i..])
}

/// HTTP GET of the snapshot, answering a 401 with Digest or Basic.
fn get_jpeg(url: &str, user: Option<&str>, pass: Option<&str>) -> Result<Vec<u8>, OnvifError> {
    let ag = agent();
    let read = |mut r: ureq::http::Response<ureq::Body>| -> Result<(u16, Vec<String>, Vec<u8>), OnvifError> {
        let status = r.status().as_u16();
        let ch: Vec<String> =
            r.headers().get_all("www-authenticate").iter().filter_map(|v| v.to_str().ok().map(String::from)).collect();
        let body = r.body_mut().read_to_vec().map_err(|e| OnvifError::Http(e.to_string()))?;
        Ok((status, ch, body))
    };
    let (status, challenges, body) = read(ag.get(url).call().map_err(|e| OnvifError::Http(e.to_string()))?)?;
    match status {
        200..=299 => return Ok(body),
        401 => {}
        s => return Err(OnvifError::Http(format!("snapshot HTTP {s}"))),
    }
    let (Some(u), Some(p)) = (user, pass) else {
        return Err(OnvifError::Auth("the snapshot needs a user and password".into()));
    };
    let auth = if let Some(c) = challenges.iter().find(|c| c.trim_start().to_ascii_lowercase().starts_with("digest")) {
        let cnonce: [u8; 8] = random_bytes();
        let cnonce: String = cnonce.iter().map(|b| format!("{b:02x}")).collect();
        digest_authorization(c, u, p, "GET", request_target(url), &cnonce)?
    } else if challenges.iter().any(|c| c.trim_start().to_ascii_lowercase().starts_with("basic")) {
        format!("Basic {}", base64::engine::general_purpose::STANDARD.encode(format!("{u}:{p}")))
    } else {
        return Err(OnvifError::Auth("the snapshot asks for an unsupported authentication".into()));
    };
    let (status, _, body) =
        read(ag.get(url).header("Authorization", &auth).call().map_err(|e| OnvifError::Http(e.to_string()))?)?;
    match status {
        200..=299 => Ok(body),
        401 | 403 => Err(OnvifError::Auth("the snapshot refused the user and password".into())),
        s => Err(OnvifError::Http(format!("snapshot HTTP {s}"))),
    }
}

fn decode_gray(bytes: &[u8]) -> Result<GrayFrame, OnvifError> {
    let g = image::load_from_memory(bytes).map_err(|e| OnvifError::Image(e.to_string()))?.to_luma8();
    Ok(GrayFrame { w: g.width(), h: g.height(), data: g.into_raw() })
}

fn resized(f: GrayFrame, size: (u32, u32)) -> GrayFrame {
    if (f.w, f.h) == size {
        return f;
    }
    let img = image::GrayImage::from_raw(f.w, f.h, f.data).expect("frame size matches its data");
    let r = image::imageops::resize(&img, size.0, size.1, image::imageops::FilterType::Triangle);
    GrayFrame { w: size.0, h: size.1, data: r.into_raw() }
}

/// `n` ONVIF snapshots `every` apart, resized to `size` where the camera's own size differs.
fn onvif_grab(
    cam: &CamInfo,
    device: &str,
    size: (u32, u32),
    n: usize,
    every: Duration,
) -> Result<(Vec<GrayFrame>, String), OnvifError> {
    let uri = snapshot_uri(cam, device)?;
    let mut frames = vec![];
    let mut native = None;
    for i in 0..n {
        if i > 0 {
            std::thread::sleep(every);
        }
        let jpeg = get_jpeg(&uri, cam.user.as_deref(), cam.password.as_deref()).inspect_err(|e| {
            // a stale cached URI is worth looking up again next time (not for a plain auth failure)
            if !matches!(e, OnvifError::Auth(_)) {
                forget(cam, device);
            }
        })?;
        let f = decode_gray(&jpeg)?;
        native = Some((f.w, f.h));
        frames.push(resized(f, size));
    }
    let note = match native {
        Some(nat) if nat != size => format!("onvif snapshot {}×{} resized to {}×{}", nat.0, nat.1, size.0, size.1),
        _ => String::new(),
    };
    Ok((frames, note))
}

// ---------------------------------------------------------------- RTSP

/// `n` full-size frames from a separate, short-lived stream at `size`, `every` apart, each waited for up to
/// `timeout`. The live reader's decoded frames are untouched: this opens its own `Source` and drops it
/// (closing the stream) when done.
pub fn rtsp_grab(
    cam: &CamInfo,
    decode: &DecodeSection,
    size: (u32, u32),
    n: usize,
    every: Duration,
    timeout: Duration,
) -> Result<Vec<GrayFrame>, CaptureError> {
    let err = |m: String| CaptureError::Rtsp(m);
    if cam.camera.onvif.is_none() && !cam.camera.url.starts_with("rtsp") {
        return Err(CaptureError::NotConfigured("rtsp: the camera has no rtsp stream".into()));
    }
    camera::init(decode.decoder).map_err(|e| err(e.to_string()))?;
    let mut d = decode.clone();
    d.width = Some(size.0);
    d.height = Some(size.1);
    let opening = Opening::from(&d);
    let mut camera = cam.camera.clone();
    camera.colour = false;
    camera.live = false;
    camera.record = false;
    camera.encode = false;
    if let Some(o) = &mut camera.onvif {
        o.min_width = Some(size.0);
    }
    let bell = Arc::new(Bell::default());
    let source = Source::open(camera, &opening, bell.clone()).map_err(|e| err(e.to_string()))?;
    let mut frames = vec![];
    for i in 0..n {
        if i > 0 {
            std::thread::sleep(every);
            let _ = source.take(); // whatever arrived meanwhile is older than "now"
        }
        let deadline = Instant::now() + timeout;
        let mut rung = bell.count();
        let f = loop {
            if let Some(f) = source.take() {
                break f;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                let why = source.health.last_error();
                return Err(err(format!(
                    "no frame within {:.0} s{}",
                    timeout.as_secs_f64(),
                    if why.is_empty() { String::new() } else { format!(" ({why})") }
                )));
            }
            rung = bell.wait(rung, left.min(Duration::from_millis(250)));
        };
        let (w, h) = (f.width as u32, f.height as u32);
        if f.pixels.len() != (w as usize) * (h as usize) {
            return Err(err("the decoder gave a frame of the wrong size".into()));
        }
        frames.push(resized(GrayFrame { w, h, data: f.pixels }, size));
    }
    Ok(frames)
}

// ---------------------------------------------------------------- choosing a source

const RTSP_TIMEOUT: Duration = Duration::from_secs(15);

/// Full-resolution stills for one camera, by its `capture` mode. `Auto` never fails: it falls through
/// ONVIF -> RTSP -> `Stream` (frames `None`), noting why each was skipped. `Onvif` and `Rtsp` fail with the
/// reason instead of falling back; `Stream` returns at once.
pub fn grab(
    cam: &CamInfo,
    mode: CaptureMode,
    decode: &DecodeSection,
    size: (u32, u32),
    n: usize,
    every: Duration,
) -> Result<Grab, CaptureError> {
    grab_with(cam, mode, size, n, every, &|| rtsp_grab(cam, decode, size, n, every, RTSP_TIMEOUT))
}

/// [`grab`] with the RTSP source supplied (tests run without GStreamer or a camera).
fn grab_with(
    cam: &CamInfo,
    mode: CaptureMode,
    size: (u32, u32),
    n: usize,
    every: Duration,
    rtsp: &dyn Fn() -> Result<Vec<GrayFrame>, CaptureError>,
) -> Result<Grab, CaptureError> {
    let try_onvif = || -> Result<Grab, CaptureError> {
        let device = cam.onvif.as_deref().ok_or_else(|| CaptureError::NotConfigured("onvif: not configured".into()))?;
        let (frames, note) = onvif_grab(cam, device, size, n, every).map_err(CaptureError::Onvif)?;
        Ok(Grab { frames: Some(frames), used: SourceUsed::Onvif { w: size.0, h: size.1 }, note })
    };
    let try_rtsp = || -> Result<Grab, CaptureError> {
        let frames = rtsp()?;
        let (w, h) = frames.first().map_or(size, |f| (f.w, f.h));
        Ok(Grab { frames: Some(frames), used: SourceUsed::Rtsp { w, h }, note: String::new() })
    };
    match mode {
        CaptureMode::Stream => Ok(Grab { frames: None, used: SourceUsed::Stream, note: String::new() }),
        CaptureMode::Onvif => try_onvif(),
        CaptureMode::Rtsp => try_rtsp(),
        CaptureMode::Auto => {
            let mut notes: Vec<String> = vec![];
            match try_onvif() {
                Ok(g) => return Ok(g),
                Err(e) => notes.push(e.to_string()),
            }
            match try_rtsp() {
                Ok(mut g) => {
                    g.note = notes.join("; ");
                    return Ok(g);
                }
                Err(e) => notes.push(e.to_string()),
            }
            Ok(Grab { frames: None, used: SourceUsed::Stream, note: notes.join("; ") })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::SocketAddr;
    use tamserve_boxes::config::Camera;

    const PASSWORD: &str = "s3cret";
    const USER: &str = "viewer";

    #[derive(Clone, Copy, PartialEq)]
    enum Behaviour {
        Normal,
        /// GetSnapshotUri answers ter:ActionNotSupported
        NoSnapshot,
    }

    /// A fake ONVIF camera on 127.0.0.1: device + media services (WS-Security digest checked) and a JPEG
    /// behind HTTP Digest auth.
    fn fake_camera(b: Behaviour) -> SocketAddr {
        use axum::extract::State;
        use axum::http::{header, HeaderMap, StatusCode};
        use axum::response::{IntoResponse, Response};
        use axum::routing::{get, post};
        #[derive(Clone)]
        struct St {
            addr: Arc<Mutex<String>>,
            b: Behaviour,
            jpeg: Arc<Vec<u8>>,
        }
        fn fault(code: &str, text: &str) -> Response {
            let xml = format!(
                "<?xml version=\"1.0\"?><env:Envelope xmlns:env=\"http://www.w3.org/2003/05/soap-envelope\" xmlns:ter=\"http://www.onvif.org/ver10/error\">\
                 <env:Body><env:Fault><env:Code><env:Value>env:Sender</env:Value><env:Subcode><env:Value>{code}</env:Value></env:Subcode></env:Code>\
                 <env:Reason><env:Text xml:lang=\"en\">{text}</env:Text></env:Reason></env:Fault></env:Body></env:Envelope>"
            );
            (StatusCode::BAD_REQUEST, xml).into_response()
        }
        fn authorised(body: &str) -> bool {
            let (Some(user), Some(digest), Some(nonce), Some(created)) = (
                tag_text(body, "Username", 0),
                tag_text(body, "Password", 0),
                tag_text(body, "Nonce", 0),
                tag_text(body, "Created", 0),
            ) else {
                return false;
            };
            let Ok(nonce) = base64::engine::general_purpose::STANDARD.decode(nonce) else { return false };
            user == USER && digest == password_digest(&nonce, &created, PASSWORD)
        }
        async fn device(State(s): State<St>, body: String) -> Response {
            if !authorised(&body) {
                return fault("ter:NotAuthorized", "Sender not Authorized");
            }
            let a = s.addr.lock().unwrap().clone();
            format!(
                "<s:Envelope xmlns:s=\"http://www.w3.org/2003/05/soap-envelope\"><s:Body><tds:GetCapabilitiesResponse xmlns:tds=\"x\" xmlns:tt=\"y\"><tds:Capabilities>\
                 <tt:Device><tt:XAddr>http://{a}/device</tt:XAddr></tt:Device><tt:Media><tt:XAddr>http://{a}/media</tt:XAddr></tt:Media>\
                 </tds:Capabilities></tds:GetCapabilitiesResponse></s:Body></s:Envelope>"
            )
            .into_response()
        }
        async fn media(State(s): State<St>, body: String) -> Response {
            if !authorised(&body) {
                return fault("ter:NotAuthorized", "Sender not Authorized");
            }
            let a = s.addr.lock().unwrap().clone();
            if body.contains("GetProfiles") {
                "<s:Envelope xmlns:s=\"x\"><s:Body><trt:GetProfilesResponse xmlns:trt=\"x\" xmlns:tt=\"y\">\
                 <trt:Profiles token=\"small\" fixed=\"true\"><tt:Name>sub</tt:Name><tt:VideoEncoderConfiguration><tt:Resolution><tt:Width>640</tt:Width><tt:Height>360</tt:Height></tt:Resolution></tt:VideoEncoderConfiguration></trt:Profiles>\
                 <trt:Profiles token=\"big\" fixed=\"true\"><tt:Name>main</tt:Name><tt:VideoSourceConfiguration><tt:Bounds width=\"1920\" height=\"1080\"/></tt:VideoSourceConfiguration><tt:VideoEncoderConfiguration><tt:Resolution><tt:Width>1920</tt:Width><tt:Height>1080</tt:Height></tt:Resolution></tt:VideoEncoderConfiguration></trt:Profiles>\
                 </trt:GetProfilesResponse></s:Body></s:Envelope>"
                    .into_response()
            } else if body.contains("GetSnapshotUri") {
                if s.b == Behaviour::NoSnapshot {
                    return fault("ter:ActionNotSupported", "Optional Action Not Implemented");
                }
                if !body.contains(">big<") {
                    return fault("ter:InvalidArgVal", "wrong profile");
                }
                format!(
                    "<s:Envelope xmlns:s=\"x\"><s:Body><trt:GetSnapshotUriResponse xmlns:trt=\"x\" xmlns:tt=\"y\"><trt:MediaUri><tt:Uri>http://{a}/snap.jpg?channel=1&amp;x=2</tt:Uri></trt:MediaUri></trt:GetSnapshotUriResponse></s:Body></s:Envelope>"
                )
                .into_response()
            } else {
                fault("ter:ActionNotSupported", "unknown")
            }
        }
        async fn snap(State(s): State<St>, uri: axum::http::Uri, h: HeaderMap) -> Response {
            let challenge = (
                StatusCode::UNAUTHORIZED,
                [(
                    header::WWW_AUTHENTICATE,
                    "Digest realm=\"cam\", qop=\"auth\", nonce=\"dcd98b7102dd2f0e\", opaque=\"op\", algorithm=MD5",
                )],
            );
            let Some(a) = h.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) else {
                return challenge.into_response();
            };
            let p = challenge_params(a.strip_prefix("Digest ").unwrap_or(""));
            let target = uri.path_and_query().map(|p| p.as_str().to_string()).unwrap_or_default();
            let ha1 = md5_hex(&format!("{USER}:cam:{PASSWORD}"));
            let ha2 = md5_hex(&format!("GET:{target}"));
            let want = md5_hex(&format!(
                "{ha1}:dcd98b7102dd2f0e:{}:{}:auth:{ha2}",
                p.get("nc").cloned().unwrap_or_default(),
                p.get("cnonce").cloned().unwrap_or_default()
            ));
            if p.get("username").map(String::as_str) == Some(USER)
                && p.get("uri") == Some(&target)
                && p.get("nc").map(String::as_str) == Some("00000001")
                && p.get("response") == Some(&want)
            {
                ([(header::CONTENT_TYPE, "image/jpeg")], s.jpeg.to_vec()).into_response()
            } else {
                challenge.into_response()
            }
        }
        let img = image::GrayImage::from_fn(64, 48, |x, y| image::Luma([(x * 3 + y * 2) as u8]));
        let mut jpeg = vec![];
        image::DynamicImage::ImageLuma8(img).write_to(&mut std::io::Cursor::new(&mut jpeg), image::ImageFormat::Jpeg).unwrap();
        let st = St { addr: Arc::new(Mutex::new(String::new())), b, jpeg: Arc::new(jpeg) };
        let (tx, rx) = std::sync::mpsc::channel();
        let st2 = st.clone();
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
            rt.block_on(async move {
                let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let a = l.local_addr().unwrap();
                *st2.addr.lock().unwrap() = a.to_string();
                tx.send(a).unwrap();
                let app = axum::Router::new()
                    .route("/device", post(device))
                    .route("/media", post(media))
                    .route("/snap.jpg", get(snap))
                    .with_state(st2);
                axum::serve(l, app).await.unwrap();
            });
        });
        rx.recv().unwrap()
    }

    fn info(name: &str, onvif: Option<String>, password: &str, capture: CaptureMode) -> CamInfo {
        let camera = Camera {
            name: name.into(),
            url: "rtsp://127.0.0.1:1/x".into(),
            onvif: None,
            user: Some(USER.into()),
            password: Some(password.into()),
            look_every: None,
            weight: 1.0,
            record: false,
            live: false,
            encode: false,
            colour: false,
            motion_mask: vec![],
            safety: None,
            iogp: None,
        };
        CamInfo::new(&camera, onvif, capture)
    }

    fn no_rtsp() -> Result<Vec<GrayFrame>, CaptureError> {
        Err(CaptureError::Rtsp("connection refused".into()))
    }

    #[test]
    fn happy_path_grabs_frames_at_the_requested_size() {
        let a = fake_camera(Behaviour::Normal);
        let cam = info("t-happy", Some(format!("http://{a}/device")), PASSWORD, CaptureMode::Auto);
        let g = grab_with(&cam, CaptureMode::Auto, (64, 48), 2, Duration::from_millis(10), &no_rtsp).unwrap();
        let fr = g.frames.as_ref().unwrap();
        assert_eq!(fr.len(), 2);
        assert!(fr.iter().all(|f| (f.w, f.h) == (64, 48) && f.data.len() == 64 * 48));
        assert_eq!(g.used, SourceUsed::Onvif { w: 64, h: 48 });
        assert_eq!(describe(&g), "onvif 64×48");
        // a different size is resized and says so
        let g = grab_with(&cam, CaptureMode::Onvif, (32, 24), 2, Duration::from_millis(1), &no_rtsp).unwrap();
        assert!(g.frames.unwrap().iter().all(|f| (f.w, f.h) == (32, 24)));
        assert!(g.note.contains("resized"), "{}", g.note);
    }

    #[test]
    fn action_not_supported_falls_through_to_stream() {
        let a = fake_camera(Behaviour::NoSnapshot);
        let cam = info("t-nosnap", Some(format!("http://{a}/device")), PASSWORD, CaptureMode::Auto);
        let e = grab_with(&cam, CaptureMode::Onvif, (64, 48), 1, Duration::ZERO, &no_rtsp).unwrap_err();
        assert!(matches!(e, CaptureError::Onvif(OnvifError::NotSupported(_))), "{e:?}");
        let g = grab_with(&cam, CaptureMode::Auto, (64, 48), 1, Duration::ZERO, &no_rtsp).unwrap();
        assert!(g.frames.is_none());
        assert_eq!(g.used, SourceUsed::Stream);
        assert!(g.note.contains("not supported"), "{}", g.note);
        assert!(describe(&g).starts_with("stream ("));
        // and with a working RTSP source Auto uses it, remembering why ONVIF was skipped
        let ok = || Ok(vec![GrayFrame { w: 1280, h: 720, data: vec![0; 1280 * 720] }]);
        let g = grab_with(&cam, CaptureMode::Auto, (1280, 720), 1, Duration::ZERO, &ok).unwrap();
        assert_eq!(describe(&g).split(" (").next().unwrap(), "rtsp 1280×720");
        assert!(describe(&g).contains("snapshot not supported"));
    }

    #[test]
    fn wrong_password_is_an_auth_error() {
        let a = fake_camera(Behaviour::Normal);
        let cam = info("t-badpw", Some(format!("http://{a}/device")), "wrong", CaptureMode::Onvif);
        let e = grab_with(&cam, CaptureMode::Onvif, (64, 48), 1, Duration::ZERO, &no_rtsp).unwrap_err();
        assert!(matches!(e, CaptureError::Onvif(OnvifError::Auth(_))), "{e:?}");
    }

    #[test]
    fn stream_mode_and_unconfigured_onvif() {
        let cam = info("t-stream", None, PASSWORD, CaptureMode::Stream);
        let g = grab_with(&cam, CaptureMode::Stream, (64, 48), 1, Duration::ZERO, &no_rtsp).unwrap();
        assert_eq!(g.used, SourceUsed::Stream);
        assert!(matches!(
            grab_with(&cam, CaptureMode::Onvif, (64, 48), 1, Duration::ZERO, &no_rtsp),
            Err(CaptureError::NotConfigured(_))
        ));
    }

    #[test]
    fn password_digest_vector() {
        // python: base64(sha1(bytes(range(16)) + b"2024-05-06T07:08:09Z" + b"secret"))
        let nonce: Vec<u8> = (0..16).collect();
        assert_eq!(base64::engine::general_purpose::STANDARD.encode(&nonce), "AAECAwQFBgcICQoLDA0ODw==");
        assert_eq!(password_digest(&nonce, "2024-05-06T07:08:09Z", "secret"), "K8N+k9xitbOL0Kty1dVwqUAtz1o=");
        assert_eq!(utc_stamp(1_714_979_289), "2024-05-06T07:08:09Z");
        assert_eq!(utc_stamp(0), "1970-01-01T00:00:00Z");
    }

    fn load_site(extra: &str) -> Result<(crate::site::SiteCfg, Vec<Camera>), String> {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "vg360-snapshot-test-{}-{}",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("site.toml");
        std::fs::write(&p, format!("bundle = \"b\"\n[[camera]]\nname = \"c1\"\nurl = \"rtsp://127.0.0.1/x\"\n{extra}\n"))
            .unwrap();
        let r = crate::site::load(&p).map(|(c, cams, _)| (c, cams));
        let _ = std::fs::remove_dir_all(&dir);
        r
    }

    #[test]
    fn site_toml_capture_and_onvif() {
        let (cfg, cams) = load_site("").unwrap();
        assert_eq!(cfg.cameras[0].capture, CaptureMode::Auto);
        assert!(crate::site::cam_infos(&cfg, &cams)[0].onvif.is_none());
        let (cfg, cams) =
            load_site("capture = \"rtsp\"\nonvif_snapshot = \"http://10.0.0.1:2020/onvif/device_service\"").unwrap();
        assert_eq!(cfg.cameras[0].capture, CaptureMode::Rtsp);
        let i = &crate::site::cam_infos(&cfg, &cams)[0];
        assert_eq!(i.onvif.as_deref(), Some("http://10.0.0.1:2020/onvif/device_service"));
        let e = load_site("onvif_snapshot = \"http://u:p@10.0.0.1/onvif/device_service\"").unwrap_err();
        assert!(e.contains("not in `onvif_snapshot`"), "{e}");
        let e = load_site("onvif_snapshot = \"rtsp://10.0.0.1/x\"").unwrap_err();
        assert!(e.contains("http"), "{e}");
        assert!(load_site("capture = \"onvif\"").is_err());
        assert!(load_site("capture = \"bogus\"").is_err());
    }

    #[test]
    fn xml_helpers_ignore_prefixes() {
        let x = "<a:Profiles token=\"p1\" fixed=\"true\"><b:Width>10</b:Width></a:Profiles>";
        let t = find_tag(x, "Profiles", 0).unwrap();
        assert_eq!(attr(t.open, "token").as_deref(), Some("p1"));
        assert_eq!(tag_text(x, "Width", 0).as_deref(), Some("10"));
        assert_eq!(tag_text("<Uri>http://a/?x=1&amp;y=2</Uri>", "Uri", 0).as_deref(), Some("http://a/?x=1&y=2"));
    }
}
