//! The HTTP side of [`crate::auth`]: the access layer every request passes, the login page, logout,
//! security headers and serving over TLS.
use crate::auth::{self, Auth};
use crate::console::esc;
use crate::{App, AppRef};
use axum::extract::{Extension, Form, Query, Request};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Redirect, Response};
use serde::Deserialize;
use serde_json::json;
use std::path::PathBuf;

/// How the server is reached and who may use it.
pub struct Security {
    pub auth: Auth,
    /// (cert, key) PEM files
    pub tls: Option<(PathBuf, PathBuf)>,
}

impl Security {
    pub fn tls_on(&self) -> bool {
        self.tls.is_some()
    }

    /// One line for the console's settings page and the start-up log.
    pub fn describe(&self) -> String {
        format!(
            "{}; {}",
            if self.auth.enabled() {
                "login required (argon2id passwords, roles viewer < operator < engineer < admin, API keys for /v1)"
            } else {
                "authentication OFF (every request is admin) — lab use only"
            },
            match &self.tls {
                Some((c, _)) => format!("HTTPS (certificate {})", c.display()),
                None => "plain HTTP — put it behind TLS or set [http] tls_*".into(),
            }
        )
    }
}

fn cookie_value<'a>(h: &'a HeaderMap, name: &str) -> Option<&'a str> {
    h.get_all(header::COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(';'))
        .filter_map(|kv| kv.trim().split_once('='))
        .find(|(k, _)| *k == name)
        .map(|(_, v)| v)
}

fn bearer(h: &HeaderMap) -> Option<&str> {
    h.get(header::AUTHORIZATION)?.to_str().ok()?.strip_prefix("Bearer ").map(str::trim)
}

fn hv(h: &HeaderMap, k: header::HeaderName) -> Option<&str> {
    h.get(k).and_then(|v| v.to_str().ok())
}

/// The host the client addressed: `Host` (HTTP/1.1) or the URI authority (HTTP/2 `:authority`).
fn host_of<'a>(h: &'a HeaderMap, uri: &'a axum::http::Uri) -> Option<&'a str> {
    hv(h, header::HOST).or_else(|| uri.authority().map(|a| a.as_str()))
}

fn api_error(code: StatusCode, msg: &str) -> Response {
    let ty = if code == StatusCode::UNAUTHORIZED { "authentication_error" } else { "permission_error" };
    (code, axum::Json(json!({"error": {"message": msg, "type": ty}}))).into_response()
}

fn wants_html(path: &str) -> bool {
    !(path.starts_with("/api/") || path.starts_with("/v1/") || path.ends_with(".js") || path.ends_with(".jpg"))
}

fn headers(r: &mut Response, tls: bool) {
    let h = r.headers_mut();
    h.insert("x-content-type-options", HeaderValue::from_static("nosniff"));
    h.insert("x-frame-options", HeaderValue::from_static("SAMEORIGIN"));
    h.insert("referrer-policy", HeaderValue::from_static("same-origin"));
    h.insert("content-security-policy", HeaderValue::from_static("frame-ancestors 'self'; form-action 'self'; base-uri 'none'"));
    if tls {
        h.insert("strict-transport-security", HeaderValue::from_static("max-age=31536000"));
    }
}

/// Every request: who is asking, may they, same origin for cookie-made changes; audit state changes.
pub async fn layer(Extension(app): Extension<AppRef>, mut req: Request, next: Next) -> Response {
    let tls = app.security.tls_on();
    let (method, path) = (req.method().clone(), req.uri().path().to_string());
    let Some(need) = auth::required(method.as_str(), &path) else {
        let mut r = next.run(req).await;
        headers(&mut r, tls);
        return r;
    };
    let (h, uri) = (req.headers(), req.uri());
    let who = app.security.auth.identify(cookie_value(h, auth::COOKIE), bearer(h));
    let mut r = match who {
        None if method == Method::GET && wants_html(&path) => {
            let next_q: String = url_escape(req.uri().path_and_query().map(|p| p.as_str()).unwrap_or("/"));
            Redirect::to(&format!("/login?next={next_q}")).into_response()
        }
        None => api_error(StatusCode::UNAUTHORIZED, "log in, or send Authorization: Bearer <API key>"),
        Some(w) if !auth::allowed(&w, method.as_str(), need) => {
            api_error(StatusCode::FORBIDDEN, &format!("{} lacks the {need:?} role for {method} {path}", w.name))
        }
        Some(w)
            if method != Method::GET
                && app.security.auth.enabled()
                && !w.bearer
                && !auth::same_origin(host_of(h, uri), hv(h, header::ORIGIN), hv(h, header::REFERER)) =>
        {
            api_error(StatusCode::FORBIDDEN, "cross-site request refused (Origin does not match this server)")
        }
        Some(w) => {
            let audit = method != Method::GET && path != "/v1/chat/completions";
            req.extensions_mut().insert(w.clone());
            let r = next.run(req).await;
            if audit {
                audit_event(&app, &w.name, &format!("{method} {path}"), r.status().as_u16());
            }
            r
        }
    };
    headers(&mut r, tls);
    r
}

pub fn audit_event(app: &App, who: &str, action: &str, status: u16) {
    eprintln!("audit: {who} {action} -> {status}");
    app.evidence.camera_event(
        "console",
        "console-action",
        json!({"t": crate::now(), "user": who, "action": action, "status": status}),
    );
}

fn url_escape(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'/' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// Only this server's own pages are valid targets after login.
fn safe_next(n: Option<&str>) -> String {
    match n {
        Some(p) if p.starts_with('/') && !p.starts_with("//") && !p.contains('\\') && !p.starts_with("/login") => p.into(),
        _ => "/".into(),
    }
}

#[derive(Deserialize)]
pub struct NextQ {
    next: Option<String>,
}

fn login_page(next: &str, error: Option<&str>, site: &str) -> Response {
    let err = error.map(|e| format!(r#"<p class="pill bad">{}</p>"#, esc(e))).unwrap_or_default();
    let html = format!(
        r#"<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>VisionGuard360 · sign in</title><link rel="stylesheet" href="/app.css"></head><body class="login">
<main><form class="card login" method="post" action="/login">
<div class="brand"><span class="mark">VG</span>VisionGuard360<small>{site}</small></div>
<h1>Sign in</h1>{err}
<label>User <input name="user" autocomplete="username" required autofocus></label>
<label>Password <input name="password" type="password" autocomplete="current-password" required></label>
<input type="hidden" name="next" value="{next}">
<button type="submit">Sign in</button>
<p class="note">Accounts are added on the server: <code>vg360-server user add</code>.</p>
</form></main></body></html>"#,
        site = esc(site),
        next = esc(next)
    );
    ([(header::CONTENT_TYPE, "text/html; charset=utf-8"), (header::CACHE_CONTROL, "no-store")], html).into_response()
}

pub async fn login_get(Extension(app): Extension<AppRef>, Query(q): Query<NextQ>) -> Response {
    if !app.security.auth.enabled() {
        return Redirect::to("/").into_response();
    }
    let site = app.site.lock().unwrap().name.clone();
    login_page(&safe_next(q.next.as_deref()), None, &site)
}

#[derive(Deserialize)]
pub struct LoginForm {
    user: String,
    password: String,
    next: Option<String>,
}

pub async fn login_post(
    Extension(app): Extension<AppRef>,
    uri: axum::http::Uri,
    headers_in: HeaderMap,
    Form(f): Form<LoginForm>,
) -> Response {
    let next = safe_next(f.next.as_deref());
    let site = app.site.lock().unwrap().name.clone();
    if !auth::same_origin(host_of(&headers_in, &uri), hv(&headers_in, header::ORIGIN), hv(&headers_in, header::REFERER)) {
        return api_error(StatusCode::FORBIDDEN, "cross-site login refused");
    }
    let a = app.clone();
    let (user, pw) = (f.user.clone(), f.password);
    let res = tokio::task::spawn_blocking(move || a.security.auth.login(&user, &pw)).await;
    match res {
        Ok(Ok((token, who))) => {
            audit_event(&app, &who.name, "login", 200);
            let mut r = Redirect::to(&next).into_response();
            r.headers_mut().insert(header::SET_COOKIE, HeaderValue::from_str(&app.security.auth.cookie(&token)).unwrap());
            r
        }
        Ok(Err(e)) => {
            audit_event(&app, &f.user, "login failed", 401);
            let mut r = login_page(&next, Some(&e), &site);
            *r.status_mut() = StatusCode::UNAUTHORIZED;
            r
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

pub async fn logout(Extension(app): Extension<AppRef>, h: HeaderMap) -> Response {
    if let Some(t) = cookie_value(&h, auth::COOKIE) {
        app.security.auth.logout(t);
    }
    let mut r = Redirect::to("/login").into_response();
    r.headers_mut().insert(header::SET_COOKIE, HeaderValue::from_str(&app.security.auth.clear_cookie()).unwrap());
    r
}

/// Serve `app` on `addr`, over TLS when configured.
pub fn serve(router: axum::Router, addr: &str, tls: Option<(PathBuf, PathBuf)>) -> Result<(), String> {
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().map_err(|e| e.to_string())?;
    rt.block_on(async {
        let sa: std::net::SocketAddr = tokio::net::lookup_host(addr)
            .await
            .map_err(|e| format!("{addr}: {e}"))?
            .next()
            .ok_or_else(|| format!("{addr}: no address"))?;
        let handle = axum_server::Handle::new();
        let h2 = handle.clone();
        tokio::spawn(async move {
            let _ = tokio::signal::ctrl_c().await;
            h2.graceful_shutdown(Some(std::time::Duration::from_secs(5)));
        });
        let svc = router.into_make_service();
        let pages = "console /, /live, /rules, /twin, /settings; API /v1/chat/completions, /v1/models, /v1/cameras";
        match tls {
            Some((c, k)) => {
                let _ = rustls::crypto::ring::default_provider().install_default();
                let cfg = axum_server::tls_rustls::RustlsConfig::from_pem_file(&c, &k)
                    .await
                    .map_err(|e| format!("TLS {} / {}: {e}", c.display(), k.display()))?;
                eprintln!("vg360-server on https://{addr}  ({pages})");
                axum_server::bind_rustls(sa, cfg).handle(handle).serve(svc).await.map_err(|e| e.to_string())
            }
            None => {
                eprintln!("vg360-server on http://{addr}  ({pages})");
                axum_server::bind(sa).handle(handle).serve(svc).await.map_err(|e| e.to_string())
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn next_is_local_only() {
        assert_eq!(safe_next(Some("/live")), "/live");
        assert_eq!(safe_next(Some("//evil.example/x")), "/");
        assert_eq!(safe_next(Some("https://evil.example")), "/");
        assert_eq!(safe_next(Some("/\\evil")), "/");
        assert_eq!(safe_next(None), "/");
        let mut h = HeaderMap::new();
        h.insert(header::COOKIE, HeaderValue::from_static("a=1; vg360_session=abc; b=2"));
        assert_eq!(cookie_value(&h, auth::COOKIE), Some("abc"));
    }
}
