//! Console login, roles and API keys.
//!
//! * **Users** live in a JSON file (`[http] users = "users.json"`), each with roles and an **argon2id**
//!   password hash; `vg360-server user ...` adds users and API keys. No plain passwords are stored.
//! * **Roles**, each including the ones before it: `viewer` (pages, live view, snapshots), `operator`
//!   (+ site signals, guard reference re-capture), `engineer` (+ apply a Rig Twin), `admin` (everything).
//!   `api` is for machines: `POST /v1/chat/completions` and the read-only `/v1` endpoints.
//! * **Sessions**: a random 256-bit token in an `HttpOnly; SameSite=Strict` cookie (`Secure` with TLS),
//!   12 hours; logout ends it. **API keys**: `Authorization: Bearer <key>`, stored as SHA-256.
//! * **CSRF**: a state-changing request made with the session cookie must carry an `Origin` (or `Referer`)
//!   of this server; bearer-key requests are exempt.
//! * **Brute force**: a failed login waits 1 s; 5 failures in a row lock that user for 60 s.
//! * Every login, logout and state-changing action is logged and, with vesdb, written to the evidence log.
use argon2::password_hash::{rand_core::OsRng, PasswordHash, PasswordHasher, PasswordVerifier, SaltString};
use argon2::Argon2;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Api,
    Viewer,
    Operator,
    Engineer,
    Admin,
}

impl Role {
    pub fn parse(s: &str) -> Result<Role, String> {
        serde_json::from_value(serde_json::Value::String(s.to_lowercase()))
            .map_err(|_| format!("unknown role {s:?} (viewer, operator, engineer, admin, api)"))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UserRec {
    pub name: String,
    pub roles: Vec<Role>,
    /// argon2id PHC string
    pub password_hash: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KeyRec {
    pub name: String,
    pub role: Role,
    /// SHA-256 (hex) of the key
    pub sha256: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct UsersFile {
    #[serde(default)]
    pub users: Vec<UserRec>,
    #[serde(default)]
    pub api_keys: Vec<KeyRec>,
}

/// Who is asking.
#[derive(Clone, Debug)]
pub struct Identity {
    pub name: String,
    pub roles: Vec<Role>,
    /// authenticated with an API key (no CSRF check)
    pub bearer: bool,
}

impl Identity {
    /// Has `need`: admin has everything; staff roles include the ones below them; `api` is separate.
    pub fn can(&self, need: Role) -> bool {
        self.roles.iter().any(|&r| r == Role::Admin || r == need || (need != Role::Api && r != Role::Api && r >= need))
    }
}

fn sha256_hex(b: &[u8]) -> String {
    Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

pub fn random_token() -> String {
    let mut b = [0u8; 32];
    getrandom::fill(&mut b).expect("OS random numbers");
    b.iter().map(|x| format!("{x:02x}")).collect()
}

pub fn hash_password(pw: &str) -> Result<String, String> {
    let salt = SaltString::generate(&mut OsRng);
    Argon2::default().hash_password(pw.as_bytes(), &salt).map(|h| h.to_string()).map_err(|e| e.to_string())
}

impl UsersFile {
    pub fn load(p: &Path) -> Result<UsersFile, String> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if let Ok(m) = std::fs::metadata(p) {
                if m.mode() & 0o077 != 0 {
                    return Err(format!("{} holds password hashes: make it mode 600 (chmod 600)", p.display()));
                }
            }
        }
        let t = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
        serde_json::from_str(&t).map_err(|e| format!("{}: {e}", p.display()))
    }

    pub fn save(&self, p: &Path) -> Result<(), String> {
        let t = serde_json::to_string_pretty(self).unwrap();
        std::fs::write(p, t).map_err(|e| format!("{}: {e}", p.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }

    pub fn set_user(&mut self, name: &str, roles: Vec<Role>, pw: &str) -> Result<(), String> {
        if pw.chars().count() < 12 {
            return Err("passwords must be at least 12 characters".into());
        }
        let rec = UserRec { name: name.into(), roles, password_hash: hash_password(pw)? };
        self.users.retain(|u| u.name != name);
        self.users.push(rec);
        Ok(())
    }

    /// Adds an API key; returns the key (shown once, only its hash is stored).
    pub fn add_key(&mut self, name: &str, role: Role) -> String {
        let key = format!("vg360_{}", random_token());
        self.api_keys.retain(|k| k.name != name);
        self.api_keys.push(KeyRec { name: name.into(), role, sha256: sha256_hex(key.as_bytes()) });
        key
    }
}

struct Session {
    who: Identity,
    expires: Instant,
}

pub struct Auth {
    /// None: authentication off (lab use; every request is an anonymous admin)
    users: Option<UsersFile>,
    sessions: Mutex<HashMap<String, Session>>,
    failures: Mutex<HashMap<String, (u32, Instant)>>,
    pub secure_cookie: bool,
}

pub const COOKIE: &str = "vg360_session";
const SESSION: Duration = Duration::from_secs(12 * 3600);

impl Auth {
    pub fn new(users: Option<UsersFile>, secure_cookie: bool) -> Auth {
        Auth { users, sessions: Mutex::new(HashMap::new()), failures: Mutex::new(HashMap::new()), secure_cookie }
    }

    pub fn enabled(&self) -> bool {
        self.users.is_some()
    }

    /// Password login; returns a session token.
    pub fn login(&self, name: &str, pw: &str) -> Result<(String, Identity), String> {
        let Some(users) = &self.users else { return Err("authentication is off".into()) };
        {
            let f = crate::lk(&self.failures);
            if let Some((n, t)) = f.get(name) {
                if *n >= 5 && t.elapsed() < Duration::from_secs(60) {
                    return Err("too many failed logins: try again in a minute".into());
                }
            }
        }
        let ok = users.users.iter().find(|u| u.name == name).and_then(|u| {
            let h = PasswordHash::new(&u.password_hash).ok()?;
            Argon2::default().verify_password(pw.as_bytes(), &h).ok().map(|_| u.clone())
        });
        match ok {
            Some(u) => {
                crate::lk(&self.failures).remove(name);
                let token = random_token();
                let who = Identity { name: u.name, roles: u.roles, bearer: false };
                self.sessions
                    .lock()
                    .unwrap()
                    .insert(token.clone(), Session { who: who.clone(), expires: Instant::now() + SESSION });
                Ok((token, who))
            }
            None => {
                let mut f = crate::lk(&self.failures);
                let e = f.entry(name.to_string()).or_insert((0, Instant::now()));
                e.0 += 1;
                e.1 = Instant::now();
                drop(f);
                std::thread::sleep(Duration::from_secs(1));
                Err("wrong user name or password".into())
            }
        }
    }

    pub fn logout(&self, token: &str) {
        crate::lk(&self.sessions).remove(token);
    }

    /// The caller, from the session cookie or a bearer API key.
    pub fn identify(&self, cookie: Option<&str>, bearer: Option<&str>) -> Option<Identity> {
        let Some(users) = &self.users else {
            return Some(Identity { name: "anonymous (auth off)".into(), roles: vec![Role::Admin], bearer: false });
        };
        if let Some(k) = bearer {
            let h = sha256_hex(k.as_bytes());
            return users.api_keys.iter().find(|r| r.sha256 == h).map(|r| Identity {
                name: format!("key:{}", r.name),
                roles: vec![r.role],
                bearer: true,
            });
        }
        let t = cookie?;
        let mut s = crate::lk(&self.sessions);
        s.retain(|_, v| v.expires > Instant::now());
        s.get(t).map(|v| v.who.clone())
    }

    pub fn cookie(&self, token: &str) -> String {
        format!(
            "{COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age={}{}",
            SESSION.as_secs(),
            if self.secure_cookie { "; Secure" } else { "" }
        )
    }

    pub fn clear_cookie(&self) -> String {
        format!("{COOKIE}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0{}", if self.secure_cookie { "; Secure" } else { "" })
    }
}

/// The role a request needs (None: public — the login page and the stylesheet).
pub fn required(method: &str, path: &str) -> Option<Role> {
    match (method, path) {
        (_, "/login") | ("GET", "/app.css") => None,
        ("POST", "/logout") => Some(Role::Viewer),
        ("POST", "/v1/chat/completions") => Some(Role::Api),
        ("GET", p) if p.starts_with("/v1/") => Some(Role::Api),
        ("POST", "/api/signals") => Some(Role::Operator),
        ("POST", p) if p.starts_with("/api/cameras/") => Some(Role::Operator),
        ("POST", "/api/twin") => Some(Role::Engineer),
        ("POST", p) if p.starts_with("/api/calibration/") => Some(Role::Engineer),
        ("GET", _) => Some(Role::Viewer),
        _ => Some(Role::Admin),
    }
}

/// Request roles for `/v1` also accept staff: an operator may push frames, a viewer may read models / cameras.
pub fn allowed(who: &Identity, method: &str, need: Role) -> bool {
    who.can(need) || (need == Role::Api && (who.can(Role::Operator) || (method == "GET" && who.can(Role::Viewer))))
}

/// Same-origin check for cookie-authenticated state changes: `Origin` (or `Referer`) host == `Host`.
pub fn same_origin(host: Option<&str>, origin: Option<&str>, referer: Option<&str>) -> bool {
    let Some(host) = host else { return false };
    let src = origin.or(referer).unwrap_or("");
    let h = src.split("://").nth(1).unwrap_or("").split('/').next().unwrap_or("");
    !h.is_empty() && h.eq_ignore_ascii_case(host)
}

/// A self-signed certificate for the site (kept in `<state>/tls`), for rig LANs without a CA.
pub fn self_signed(dir: &Path, names: &[String]) -> Result<(std::path::PathBuf, std::path::PathBuf), String> {
    let (c, k) = (dir.join("cert.pem"), dir.join("key.pem"));
    if c.exists() && k.exists() {
        return Ok((c, k));
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut sans = names.to_vec();
    sans.push("localhost".into());
    let ck = rcgen::generate_simple_self_signed(sans).map_err(|e| e.to_string())?;
    std::fs::write(&c, ck.cert.pem()).map_err(|e| e.to_string())?;
    std::fs::write(&k, ck.key_pair.serialize_pem()).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&k, std::fs::Permissions::from_mode(0o600));
    }
    Ok((c, k))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roles_passwords_keys_and_origin() {
        let mut f = UsersFile::default();
        assert!(f.set_user("ana", vec![Role::Operator], "short").is_err());
        f.set_user("ana", vec![Role::Operator], "correct horse battery").unwrap();
        let key = f.add_key("ingest", Role::Api);
        assert!(!serde_json::to_string(&f).unwrap().contains("correct horse"), "no plain passwords");
        let a = Auth::new(Some(f), true);
        assert!(a.login("ana", "wrong password!!").is_err());
        let (tok, who) = a.login("ana", "correct horse battery").unwrap();
        assert!(who.can(Role::Viewer) && who.can(Role::Operator) && !who.can(Role::Engineer) && !who.can(Role::Api));
        assert_eq!(a.identify(Some(&tok), None).unwrap().name, "ana");
        assert!(a.cookie(&tok).contains("HttpOnly") && a.cookie(&tok).contains("Secure"));
        let k = a.identify(None, Some(&key)).unwrap();
        assert!(k.bearer && k.can(Role::Api) && !k.can(Role::Viewer));
        assert!(a.identify(None, Some("vg360_nope")).is_none());
        a.logout(&tok);
        assert!(a.identify(Some(&tok), None).is_none());
        assert_eq!(required("POST", "/api/twin"), Some(Role::Engineer));
        assert_eq!(required("POST", "/api/calibration/CAM-1/confirm"), Some(Role::Engineer));
        assert_eq!(required("POST", "/api/calibration/runs/X/propose"), Some(Role::Engineer));
        assert_eq!(required("GET", "/api/calibration/runs"), Some(Role::Viewer));
        assert_eq!(required("GET", "/login"), None);
        assert!(allowed(&who, "POST", Role::Api), "an operator may push frames");
        assert!(same_origin(Some("rig7:8443"), Some("https://rig7:8443"), None));
        assert!(!same_origin(Some("rig7:8443"), Some("https://evil.example"), None));
        assert!(!same_origin(Some("rig7:8443"), None, None));
    }
}
