# Troubleshooting

| symptom | cause | what to do |
|---|---|---|
| The server will not start: *the console needs logins: give a users file …* | `[http] users` is missing | create one with `vg360-server user add --users users.json --name … --role admin`, or set `auth = "off"` on a test bench |
| *users.json holds password hashes: make it mode 600* | the users file can be read by others | `chmod 600 users.json` |
| *passwords must be at least 12 characters* | a short password in `user add` | use a longer passphrase |
| *TLS needs both a certificate and a key* | only one of `tls_cert` / `tls_key` given | give both, or use `tls_self_signed = true` |
| *[alerts] shadow: no rule "…"* | a rule id in `shadow` is not in the rule set | correct the id (see **Rules & evidence**) |
| The browser warns about the certificate | a self-signed certificate | compare its SHA-256 fingerprint with the one from your administrator, then accept it, or install a CA certificate |
| *wrong user name or password* | — | check the caps lock; after 5 failures wait a minute |
| *too many failed logins: try again in a minute* | 5 failures in a row for that user | wait 60 s |
| Everyone was signed out | the server restarted (sessions are kept in memory) | sign in again |
| `403` *lacks the Operator role* | your role is too low for that action | ask an admin for the role, or have an operator do it |
| `403` *cross-site request refused* | the request came from another site, or a proxy strips `Origin` | use the console's own address; behind a proxy, pass `Host` and `Origin` through unchanged |
| `401` from the API | no or wrong `Authorization: Bearer` key | create a key with `vg360-server user key`; keys are shown once |
| A rule never sounds; its alerts show **shadow** | it is not armed: no approval, approved by its author, text changed after approval, or MCC below its floor | the reason is on **Rules & evidence**; see [Getting a rule armed](rules-and-approval.md#getting-a-rule-armed) |
| EDGE, LIFT and FALL are always in shadow | they have no MCC until your site validates them | score them on labelled site footage and add them to `validation.json` |
| LIFT never fires | the crane's **suspended load** signal is off, or the camera has no drop zones | set the signal (Live → Site signals, or from the rig system); apply a Rig Twin with *lift* zones |
| FALL never fires | the camera is not deck-calibrated | link it to the twin with `twin_camera` and apply the twin |
| A camera shows **CAMERA MOVED / Paused** and no tracks | the view moved beyond the compensation limits, or is blocked | re-aim it following the guidance; re-capture the reference only after an approved re-aim |
| A camera shows **Compensated** | a small knock; analytics continue | re-aim it when convenient |
| A camera card stays empty | the stream is unreachable or stalled | check `GET /v1/cameras` health, the camera's address and credentials; sources reconnect with backoff |
| Many smoke or fire alerts on steam or flare light | the model sees them as smoke or fire | report the incident ids; keep the rule in shadow (`[alerts] shadow`) until it is retrained and revalidated |

## Windows: DLL search order

On Windows, the server loads GStreamer and OpenVINO DLLs from `PATH`. Put GStreamer's `bin` directory and
OpenVINO's `libs` directory **first** on `PATH`, before anything else. If they are appended to the end, another
DLL with the same name (from an older install, or another program) can be found first, and the server then
exits with status `0xC0000139` (entry point not found) at start-up. Check the order with `where <dll-name>` when
this happens, and move the GStreamer and OpenVINO entries to the front.
