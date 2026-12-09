# Rules, approvals and the MCC gate

VisionGuard360 runs every rule in your iogp-editor export on every camera, but a rule **sounds** an alarm only
when it is **armed**. Every other rule runs in **shadow**: it is evaluated and timed exactly like an armed
rule, and its alerts are recorded as evidence with `armed: false`, but nobody is alarmed. This lets a site
try a new or changed rule on its own cameras before trusting it.

![Rules page](img/05-rules.png)

- [When a rule is armed](#when-a-rule-is-armed)
- [Reading the rules table](#reading-the-rules-table)
- [Getting a rule armed](#getting-a-rule-armed)
- [The site rules](#the-site-rules)
- [Uncertain decisions: hold or raise](#uncertain-decisions-hold-or-raise)
- [Gate modes](#gate-modes)

## When a rule is armed

A rule is armed when **both** of these hold:

1. **Approved** in iogp-editor, with four-eyes sign-off:
   - an approver is recorded (`approved_by`) and is **not** the rule's author;
   - the approved text is the rule's text now: when the export stores the approved text's SHA-256
     (`text_sha256`, which iogp-editor writes), any later edit, even a single word, voids the approval until
     the rule is approved again.
2. **Validated** with an MCC (Matthews correlation coefficient) at or above the floor for its severity:

| severity | tier | MCC floor |
|---|---|---|
| critical | P1 | 0.85 |
| high | P2 | 0.75 |
| medium / low | P3 | 0.60 |

MCC is used because it stays honest when alarms are rare. A rule that never fires, or fires all the time,
scores about 0 however many frames are "correct". It is computed from the rule's confusion matrix on
labelled footage: true alarms (tp), false alarms (fp), missed events (fn) and correct silences (tn).

The site can also force a rule to shadow whatever the gate says (`[alerts] shadow = [...]` in `site.toml`),
for example while a camera is being re-aimed.

## Reading the rules table

| column | shows |
|---|---|
| rule | the rule id from iogp-editor |
| LSR / alert | the IOGP Life-Saving Rule (e.g. *5 Hot Work*) and the alert type |
| severity | critical / high / medium, which sets the MCC floor |
| approval | `v4 by omar · 2026-11-28, author ana` when approved; **draft** when nobody has approved it; **void** when the approval does not count (the approver is the author, or the text changed after approval) |
| MCC (floor) | the validated MCC, with the tier and floor beside it; — when there is no score |
| tp fp fn tn | the confusion matrix behind the MCC |
| gate | **armed**, or **shadow** with every reason, e.g. *approved by its own author (four-eyes); MCC 0.132 below the P2 floor 0.75* |
| policy | what an uncertain decision does: **hold** or **raise** (see below) |
| text | the rule as written in iogp-editor |

The heading shows the gate mode, the SHA-256 of the rule set in use, and where the MCC values come from
("validated on …"). The Overview shows the number of armed rules, e.g. **2/9**. The full gate is written to
the evidence log at every start (`rule-gate`), so you can always show which rules could sound on a given day.

## Getting a rule armed

1. **Author** writes or edits the rule in iogp-editor.
2. **Approver**, a different person, reviews and approves it there. The export then carries the rule's
   `version` (`v`, `author`, `approved_by`, `approved_at`, `text_sha256`).
3. **Validate** it on labelled footage from the site, or on the notebook's held-out test for the rules the
   notebook can score. Record its MCC and confusion matrix in a `validation.json`:

   ```json
   {"validated_on": "Rig 7, cameras 03/05, 2 weeks of labelled clips",
    "rules": {"HELMET_RA": {"mcc": 0.81, "cm": [41, 6, 4, 949]}}}
   ```

   The training notebook writes one of these into the bundle automatically, with the per-rule MCC of the
   whole system on its synthetic held-out test.

   Rules the notebook cannot score (EDGE, LIFT, FALL, PHONE_RA) have no entry until a site adds one. For
   `PHONE_RA`, `vg360-server tune-scored --labels review.jsonl --validation validation.json` tunes the
   phone threshold on part of your labelled clips and records the MCC measured on the rest (see the
   README, *Phone possession: threshold and validation*).
4. **Deploy**: the administrator points `[rules] config` at the new export and `[rules] validation` at the
   scores (see the [Administrator guide](administrator.md#rules-and-the-gate)), then restarts the server.
   The Rules page shows the new state.

A rule whose MCC drops below its floor in a later validation goes back to shadow at the next start.

## The site rules

| rule | raises | when | severity | policy |
|---|---|---|---|---|
| `HELMET_RA` | work-authorisation | a worker in a **restricted area** without a hard hat for 3 s | high | hold |
| `VEST_RA` | work-authorisation | … without a hi-vis vest for 3 s | high | hold |
| `GOGGLES_RA` | work-authorisation | … without goggles for 3 s | high | hold |
| `NEAR_FORKLIFT` | line of fire | a worker within 4 m of a forklift for 2 s | high | raise |
| `FIRE_DECK` | hot work | flame in the **exclusion zone** for 1 s | critical | raise |
| `SMOKE_DECK` | hot work | smoke in the exclusion zone for 1 s | high | raise |
| `EDGE` | working at height | a worker within 1 m of a **height zone** (the twin's *height* zones) | critical | raise |
| `LIFT` | line of fire | a worker in a **drop zone** (the twin's *lift* zones) for 3 s while the **suspended load** signal is on | critical | raise |
| `FALL` | person down | a fallen person in a **walkway** for 2 s | high | raise |

How some of these are measured:

- **PPE**: each tracked person's colour crop is classified for hard hat, vest and goggles as *yes*, *no* or
  *unknown*. The hard-hat result is also checked against a detected hard hat over the head. When the two
  disagree, or the head is hidden (by pipework, for example), it is *unknown*. Goggles are *unknown* whenever
  the head is not visible.
- **near**: on deck-calibrated cameras, distances are measured on the deck in metres. Elsewhere they use the
  camera's pixels per metre. "Near a zone" means inside the zone grown by the rule's distance.
- **FALL**: needs a deck-calibrated camera. A person counts as *down* when the head is below 0.8 m and the
  body is tilted more than 60°. A fall is confirmed after 1 s down, but only if the same person was standing
  (head above 1.2 m) within the 4 s before, so someone lying down to work under equipment is not a fall. The
  fall is released after three standing measurements.
- **EDGE, LIFT and FALL** depend on the deck, zones and site signals, which the synthetic training data
  cannot score. They have no MCC until the site validates them, so they **stay in shadow** until then.

## Uncertain decisions: hold or raise

Every fact behind a decision carries a certificate: how far the box can move, in pixels, before the fact
would change. Facts with a small margin, unknown PPE, or uncertain fire/smoke tiles are **uncertain**. A
decision is **certain** when every way of resolving the uncertain facts gives the same answer. Otherwise the
rule's policy decides:

- **hold**: stay silent until the decision becomes certain. PPE rules use this, because a hidden head should
  not page the control room.
- **raise**: alarm now (fail-safe). Fire, smoke, line-of-fire, edge, lift and fall use this, because a missed
  event costs more than a false alarm.

Alerts show the outcome as `certain`, `deferred_fail_safe` (raised under uncertainty) or `deferred_hold`.

## Gate modes

| `[rules] gate` | a rule sounds when | use |
|---|---|---|
| `approval+mcc` (default) | approved (four eyes, text unchanged) **and** MCC ≥ floor | production |
| `mcc` | MCC ≥ floor | a site whose iogp-editor sign-off is not set up yet |
| `off` | always (except rules forced to shadow) | lab and testing only |
