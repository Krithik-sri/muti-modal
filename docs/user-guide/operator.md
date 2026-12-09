# Operator guide

This guide is for the control room: watching the cameras, responding to alerts and handling camera-guard
alarms. You need a **viewer** account to watch and an **operator** account to change anything (site signals,
guard references). Your administrator creates accounts (see the [Administrator guide](administrator.md#users-roles-and-api-keys)).

- [Signing in and out](#signing-in-and-out)
- [The pages](#the-pages)
- [Overview](#overview)
- [Live](#live)
- [Responding to an alert](#responding-to-an-alert)
- [Camera-guard alarms: when a camera is moved](#camera-guard-alarms-when-a-camera-is-moved)
- [Calibration health](#calibration-health)
- [Site signals](#site-signals)
- [Rules & evidence](#rules--evidence)
- [What a viewer sees](#what-a-viewer-sees)

## Signing in and out

Open the console address your administrator gave you, for example `https://rig7-vg360.local:8443`. If
your browser warns about the certificate, the site may be using its own self-signed certificate. Ask your
administrator to confirm the certificate fingerprint before you accept it.

![Sign-in page](img/01-sign-in.png)

- Enter your user name and password and press **Sign in**. You return to the page you first asked for.
- A wrong password is refused after a one-second pause. Five wrong passwords in a row lock that user name
  for a minute: "too many failed logins: try again in a minute".
- Sessions last 12 hours. **Sign out** (top right, next to your name and role) ends the session at once.
  Sign out on shared control-room PCs at shift change.

![A refused sign-in](img/02-sign-in-failed.png)

## The pages

The bar at the top of every page holds five pages. On the right are the site name, the number of
camera-guard alarms (a red pill when there are any), and your name with your role.

| page | use it to |
|---|---|
| **Overview** | see every camera at a glance, the guard alarms, and the latest alerts |
| **Live** ● | watch the cameras with the analytics drawn on them; set site signals |
| **Rules & evidence** | see which rules sound and why; open alert snapshots and their proofs |
| **Site twin** | see the rig model and camera layout (engineers apply changes) |
| **Calibration** | each camera's calibration, its state and the deck coverage (engineers confirm; see [Camera calibration](calibration.md)) |
| **Settings** | cameras, camera guard, access, endpoints |

The dot after **Live** means the cameras are streaming.

## Overview

![Overview](img/03-overview.jpg)

From top to bottom:

1. **Live banner**: how many cameras are streaming and how many alerts have been raised since the server
   started. *Open live console →* goes to the Live page.
2. **Key figures**:
   - **cameras**, and how many have a deck calibration (positions in metres on the rig);
   - **camera-guard alarms**, and how many cameras are paused;
   - **alerts since start**;
   - **IOGP rules armed**: for example *2/9* means 2 of the 9 rules can raise an alarm, and the other 7
     run in shadow. See [Rules, approvals and the MCC gate](rules-and-approval.md).
3. **Guard alarm banner** (red, only when a camera has moved or is blocked): which camera, what happened,
   and how to put it back. See [below](#camera-guard-alarms-when-a-camera-is-moved).
4. **Camera cards**: latest frame, guard state (POSITION CORRECT / CAMERA MOVED / …), alignment (Aligned,
   Compensated, Paused), frames per second, processing time and tracked objects. The chips show how many
   alerts each rule has open on that camera. Click a card to open Live.
5. **Alert feed**: the latest 12 alerts with time, rule, camera, subject and alert type. Each alert is
   marked **armed** (sounded) or **shadow** (recorded only). *snapshot* opens the JPEG kept as evidence, and
   the code beside it is the start of its SHA-256 fingerprint. *All evidence →* goes to Rules & evidence.

## Live

![Live](img/04-live.jpg)

Each camera shows its newest frame, at up to 4 updates a second, with the analytics drawn on top:

| drawing | meaning |
|---|---|
| green box | a tracked person |
| amber box | a person inside a zone (the zone name is in the label, e.g. `Deck-East`) |
| yellow dashed box | a person whose hard hat is missing |
| thick red box with **DOWN** | a fallen person (deck-calibrated cameras) |
| blue box | a forklift or another tracked object |
| red square | a fire tile (dashed: uncertain) |
| grey square | a smoke tile (dashed: uncertain) |
| blue dashed outline | where the calibrated view lies after a camera has moved |

The label above a box reads `track id · zone · helmet/vest state · (x, y) m`. The position in metres
appears only on cameras calibrated to the deck through the Site twin:

![A camera with image zones](img/04a-live-camera-image-zones.jpg)

*A camera with zones drawn in its own image (`Deck-East`): `in` is measured in pixels.*

![A deck-calibrated camera](img/04b-live-camera-deck.jpg)

*A camera linked to the Rig Twin: every track carries its deck position in metres, so "within 4 m of a
forklift" or "within 1 m of an edge" means the same thing anywhere in the picture.*

The line under each camera gives the frame rate, the processing time per frame, the number of tracks, the
alignment state and any guard guidance. Operators also see **re-capture guard reference** there (see below).

The **Live alerts** panel on the right fills as alerts arrive, newest first, and keeps the last 40.

## Responding to an alert

An alert comes from a rule written in iogp-editor, for example *"If a worker is in a restricted-area and
does not wear a helmet for at least 3 seconds then VisionGuard raises a high work-authorisation-alert for the
worker."* It is raised only after its condition has held for the rule's time (3 s here). It clears after a
grace period once the condition stops.

1. Check the **armed / shadow** label. *Armed* alerts are the ones your site has approved and validated:
   act on them by your site's procedure (radio the area, stop work, call the permit holder). *Shadow*
   alerts are under evaluation and need no response. They are recorded so that engineers can score the rule.
2. Open the **snapshot** to see the frame the alert was raised on. It is kept unchanged as evidence, and
   its SHA-256 fingerprint is stored with the alert.
3. Use **Live** to see whether the situation is still going on. The alert clears by itself when it stops.
4. If an alert is clearly wrong (for example, smoke on a steam vent), tell your HSE engineer with the
   incident id from Rules & evidence. False alarms count against a rule's MCC and can move it back to shadow.

What triggers each rule is listed in [Rules, approvals and the MCC gate](rules-and-approval.md#the-site-rules).

## Camera-guard alarms: when a camera is moved

Each camera's view is checked against a reference picture taken when it was installed:

- **POSITION CORRECT / Aligned**: analytics as calibrated.
- **CAMERA MOVED / Compensated**: a small knock (up to about 8 % shift, 5° rotation, 6 % zoom). Analytics
  continue with the zones moved to match, but the camera should be put back. On a camera calibrated with
  `vg360-calib`, even a small knock can move its deck positions by more than 10 cm: its calibration then
  becomes INVALID and its zone and distance alerts are muted until an engineer recalibrates it (see
  [Camera calibration](calibration.md#the-calibration-guard)).
- **CAMERA MOVED / Paused**: a bigger move. **No analytics run on this camera** until it is back in
  position, because zones and distances would be wrong. A blocked or lost view pauses it the same way.

![A paused camera on the Overview](img/03a-guard-alarm-card.jpg)

The red banner on the Overview, and the line under the camera on Live, say how to move the view back, for
example *Move view LEFT 14.3 % · Move view UP 5.2 %*. The blue dashed outline shows where the calibrated view
lies now.

![A paused camera on Live](img/04c-live-camera-paused.jpg)

What to do:

1. Treat that camera's area as **unwatched** until the alarm clears, and use another camera or a person.
2. Have the camera re-aimed by following the guidance. The alarm clears once the view matches again.
3. Only if the camera was **deliberately** re-aimed to a new, approved view, an operator presses
   **re-capture guard reference** on Live. The current view then becomes the new reference. The change is
   recorded in the evidence log with your name. Tell the engineer, because zones drawn in the image may need
   redrawing.

## Calibration health

Each camera has a health pill on **Overview**, **Calibration** and **Live**: `OK`, `AUTO_CORRECTING`, or
`NEEDS_ASSISTANCE` followed by a reason such as `MOVED_TOO_FAR`. `AUTO_CORRECTING` needs no action: the system
is handling it. When a camera needs assistance, the pill's note on the Calibration page gives what happened
and the next step.

When any camera needs assistance, a red banner on **Overview** and **Calibration** reads *N cameras need manual
assistance*, with the camera names and a link to the calibration page.

What to do:

1. Read the next step on the pill's note, and follow it if it is something you can do, such as cleaning the
   lens or checking the camera's cable.
2. Otherwise, or if the next step is a calibration step, call an engineer. Keep treating that camera's area as
   unwatched until its pill returns to `OK` or `AUTO_CORRECTING`, as with a camera-guard alarm.

Operators do not confirm calibrations. Only an engineer can (see [Camera calibration](calibration.md#calibration-health)).

## Site signals

Some rules depend on what is happening on the rig, which cameras cannot see. The rig control system can send
these signals, and operators can set them by hand on **Live → Site signals**:

- **suspended load (crane)**: a load is hanging from the crane. With this on, a worker in a drop zone
  (the twin's *lift* zones) for 3 s raises **LIFT** (line of fire, critical).
- **pipe handling**: pipe handling is in progress, for rules that use it.

Switch a signal off when the activity ends. Each change is recorded with your name.

## Rules & evidence

![Rules](img/05-rules.png)

The rules table shows, for every rule, whether it is **armed** or in **shadow** and, if in shadow, why.
[Rules, approvals and the MCC gate](rules-and-approval.md) explains how to read it.

![Evidence](img/06-evidence.png)

Under it, **Evidence** lists the latest 100 incidents. Each row has:

- the incident id (camera, rule, subject and time);
- the proof: the rule text, the objects it was about (`[F=fire_13_20, Z=Deck-All]`), and why it held
  ("the flame is in the exclusion-zone for at least 1 second (held 1.2 s)");
- the snapshot (`jpg`) with its SHA-256 fingerprint.

With vesdb configured, the same incident is written to the tamper-evident evidence log.

## What a viewer sees

Viewers see the same pages, but the site-signal switches are greyed out and there is no re-capture button.
If a viewer tries a change anyway, the server refuses it.

![Live as a viewer](img/09-live-viewer.jpg)
