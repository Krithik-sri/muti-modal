# Running VisionGuard360 on a Raspberry Pi 5

`vg360-server` runs on a Raspberry Pi 5. The code has nothing tied to x86. The one native library it
needs, the OpenVINO runtime, has Linux ARM64 builds and is loaded when the server starts. CI builds and
tests the workspace on ARM64 (`aarch64` job).

This page gives the hardware, the camera settings, how to size a box, and how to install `vg360-server`
as a service.

> **Status.** The camera counts below are estimates from the models' size and the Pi 5's CPU. They
> have not been measured on a Pi yet. Measure your own box first ([Size it](#size-it-measure-dont-guess))
> before you order in volume.

- [Hardware](#hardware)
- [Where it can go on a rig](#where-it-can-go-on-a-rig)
- [Cameras](#cameras)
- [Size it: measure, don't guess](#size-it-measure-dont-guess)
- [Install](#install)
- [site.toml for a Pi](#sitetoml-for-a-pi)
- [Run it as a service](#run-it-as-a-service)
- [Check it](#check-it)
- [Calibration on a Pi](#calibration-on-a-pi)
- [Troubleshooting](#troubleshooting)

## Hardware

| item | spec | why |
|---|---|---|
| board | **Raspberry Pi 5, 8 GB**. Use 16 GB if you'll calibrate on the Pi with 5+ cameras | 4 × Cortex-A76 at 2.4 GHz; OpenVINO's ARM64 CPU build |
| cooling | official Active Cooler, or a case with a fan | under sustained load an uncooled Pi 5 throttles, which shows up as dropped frames |
| power | official 27 W USB-C supply (5 V / 5 A) | the NVMe drive and USB devices need it; weaker supplies limit USB current |
| storage | **NVMe SSD, 256–512 GB**, on an M.2 HAT+; boot from NVMe | the evidence log, snapshots and calibration history are written all the time: SD cards wear out, and a corrupt evidence log defeats its purpose |
| SD card | 32 GB, A2 | recovery only |
| clock battery | rechargeable ML-2020 cell on the Pi 5's RTC connector | evidence timestamps stay right when NTP is unreachable |
| network | onboard Gigabit Ethernet, on the camera VLAN; Wi-Fi and Bluetooth off | camera streams in, console (TLS) out |
| UPS | small UPS, or a UPS HAT with a shutdown signal | a clean shutdown never cuts an evidence write in half |
| enclosure | DIN-rail or rack enclosure, ventilated | see below |

One Pi runs one `vg360-server`. For more cameras than one box can carry, add boxes; each has its own
site file, users and evidence log.

## Where it can go on a rig

- **Not in a hazardous area.** A Raspberry Pi is not ATEX/IECEx certified. Install it in a safe area
  (control room, LER, non-classified equipment room), or inside a certified enclosure (purged/pressurised
  or flameproof) where the area classification requires it. The cameras stay on deck; only the network
  reaches the Pi.
- **Temperature.** Plan for 0–50 °C ambient. GCC outdoor summer temperatures are above that, so the box
  needs an air-conditioned room or a cooled cabinet.
- **Vibration.** Use an NVMe drive (no moving parts) and a screwed-down mount.

## Cameras

| setting | value |
|---|---|
| protocol | RTSP (`url = "rtsp://…"`), or ONVIF discovery (`onvif = "host"`) |
| stream | the camera's **substream**: 640 × 360 or 704 × 576 |
| codec | **H.265 if the camera offers it.** The Pi 5 decodes H.265 in hardware but has **no H.264 hardware decoder**, so each H.264 stream is decoded on the CPU. H.264 substreams work; full-HD H.264 main streams will use up the CPU before the models do. |
| camera frame rate | 10–15 fps; the server only analyses `fps` frames a second per camera (2–5) and drops the rest |
| calibration | AprilTags of at least 30 px in the image; each camera shares at least 2 tags with a neighbour (see [calibration](calibration.md)) |

## Size it: measure, don't guess

The analytics engine handles one frame at a time for all cameras, so the box's capacity is set by how
long one frame takes (`timing.total_ms`):

```
cameras × fps  ≤  0.7 × 1000 / total_ms
```

The 0.7 leaves headroom for decoding, the console and the guard. Example: if a frame takes 60 ms, the
box can analyse about 11 frames a second, so 5 cameras at 2 fps or 2 cameras at 5 fps.

Measure `total_ms` on your Pi with a frame from one of your cameras:

```bash
vg360-server frame --bundle /opt/vg360/bundle --threads 3 snapshot.jpg | grep -A8 '"timing"'
```

When the site is running, the Live page and `GET /api/live` show each camera's `ms` per frame.
Decoding is not counted in `total_ms`: watch the CPU with `htop` too. If it stays above about 80 %,
lower `fps`, use substreams, or move cameras to H.265.

Rough expectations, until measured:

| setup | at 2 fps | at 5 fps |
|---|---|---|
| Pi 5, H.265 substreams | 4–6 cameras | 2–3 cameras |
| Pi 5, H.264 substreams | 3–4 cameras | 1–2 cameras |
| Pi 5, H.264 1080p main streams | 1 camera | not recommended |
| Pi 4, 8 GB | 1–2 cameras | not recommended |

If a box falls short, INT8 versions of the models roughly double model speed on ARM. Quantising
changes the models, though: re-run each model's validation and check its MCC against the FP32 model
before shipping it. The rule gate uses those MCC values.

## Install

On Raspberry Pi OS **Lite, 64-bit** (Debian Trixie), headless, booted from the NVMe drive:

```bash
# 1. system packages: GStreamer (cameras, including the v4l2codecs hardware H.265 decoder), build tools
sudo apt-get update
sudo apt-get install -y build-essential pkg-config git curl python3-venv chrony htop \
     libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
     gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad \
     gstreamer1.0-libav gstreamer1.0-tools

# 2. a service user and the folders
sudo useradd --system --home /var/lib/vg360 --create-home --shell /usr/sbin/nologin vg360
sudo mkdir -p /opt/vg360/bin /opt/vg360/bundle /opt/vg360/rules
sudo chown -R vg360:vg360 /opt/vg360

# 3. OpenVINO's runtime for ARM64 (the server loads libopenvino_c.so from here)
sudo python3 -m venv /opt/vg360/openvino
sudo /opt/vg360/openvino/bin/pip install openvino
OV_LIBS=$(/opt/vg360/openvino/bin/python -c "import openvino, os; print(os.path.join(os.path.dirname(openvino.__file__), 'libs'))")
echo "$OV_LIBS"            # goes into the service file below
/opt/vg360/openvino/bin/python -c "import openvino; print(openvino.Core().available_devices)"   # ['CPU']

# 4. build vg360-server on the Pi (Rust from rustup; a first build takes 20–40 minutes)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
. "$HOME/.cargo/env"
git clone https://github.com/dhaneshkk/muti-modal && cd muti-modal
cargo build --release -p vg360-server
cargo build --release -p vg360-calib          # the calibration tool (optional on the Pi, see below)
sudo install -m 755 target/release/vg360-server target/release/vg360-calib /opt/vg360/bin/

# 5. the model bundle from the notebook (vg360_bundle.zip)
sudo -u vg360 unzip vg360_bundle.zip -d /opt/vg360/bundle
```

To build on another machine instead, use any ARM64 Linux box with the same packages (a GitHub
`ubuntu-24.04-arm` runner, an ARM cloud VM) and copy `target/release/vg360-server` (and `vg360-calib`) across. Cross-compiling
from x86 also works, but it needs the ARM64 GStreamer development files in a sysroot, so a native ARM64
build is simpler.

Users and TLS are set up as on any site ([administrator guide](administrator.md#users-roles-and-api-keys)):

```bash
sudo -u vg360 /opt/vg360/bin/vg360-server user add --users /opt/vg360/users.json --name ana --role admin   # asks for the password
```

## site.toml for a Pi

What differs from the [administrator guide](administrator.md#the-site-file):

```toml
name = "Desert Rig 7 - box A"
bundle = "bundle"
threads = 3                  # OpenVINO threads: leave one core for decoding, the console and the guard
fps = 2.0                    # analysed frames per camera per second; raise only after measuring
state_dir = "/var/lib/vg360/state"

[http]
addr = "0.0.0.0:8443"
users = "users.json"
tls_self_signed = true
tls_names = ["rig7-vg360-a.local", "10.0.0.21"]

[decode]
decoder = "auto"             # lets GStreamer pick the Pi 5's hardware H.265 decoder (see Check it)
width = 640                  # multiples of 32, close to the substream's size
height = 352

[alerts]
jsonl = "/var/lib/vg360/alerts.jsonl"

[[camera]]
name = "CAM-01"
url = "rtsp://user:pass@10.0.20.11:554/Streaming/Channels/102"   # the substream
```

Keep `state_dir`, `alerts.jsonl` and the evidence spool on the NVMe drive (`/var/lib/vg360`).

## Run it as a service

`deploy/raspberry-pi/vg360.service` in the repository:

```ini
[Unit]
Description=VisionGuard360 site server
Wants=network-online.target time-sync.target
After=network-online.target time-sync.target

[Service]
User=vg360
Group=vg360
WorkingDirectory=/opt/vg360
# OpenVINO's ARM64 runtime: the path printed by step 3 of the install
Environment=LD_LIBRARY_PATH=/opt/vg360/openvino/lib/python3.13/site-packages/openvino/libs
# prefer the Pi 5's hardware H.265 decoder when GStreamer has a choice
Environment=GST_PLUGIN_FEATURE_RANK=v4l2slh265dec:MAX
ExecStart=/opt/vg360/bin/vg360-server run --config /opt/vg360/site.toml
Restart=always
RestartSec=5
# give evidence writes time to finish on stop
TimeoutStopSec=30
LimitNOFILE=65536
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true
ReadWritePaths=/var/lib/vg360 /opt/vg360
SupplementaryGroups=video

[Install]
WantedBy=multi-user.target
```

```bash
sudo install -m 644 deploy/raspberry-pi/vg360.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now vg360
journalctl -u vg360 -f
```

`SupplementaryGroups=video` gives access to the hardware decoder. To serve on port 443 instead of 8443,
add `AmbientCapabilities=CAP_NET_BIND_SERVICE`.

Lock the box down:

```bash
sudo apt-get install -y ufw
sudo ufw default deny incoming
sudo ufw allow 8443/tcp           # the console and the API
sudo ufw allow from 10.0.0.0/24 to any port 22 proto tcp   # SSH from the admin network only, keys only
sudo ufw enable
sudo rfkill block wifi bluetooth
```

## Check it

1. **OpenVINO is found.** `journalctl -u vg360` shows the bundle loading. If it doesn't, the error
   names the library it could not find: fix `LD_LIBRARY_PATH` in the service file.
2. **Hardware H.265 decoding is used** (H.265 cameras only):

   ```bash
   gst-inspect-1.0 v4l2slh265dec | head -3     # the decoder exists
   GST_DEBUG=decodebin3:4 GST_PLUGIN_FEATURE_RANK=v4l2slh265dec:MAX \
     gst-launch-1.0 -q uridecodebin uri=rtsp://… ! fakesink 2>&1 | grep -m3 -i v4l2sl
   ```

   With hardware decoding, `htop` shows each H.265 camera costing a few percent of one core. Software
   decoding costs much more.
3. **Throughput.** On the Live page every camera updates at about `fps`, and `ms` stays below
   `0.7 × 1000 / (cameras × fps)`.
4. **Temperature.** `vcgencmd measure_temp` stays under about 75 °C, and `vcgencmd get_throttled` prints
   `throttled=0x0`.
5. **Time.** `chronyc tracking` is synchronised. Evidence timestamps depend on it.

Leave the first box running for a week before ordering more. Check the frames analysed against
the frames expected, the temperature at the hottest time of day, and whether lens health stays OK at
night.

## Calibration on a Pi

`vg360-calib` runs on the Pi, but it is slower than on a laptop: expect minutes rather than seconds for
three cameras (the multi-pass AprilTag detection and the bundle adjustment are the heavy parts), and it
competes with the analytics for the CPU. The simplest split:

1. Take the snapshots on the Pi, from the substream or (better, more pixels per tag) the main stream,
   about 9 frames a few seconds apart, one folder per camera named after its GA `camera_id`:

   ```bash
   mkdir -p snapshots/CAM-01
   gst-launch-1.0 -q -e uridecodebin uri=rtsp://…/Channels/101 ! videoconvert ! videorate \
     ! video/x-raw,framerate=1/3 ! pngenc ! multifilesink location=snapshots/CAM-01/frame_%02d.png &
   sleep 28; kill -INT %1        # about 9 frames, 3 s apart
   ```

2. Calibrate them on a laptop, `vg360-calib calibrate --ga ga_deck.json --frames snapshots/ --out calib/`,
   and copy `calib/` back to the Pi (the `[calibration] dir` of the site file).
3. Check the overlays and confirm each camera in the console as usual ([calibration](calibration.md)).

## Troubleshooting

| symptom | likely cause | fix |
|---|---|---|
| `library loading error … libopenvino_c.so` at start | `LD_LIBRARY_PATH` doesn't point at OpenVINO's `libs` | print the path again (install step 3) and fix the service file |
| cameras update slower than `fps` | the engine is saturated | measure `ms`; lower `fps`, fewer cameras per box, substreams |
| CPU near 100 % but `ms` is low | software decoding of H.264 or main streams | substreams, H.265 on the cameras, check the decoder (Check it, step 2) |
| frame rate drops in the afternoon | thermal throttling | `vcgencmd get_throttled`; better cooling, air-conditioned cabinet |
| evidence times wrong after a power cut | no RTC battery, no NTP | fit the ML-2020 cell; check `chronyc sources` |
| SD card read-only or corrupt | constant writes on SD | boot and store state on NVMe |
