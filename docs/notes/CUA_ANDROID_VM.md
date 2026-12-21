# An Android phone on Isambard (Cuttlefish, rootless) — 2026-12-21

`interaction_gym.cua.adapters.cuttlefish`: an AOSP Android 17 phone (arm64) on a GH200 compute node, no root, as a
CUA adapter for duplex calls. It is the data-mode phone: QEMU's monitor pauses it with its clock (paused 30 s,
Android's uptime and date moved 0.3 s), so simulated time can stop while the models think, as with OSWorld.

## Why this route

| Option | On Isambard? | True pause? |
|---|---|---|
| Android emulator (AndroidWorld's) | no: no Linux arm64 builds any more | no: the guest clock runs on |
| redroid / Waydroid | no: the host kernel has no binder | no |
| **Cuttlefish, QEMU backend** | **yes, rootless** | **yes (QMP stop/cont)** |

crosvm (Cuttlefish's default) is refused on this host ("not supported on this machine"; the kernel has 64 KB pages).

## Layout (`/projects/u6aef/yinhongliu.u6aef/cua/cuttlefish`, ~5 GB)

- `host/` — `cvd-host_package.tar.gz` (aarch64), `img/` — `aosp_cf_arm64_only_phone-img-17174557.zip`, both from
  ci.android.com (`aosp-android-latest-release`, target `aosp_cf_arm64_only_phone-userdebug`, build 17174557;
  URL form `https://ci.android.com/builds/submitted/<bid>/<target>/latest/raw/<file>`; the build API answers 403).
- `cf_sb/` — apptainer sandbox: Debian trixie + Google's `cuttlefish-base` (apt repo
  `https://us-apt.pkg.dev/projects/android-cuttlefish-artifacts`, its postinst scripts fail without root: harmless)
  + `qemu-system-arm qemu-efi-aarch64 adb openssl python3 e2fsprogs`. Built with `apptainer exec --fakeroot --writable
  --cleanenv --env TMPDIR=/tmp,...` (the host's TMPDIR leaks in otherwise). In its `/etc/group`, `cvdnetwork`, `kvm`,
  `render` are gid 0 (the fake root's).
- `fake/cvd` — a copy of the sandbox's bash: `cvd_internal_start` runs the device itself only when its parent is
  called `cvd`.

## What it took (each one a failed launch)

1. `launch_cvd` execs `cvd`, which is not in the host package → the sandbox's `cvd` (Debian libraries).
2. `cvd` refuses without host setup (real supplementary groups) → run as fake root (`--fakeroot`).
3. "VM manager qemu_cli is not supported" → `/usr/lib/cuttlefish-common/bin/capability_query.py` must exist: run
   inside the sandbox, with its QEMU (`--vm_manager=qemu_cli --qemu_binary_dir=/usr/bin`).
4. Tap interfaces (`cvd-mtap-01`, `cvd-etap-01`, `cvd-wtap-01`, `cvd-wifiap-01`) → made inside a private network
   namespace (`--net --network none`): adb goes over vsock, so no network is needed.
5. `/var/tmp/cvd/lock/local-instance-N.lock` must exist (the host service makes them) → bind a directory with them.
6. `--daemon=true`, `--resume=false` (a fresh phone each call).
7. adb: the server runs inside the session on a Unix socket (`ADB_SERVER_SOCKET=localfilesystem:/tmp/adb.sock`);
   the adapter speaks the adb smart-socket protocol to it directly. A socat TCP bridge closed every connection.

## Speeds (compute node, 4 vCPUs, 4 GB)

Boot 16 s (fresh phone + setup ~45 s); QMP screendump 25–230 ms; tap ~50 ms; `input text` ~2 s; `uiautomator dump`
~2.4 s; `adb exec-out screencap -p` 1.5 s (adb's throughput, not the PNG: raw is 5 s).

## Clock

Lockstep needed two fixes (the phone ran 32–130 s ahead of the simulated time over a call before them): a refresh
holds the machine before its screen is taken when the adapter can (`CUAEnv.dump_paused`, QEMU's screendump; OSWorld
too), and the adapter holds the phone as soon as an action is done (`held_ms`, now forwarded by `cua.remote`).
After: ≤ 7 s ahead over a 100 s call.

## Tasks

contacts/add, clock/alarm, settings/screen_timeout, settings/dark_theme, settings/auto_brightness, files/folder —
checked over adb (content providers, settings, files, sqlite3 as root: the image is userdebug). Slots are declared
where the automatic guess is wrong (a folder name) or missed (minutes). **calendar/event is off by default**: AOSP
Calendar's event editor closes as soon as it opens on this image, even with a local calendar and by its INSERT
intent (two calls failed on it). The image has no Google apps (no Chrome, no Play): AndroidWorld's tasks on Google
apps do not carry over; its open-source apps could be installed (APKs) — not done yet.

## Results (Qwen4-35B-A3B as assistant and caller, session calls, job script `~/cua/cua_cf_q4q4.sbatch`)

| Call | Result |
|---|---|
| contacts/add + clock/alarm (×4) | pass ×4 (name held back and given when asked; 6:45 → 6:15 mid-call) |
| files/folder + settings/screen_timeout | pass (folder name held back; 5 → 2 minutes mid-call) |
| calendar/event + settings/screen_timeout (×2) | timeout pass, calendar fail (the app, see above) |

Android work so far: 1.5 GPU-h (probes, live checks, four call jobs).
