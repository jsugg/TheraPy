#!/usr/bin/env bash
set -euo pipefail

# Source the env+install helper: Makefile targets run in a non-interactive
# shell, so the JAVA_HOME/ANDROID_HOME/PATH in a developer's ~/.zshrc is absent
# here, and sdkmanager dies "Unable to locate a Java Runtime" before this
# script boots anything. The helper resolves them, installs what is missing
# (brew openjdk@21, android-commandlinetools cask, sdkmanager packages, AVD),
# and is a no-op once everything exists.
# shellcheck source=tests/scripts/ensure_android_env.sh
. "$(dirname "$0")/ensure_android_env.sh"

AVD="${AVD_NAME:-push-e2e}"
API="${ANDROID_API:-35}"
ARCH="$(uname -m)"; [[ "$ARCH" == "arm64" || "$ARCH" == "aarch64" ]] && ABI=arm64-v8a || ABI=x86_64
IMG="system-images;android-${API};google_apis;${ABI}"   # google_apis, NOT playstore
APP_PORT="${E2E_APP_PORT:-8000}"
PROBE_PORT="${E2E_PROBE_PORT:-9099}"

log(){ printf '[emu] %s\n' "$*" >&2; }

# 1. image + avd (idempotent)
sdkmanager --list_installed 2>/dev/null | grep -q "$IMG" || { log "installing $IMG"; yes | sdkmanager "$IMG"; }
avdmanager list avd -c | grep -qx "$AVD" || { log "creating avd $AVD"; echo no | avdmanager create avd -n "$AVD" -k "$IMG" -d pixel_6; }

# 2. boot if not already up
if ! adb devices | grep -q "emulator-.*device"; then
  log "booting $AVD"
  nohup emulator -avd "$AVD" -no-window -no-audio -no-boot-anim \
    -no-snapshot-save -gpu swiftshader_indirect >/tmp/emu.log 2>&1 &
fi

adb wait-for-device
log "waiting for sys.boot_completed"
until [[ "$(adb shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" == "1" ]]; do sleep 2; done

# 3. GMS must be present -- no GMS, no FCM, no AC-8c
adb shell pm list packages | grep -q com.google.android.gms \
  || { log "FATAL: no Play Services in image -- FCM impossible"; exit 1; }
until adb shell dumpsys package com.google.android.gms 2>/dev/null | grep -q versionName; do sleep 2; done

# 4. Chrome must be present
if ! adb shell pm list packages | grep -q com.android.chrome; then
  log "FATAL: Chrome missing. Sideload a Chrome APK: adb install chrome.apk"; exit 1
fi

# 5. reverse tunnels -- localhost => secure context, zero TLS setup
# Never default APP_PORT to 3000 (Grafana under the observability profile);
# T2 tests reverse their own isolated 8100-range server port per run.
adb reverse --remove-all >/dev/null 2>&1 || true
if [[ -n "$APP_PORT" ]]; then
  if [[ "$APP_PORT" == "3000" ]]; then
    log "FATAL: E2E_APP_PORT=3000 collides with Grafana; pass the isolated server port"
    exit 1
  fi
  adb reverse "tcp:${APP_PORT}" "tcp:${APP_PORT}"
fi
adb reverse "tcp:${PROBE_PORT}" "tcp:${PROBE_PORT}"

# 6. Android 13+ runtime notification perm
adb shell pm grant com.android.chrome android.permission.POST_NOTIFICATIONS 2>/dev/null || true
for p in $(adb shell pm list packages | grep -o 'org.chromium.webapk[^[:space:]]*'); do
  adb shell pm grant "$p" android.permission.POST_NOTIFICATIONS 2>/dev/null || true
done

# 7. keep Doze out of T2 -- Doze is a T3/human concern, must not confound T2
adb shell dumpsys deviceidle disable >/dev/null 2>&1 || true
adb shell settings put global window_animation_scale 0
adb shell settings put global transition_animation_scale 0

log "ready. serial=$(adb get-serialno)"
