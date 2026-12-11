#!/usr/bin/env bash
# Ensure every host dependency the Android T2 lane needs, idempotently, without
# trusting a shell profile. Makefile targets run in a non-interactive shell, so
# the JAVA_HOME/ANDROID_HOME/PATH a developer configured in ~/.zshrc is absent
# here — sdkmanager then dies "Unable to locate a Java Runtime" before emu-up
# even reaches the AVD. Source this at the top of the boot script (and of any
# other T2 script) so a fresh checkout can run `make e2e-t2` alone.
#
# Resolves (in order, each only if not already usable):
#   JAVA_HOME   openjdk@21 via brew (fallback /usr/libexec/java_home -v 21)
#   ANDROID_HOME  brew cask android-commandlinetools
#   PATH        $JAVA_HOME/bin : $ANDROID_HOME/cmdline-tools/latest/bin :
#               $ANDROID_HOME/platform-tools : $ANDROID_HOME/emulator
# Then accepts licenses once and installs platform-tools, emulator, and the
# google_apis system image, and creates the AVD if it is absent.
#
# Everything is a no-op once in place, so it is safe to run on every boot and
# adds only the cheap existence checks to the steady state.

set -euo pipefail

BREW="$(command -v brew || true)"
if [[ -z "$BREW" ]]; then
  echo "[t2] Homebrew is required to install the Android SDK (brew install openjdk@21 + the android-commandlinetools cask)." >&2
  exit 1
fi
HOMEBREW_PREFIX="$("$BREW" --prefix)"

# --- JAVA_HOME ---------------------------------------------------------------
if [[ -z "${JAVA_HOME:-}" || ! -x "${JAVA_HOME}/bin/java" ]]; then
  if [[ -d "$HOMEBREW_PREFIX/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home" ]]; then
    JAVA_HOME="$HOMEBREW_PREFIX/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home"
  elif command -v /usr/libexec/java_home >/dev/null 2>&1 && JR="$("/usr/libexec/java_home" -v 21 2>/dev/null || true)" && [[ -n "$JR" ]]; then
    JAVA_HOME="$JR"
  else
    echo "[t2] Installing openjdk@21 (no JVM sdkmanager/avdmanager can use)…" >&2
    "$BREW" install openjdk@21
    "$BREW" link --force --overwrite openjdk@21 >/dev/null 2>&1 || true
    JAVA_HOME="$HOMEBREW_PREFIX/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home"
  fi
  export JAVA_HOME
fi

# --- ANDROID_HOME ------------------------------------------------------------
if [[ -z "${ANDROID_HOME:-}" || ! -d "$ANDROID_HOME" ]]; then
  if [[ -d "$HOMEBREW_PREFIX/share/android-commandlinetools" ]]; then
    ANDROID_HOME="$HOMEBREW_PREFIX/share/android-commandlinetools"
  else
    echo "[t2] Installing the android-commandlinetools cask (cmdline-tools + platform-tools)…" >&2
    "$BREW" install --cask android-commandlinetools
    ANDROID_HOME="$HOMEBREW_PREFIX/share/android-commandlinetools"
  fi
  export ANDROID_HOME
fi

# --- PATH --------------------------------------------------------------------
SDKMGR="$ANDROID_HOME/cmdline-tools/latest/bin"
export PATH="$JAVA_HOME/bin:$SDKMGR:$ANDROID_HOME/platform-tools:$ANDROID_HOME/emulator:$PATH"

# --- SDK packages + licenses (idempotent) ------------------------------------
if ! command -v sdkmanager >/dev/null 2>&1; then
  echo "[t2] sdkmanager not on PATH even after ANDROID_HOME set; install a pinned cmdline-tools under $ANDROID_HOME/cmdline-tools/latest" >&2
  exit 1
fi
yes | sdkmanager --licenses >/dev/null 2>&1 || true
sdkmanager "platform-tools" >/dev/null 2>&1 || sdkmanager "platform-tools"

API="${ANDROID_API:-35}"
ARCH="$(uname -m)"; [[ "$ARCH" == "arm64" || "$ARCH" == "aarch64" ]] && ABI=arm64-v8a || ABI=x86_64
IMG="system-images;android-${API};google_apis;${ABI}"
if ! sdkmanager --list_installed 2>/dev/null | grep -q "$IMG"; then
  sdkmanager --list | grep -q "$IMG" || {
    echo "[t2] system image not in this SDK's catalogue: $IMG" >&2
    exit 1
  }
  yes | sdkmanager "$IMG"
fi
sdkmanager "emulator" >/dev/null 2>&1 || true

# --- AVD ---------------------------------------------------------------------
AVD="${AVD_NAME:-push-e2e}"
if ! avdmanager list avd -c 2>/dev/null | grep -qx "$AVD"; then
  echo "[t2] creating AVD $AVD" >&2
  echo no | avdmanager create avd -n "$AVD" -k "$IMG" -d pixel_6
fi

export JAVA_HOME ANDROID_HOME ABI AVD