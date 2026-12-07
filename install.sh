#!/usr/bin/env bash
set -euo pipefail

REPO="edisonerd/Focus"
TAG="v0.1.0-beta"
ZIP_NAME="Focus-beta.zip"
APP_NAME="Focus.app"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: Focus is a macOS application and requires macOS." >&2
  exit 1
fi

# Admins (or anyone who can write to /Applications) install system-wide;
# Standard users install to ~/Applications so sudo is never needed.
IS_ADMIN=0
id -Gn | grep -qw admin && IS_ADMIN=1
if [[ -w "/Applications" || "$IS_ADMIN" == 1 ]]; then
  DEST_DIR="/Applications"
else
  DEST_DIR="${HOME}/Applications"
  mkdir -p "$DEST_DIR"
  echo "Standard (non-admin) account detected: installing to ${DEST_DIR}."
fi
DEST_APP="${DEST_DIR}/${APP_NAME}"

# Run a command normally; only admins retry with sudo if that fails.
run() {
  "$@" 2>/dev/null && return 0
  if [[ "$IS_ADMIN" != 1 ]]; then
    echo "Error: could not run: $*" >&2
    return 1
  fi
  echo "Admin permission needed: enter your Mac password if asked (nothing shows as you type)."
  sudo "$@"
}

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

DOWNLOAD_URL="https://github.com/${REPO}/releases/download/${TAG}/${ZIP_NAME}"
ZIP_PATH="${TMP_DIR}/${ZIP_NAME}"
EXTRACT_DIR="${TMP_DIR}/extracted"
mkdir -p "$EXTRACT_DIR"

echo "Downloading ${ZIP_NAME} (${TAG}) from ${REPO}..."
if ! curl -fL# "$DOWNLOAD_URL" -o "$ZIP_PATH"; then
  echo "Error: download failed. Check your internet connection and try again." >&2
  exit 1
fi

echo "Extracting archive..."
ditto -x -k "$ZIP_PATH" "$EXTRACT_DIR"

FOUND_APP="$(find "$EXTRACT_DIR" -maxdepth 3 -name "$APP_NAME" -type d | head -n 1)"
if [[ -z "$FOUND_APP" || ! -d "$FOUND_APP" ]]; then
  echo "Error: Could not find ${APP_NAME} inside ${ZIP_NAME}." >&2
  exit 1
fi

echo "Installing ${APP_NAME} to ${DEST_APP}..."
if [[ -e "$DEST_APP" ]]; then
  run rm -rf "$DEST_APP"
fi
run mv "$FOUND_APP" "$DEST_APP"

echo "Preparing ${APP_NAME} for macOS (clearing quarantine, ad-hoc signing)..."
run xattr -cr "$DEST_APP"
run codesign --force --deep --sign - "$DEST_APP"

echo "Installed ${APP_NAME} successfully at ${DEST_APP}. Launching..."
open -a "$DEST_APP"
