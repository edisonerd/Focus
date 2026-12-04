#!/usr/bin/env bash
set -euo pipefail

REPO="edisonerd/Focus"
TAG="v0.1.0-beta"
ZIP_NAME="Focus-beta.zip"
APP_NAME="Focus.app"
DEST_DIR="/Applications"
DEST_APP="${DEST_DIR}/${APP_NAME}"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: Focus is a macOS application and requires macOS." >&2
  exit 1
fi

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
curl -fsSL "$DOWNLOAD_URL" -o "$ZIP_PATH"

echo "Extracting archive..."
ditto -x -k "$ZIP_PATH" "$EXTRACT_DIR"

FOUND_APP="$(find "$EXTRACT_DIR" -maxdepth 3 -name "$APP_NAME" -type d | head -n 1)"
if [[ -z "$FOUND_APP" || ! -d "$FOUND_APP" ]]; then
  echo "Error: Could not find ${APP_NAME} inside ${ZIP_NAME}." >&2
  exit 1
fi

echo "Installing ${APP_NAME} to ${DEST_APP}..."
if [[ -e "$DEST_APP" ]]; then
  rm -rf "$DEST_APP"
fi

if ! mv "$FOUND_APP" "$DEST_APP" 2>/dev/null; then
  echo "Admin permission required to write to ${DEST_DIR}..."
  sudo mkdir -p "$DEST_DIR"
  sudo rm -rf "$DEST_APP"
  sudo mv "$FOUND_APP" "$DEST_APP"
fi

echo "Removing macOS quarantine attribute..."
xattr -rd com.apple.quarantine "$DEST_APP" 2>/dev/null || sudo xattr -rd com.apple.quarantine "$DEST_APP"

echo "Installed ${APP_NAME} successfully at ${DEST_APP}."
echo "Open it from Applications or run: open -a Focus"