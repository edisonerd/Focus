# Focus

A lightweight, **100% offline** macOS menu-bar utility that checks whether your screen matches the focus goal you declared. It uses a small local vision-language model (via Ollama) so nothing ever leaves your Mac.

- **Local vision inference** — screenshots are classified on-device; no cloud, no accounts.
- **RAM-only capture** — frames are downscaled and analysed in memory and never written to disk.
- **Zero-setup onboarding** — if Ollama or the model is missing, Focus downloads and manages them for you.
- **Gentle nudges** — a two-strike rule, adaptive polling, and automatic mid-session breaks for long sessions.

> Beta: unsigned and not notarized. Apple Silicon or Intel Mac running a recent macOS.

## Install (testers)

1. Open this repo's **Releases** page and download **Focus-beta.zip** from the latest release.
2. Double-click the zip to extract **Focus.app**.
3. Drag **Focus.app** to **/Applications**.
4. Open it with **right-click → Open** (then **Open** in the dialog), or go to **System Settings → Privacy & Security** and click **Open Anyway**.
5. If macOS still blocks the unsigned beta, run this in Terminal and open it again:

   ```sh
   xattr -rd com.apple.quarantine /Applications/Focus.app
   ```

## First launch

- **Screen Recording** — macOS asks for permission; enable Focus in System Settings → Privacy & Security → Screen Recording, then reopen the app.
- **Automation** — a prompt appears because Focus briefly lowers the system volume while playing a nudge chime.
- **Ollama and model** — if Ollama or the vision model isn't found, Focus offers to download them automatically (a few GB; needs free disk space and a connection for this one-time step). Everything is stored in `~/Library/Application Support/FocusGuard/`.
- Focus lives in the menu bar (no Dock icon).

## Reporting bugs

Open an issue in this repository's **Issues** tab. Include your macOS version, what you expected, and what happened.

## Development

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -t .
.venv/bin/pip install pyinstaller && .venv/bin/pyinstaller Focus.spec --noconfirm
```
