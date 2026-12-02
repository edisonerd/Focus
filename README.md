# Focus

### [⬇️ Download Focus Beta (.zip)](https://github.com/edisonjiang709-cloud/Focus/releases/latest/download/Focus-beta.zip)

Other versions: [Releases page](https://github.com/edisonjiang709-cloud/Focus/releases). Install steps are [below](#install-testers).

A lightweight, **100% offline** macOS menu-bar utility that checks whether your screen matches the focus goal you declared. It uses a small local vision-language model (via Ollama) so nothing ever leaves your Mac.

- **Local vision inference** — screenshots are classified on-device; no cloud, no accounts.
- **RAM-only capture** — frames are downscaled and analysed in memory and never written to disk.
- **Zero-setup onboarding** — if Ollama or the model is missing, Focus downloads and manages them for you.
- **Gentle nudges** — a two-strike rule, adaptive polling, and automatic mid-session breaks for long sessions.

> Beta: unsigned and not notarized. Apple Silicon or Intel Mac running a recent macOS.

## Install (testers)

1. [Download Focus-beta.zip](https://github.com/edisonjiang709-cloud/Focus/releases/latest/download/Focus-beta.zip).
2. Double-click the zip to extract **Focus.app**.
3. Drag **Focus.app** into **Applications**.
4. Open it with **right-click → Open** (then **Open**), or go to **System Settings → Privacy & Security** and click **Open Anyway**.
5. Still blocked? Run this in Terminal, then open it again:

   ```sh
   xattr -rd com.apple.quarantine /Applications/Focus.app
   ```

## First launch

- **Screen Recording** — allow it when asked (System Settings → Privacy & Security → Screen Recording), then reopen Focus.
- **Automation** — allow it; Focus uses it to lower the volume briefly during the nudge chime.
- **Ollama and model** — if missing, Focus offers to download them automatically (a few GB, one-time, needs internet and free disk space).
- Focus lives in the menu bar (no Dock icon).

## Reporting bugs

Found a bug? [Open a GitHub Issue](https://github.com/edisonjiang709-cloud/Focus/issues/new) with your macOS version, what you expected, and what happened.

## Development

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -t .
.venv/bin/pip install pyinstaller && .venv/bin/pyinstaller Focus.spec --noconfirm
```
