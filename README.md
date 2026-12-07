# Focus

## Quick Install (macOS)

Focus is not signed with a paid Apple Developer ID, so macOS may say it "could not be opened because it could have malware." This one command installs it and fixes that.

1. **Open the Terminal app yourself first**: press **⌘ Space**, type `Terminal`, press **Return**. Don't click install links from messages or posts; always open Terminal and paste the command.
2. Copy this whole line, paste it into Terminal, and press **Return**:

   ```sh
   /bin/bash -c "$(curl -fSL https://raw.githubusercontent.com/edisonerd/Focus/main/install.sh)"
   ```

3. You'll see a download progress bar. Focus installs and opens by itself; look for it in the menu bar. The script prints where it installed it:
   - **Admin accounts** install to `/Applications` (you may be asked for your Mac password; nothing shows as you type).
   - **Standard (non-admin) accounts** install to `~/Applications` automatically and never need a password.

A lightweight, **100% offline** macOS menu-bar utility that checks whether your screen matches the focus goal you declared. It uses a small local vision-language model (via Ollama) so nothing ever leaves your Mac.

- **Local vision inference** — screenshots are classified on-device; no cloud, no accounts.
- **RAM-only capture** — frames are downscaled and analysed in memory and never written to disk.
- **Zero-setup onboarding** — if Ollama or the model is missing, Focus downloads and manages them for you.
- **Gentle nudges** — a two-strike rule, adaptive polling, and automatic mid-session breaks for long sessions.

> Beta: unsigned and not notarized. Apple Silicon Mac (M1 or newer) running a recent macOS; the beta build is not built for Intel Macs.

## Manual install (Focus-beta.zip)

If you downloaded [Focus-beta.zip](https://github.com/edisonerd/Focus/releases/latest/download/Focus-beta.zip) from GitHub Releases instead, macOS will block the app the first time.

1. Double-click the zip and drag **Focus.app** into **Applications** (standard accounts without access to it: use the **Applications** folder inside your home folder, `~/Applications`).
2. Open the **Terminal** app (**⌘ Space**, type `Terminal`, **Return**), paste this, and press **Return**. Use `~/Applications/Focus.app` instead if that's where you put it:

   ```sh
   xattr -cr /Applications/Focus.app && codesign --force --deep --sign - /Applications/Focus.app && open -a /Applications/Focus.app
   ```

   Admins who see "Permission denied" can put `sudo ` in front of `xattr` and `codesign`. Standard accounts don't need `sudo` for `~/Applications`.

3. Prefer no Terminal? Try to open **Focus.app** once, then go to **System Settings → Privacy & Security**, scroll to **Security**, click **Open Anyway** next to "Focus.app was blocked", enter your password, and click **Open**. (On macOS 15 and later, right-click → Open no longer bypasses this.)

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
