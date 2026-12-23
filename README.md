# Focus

**Focus is a macOS menu-bar timer that checks whether your screen matches the goal you declared, and nudges you back when it doesn't. It is **100% offline**: screenshots are classified on your Mac, with no cloud and no accounts.**

[⬇️ Quick install](#quick-install-macos) · [Manual install](#manual-install-focus-betazip) · [Before you install](#before-you-install) · [Send feedback](https://docs.google.com/forms/d/e/1FAIpQLScdfduIteOnHqZgY9trnRHpAZ_nND4Vu7D6oAjZfAI2t2XYYQ/viewform)

<!-- DEMO SLOT: 5–10 s GIF or screenshot. Suggested sequence: set goal → session starts → off-task nudge → back on task. Save as docs/demo.gif -->
![Focus demo](docs/demo.gif)

## How it works

1. **Declare a goal** such as "read the Rust book," then start a session from the menu bar.
2. **Capture in RAM only.** Focus grabs the screen, downscales it, and compares it to the previous frame with a perceptual hash. Unchanged frames are skipped. Screenshots are never written to disk.
3. **Classify locally.** A small vision-language model (`qwen3.5:2b-q4_K_M`, served by Ollama on your Mac) returns an on-task or off-task verdict with a short reason.
4. **Poll adaptively and nudge carefully.** Checks slow down while you stay on task and tighten after a warning. A nudge fires only after two consecutive off-task verdicts.
5. **Take breaks on long sessions.** Sessions of 60 minutes or more get an automatic mid-session break. During the break, capture stops and the model is unloaded from memory.

Focus is a native menu-bar app built with Python and AppKit. It does not use Electron, and it has no Dock icon.

## Before you install

This is a beta. Please read these points before launching.

- **Apple Silicon only.** The beta needs an M1 or newer Mac on a recent macOS. The beta build is not built for Intel Macs.
- **Unsigned beta.** Focus is not signed with a paid Apple Developer ID or notarized, so macOS may block the first launch. The install steps below handle this.
- **Two permissions.** **Screen Recording** is required; without it, Focus can't see your screen. **Automation** is optional; Focus uses it to lower the volume briefly during the nudge chime.
- **Ollama and the model are a one-time download of about 2 GB.** On first run, Focus offers to install Ollama and pull the model for you. This needs an internet connection and free disk space.

## Quick install (macOS)

Focus is not signed with a paid Apple Developer ID, so macOS may say it "could not be opened because it could have malware." This one command installs it and fixes that.

1. **Open the Terminal app yourself first**: press **⌘ Space**, type `Terminal`, press **Return**. Don't click install links from messages or posts; always open Terminal and paste the command.
2. Copy this whole line, paste it into Terminal, and press **Return**:

   ```sh
   /bin/bash -c "$(curl -fSL https://raw.githubusercontent.com/edisonerd/Focus/main/install.sh)"
   ```

3. You'll see a download progress bar. Focus installs and opens by itself; look for it in the menu bar. The script prints where it installed it:
   - **Admin accounts** install to `/Applications`. You may be asked for your Mac password; nothing shows as you type.
   - **Standard (non-admin) accounts** install to `~/Applications` automatically and never need a password.

## Manual install (Focus-beta.zip)

If you downloaded [Focus-beta.zip](https://github.com/edisonerd/Focus/releases/latest/download/Focus-beta.zip) from GitHub Releases instead, macOS will block the app the first time.

1. Double-click the zip and drag **Focus.app** into **Applications**. Standard accounts without access to it can use the **Applications** folder inside your home folder, `~/Applications`.
2. Open the **Terminal** app (**⌘ Space**, type `Terminal`, **Return**), paste this, and press **Return**. Use `~/Applications/Focus.app` instead if that's where you put it:

   ```sh
   xattr -cr /Applications/Focus.app && codesign --force --deep --sign - /Applications/Focus.app && open -a /Applications/Focus.app
   ```

   Admins who see "Permission denied" can put `sudo ` in front of `xattr` and `codesign`. Standard accounts don't need `sudo` for `~/Applications`.

3. Prefer no Terminal? Try to open **Focus.app** once, then go to **System Settings → Privacy & Security**, scroll to **Security**, click **Open Anyway** next to "Focus.app was blocked", enter your password, and click **Open**. On macOS 15 and later, right-click → Open no longer bypasses this.

## First launch

- **Screen Recording**: allow it when asked (System Settings → Privacy & Security → Screen Recording), then reopen Focus.
- **Automation**: allow it; Focus uses it to lower the volume briefly during the nudge chime.
- **Ollama and model**: if missing, Focus offers to download them automatically (about 2 GB, one-time, needs internet and free disk space).
- Focus lives in the menu bar (no Dock icon).

## Feedback and bug reports

This beta needs real-world feedback. Found a bug or want to leave feedback? [Fill out the feedback form](https://docs.google.com/forms/d/e/1FAIpQLScdfduIteOnHqZgY9trnRHpAZ_nND4Vu7D6oAjZfAI2t2XYYQ/viewform). Helpful things to include:

- your macOS version and Mac chip type
- what you expected to happen
- what happened instead
- the nudge reason text, if a nudge fired

## Development

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -t .
.venv/bin/pip install pyinstaller && .venv/bin/pyinstaller Focus.spec --noconfirm
```
