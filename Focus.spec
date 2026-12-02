# PyInstaller spec: same as `pyinstaller app.py --name Focus --windowed --onedir`,
# plus the Info.plist keys the CLI can't set. Build: .venv/bin/pyinstaller Focus.spec --noconfirm
BUNDLE_ID = "com.focusguard.focus"

a = Analysis(["app.py"], pathex=[SPECPATH])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Focus", console=False)
coll = COLLECT(exe, a.binaries, a.datas, name="Focus")
app = BUNDLE(
    coll,
    name="Focus.app",
    bundle_identifier=BUNDLE_ID,
    info_plist={
        "CFBundleName": "Focus",
        "CFBundleDisplayName": "Focus",
        "CFBundleIdentifier": BUNDLE_ID,
        "LSUIElement": True,
        "NSScreenCaptureUsageDescription": "Focus looks at your screen, in memory only and fully offline, "
                                           "to check that it matches your focus goal.",
        "NSAppleEventsUsageDescription": "Focus uses AppleScript to read and briefly lower the system volume "
                                          "while it plays a nudge chime.",
    },
)
