# Packaging a macOS app

`uv run tilelens` is the supported way to run TileLens. A standalone `TileLens.app` can also be
built with `pyside6-deploy`, which compiles the app with Nuitka. The result has **no developer
signature and is not notarized**, because both need a paid Apple Developer account.

## Build

`pyside6-deploy` installs Nuitka with `pip` into the active environment, and uv environments
have no `pip`. So build in a separate, pip-seeded environment:

```bash
uv venv --seed --python 3.13 /private/tmp/tilelens-build
uv pip install --python /private/tmp/tilelens-build/bin/python .
cd packaging
/private/tmp/tilelens-build/bin/pyside6-deploy -c pysidedeploy.spec --force
codesign --force --deep --sign - TileLens.app
```

- Write `/private/tmp`, not `/tmp`. On macOS, `/tmp` is a symbolic link. Nuitka then leaves the Qt
  plugins with the wrong library paths, and the app stops before it opens a window.
- Remove an older `packaging/TileLens.app` first. `pyside6-deploy` copies the new files over it.
- `pyside6-deploy` loses the signatures of the data files when it copies the app. The last command
  signs the app again on your computer.

This produces `packaging/TileLens.app`. On December 28, 2026, all steps together took about 60
seconds on an Apple M5 Pro. The app was 227 MB, and 87 MB as a zip file. `pysidedeploy.spec` builds
a standalone app and bundles the fictional demo profiles
(`--include-data-dir=../profiles=profiles`). It also holds the version that Finder shows; a test
compares it with the version of the package. The build needs Xcode's command line tools for the C
compiler.

To share the app, put it in a zip file with `ditto`:

```bash
ditto -c -k --keepParent TileLens.app TileLens-macos-arm64.zip
```

Extract the file with Finder or with `ditto -x -k`. `unzip` breaks the signature.

## Check the app

Run these checks on an extracted copy, outside the checkout:

```bash
codesign --verify --deep --strict TileLens.app
cd TileLens.app/Contents/MacOS
./tilelens_main --version
./tilelens_main check-profile profiles/demo_garden.toml
./tilelens_main check-profile profiles/demo_pocket.toml
./tilelens_main doctor --solver
TILELENS_HOME=$(mktemp -d) ./tilelens_main demo
```

- `doctor --solver` must report versions for PySide6, OpenCV, NumPy and mss, and start the solver
  worker inside the app.
- `demo` must open the panel and the fake game. Press Ctrl+C to stop it. Do not skip this check:
  the other commands also pass when the app cannot open a window.

All checks passed on the build machine on December 28, 2026, with `demo` offscreen for 10 seconds.
Started without arguments, the app opened its window on the screen after 0.8 seconds.

These checks were not done:

- running the app on a different, clean Mac;
- a build with a developer signature or a notarization;
- installing from a disk image.

## Opening an unsigned app (Gatekeeper)

Because the app has no developer signature, macOS blocks a downloaded copy the first time:

1. Try to open `TileLens.app` once, then dismiss the warning.
2. Open **System Settings > Privacy & Security**, scroll to the message about TileLens, and
   click **Open Anyway**. Confirm with your password.

Or, for an app you built yourself, remove the quarantine flag:

```bash
xattr -dr com.apple.quarantine packaging/TileLens.app
```

The app needs its own Screen Recording permission, separate from your terminal's. Enable
TileLens under **System Settings > Privacy & Security > Screen & System Audio Recording**, then
reopen the app. Without a developer signature, macOS knows the app only by the checksum of this
one build. After an update, remove the old entry and give the permission again.

## Licenses

The app bundles Qt and PySide6 under the LGPL-3.0, and the media libraries of OpenCV, some of them
under the GPL-3.0. See `THIRD_PARTY_NOTICES.md` for what that means if you hand the app to someone
else.
