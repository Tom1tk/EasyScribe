<p align="center">
  <img src="assets/EasyScribe.png" alt="EasyScribe logo" width="96">
</p>

<h1 align="center">EasyScribe</h1>

<p align="center">
  <b>Turn recordings into text — privately, on your own computer.</b><br>
  Meetings, interviews, lectures and live speech. No internet, no account, no upload.
</p>

<p align="center">
  <img src="docs/screenshots/files.png" alt="EasyScribe with three files ready to transcribe" width="640">
</p>

---

## Why EasyScribe?

- **Nothing leaves your computer.** EasyScribe works fully offline. Your audio and transcripts stay on your disk. There are no accounts, no analytics and no update checks.
- **Transcribe any recording.** Audio or video, one file or many at a time.
- **Transcribe as you talk.** Record from your microphone and watch the words appear.
- **Know who said what.** EasyScribe can find the different speakers, and you can give them names.
- **Fast on most PCs.** It uses your graphics card when you have one, and your processor when you do not. You can choose in **Settings**.
- **Made for English.** The speech model is small and accurate for English. Other languages are not supported.
- **Windows, Mac and Linux.** On Windows it is one `.exe`: double-click it and start. No setup wizard, no admin rights.

---

## What it looks like

### Transcribe files

Open the **Files** tab. Drop your recordings on the window, or select **Choose files**. Turn on the options you want, then select **Transcribe**.

You see the progress of each file, and you can stop at any time. If one file fails, the others continue.

<p align="center">
  <img src="docs/screenshots/transcribing.png" alt="EasyScribe transcribing the second of three files" width="640">
</p>

When it is done, select **Open transcript** or **Open folder**. Each transcript is a plain `.txt` file next to its recording, or in a folder you choose.

### Name the speakers

Turn on **Name the speakers** before you start. When EasyScribe has found the voices, play a short sample of each one and type a name. The names go into the transcript. Leave a box empty to keep "Speaker 1".

<p align="center">
  <img src="docs/screenshots/name-speakers.png" alt="Three speakers, each with a Play sample button and a name box" width="640">
</p>

### Record

Open the **Record** tab, choose your microphone, then choose one of these:

- **Best quality** (the default). EasyScribe makes the transcript when you stop, with times.
- **Live words**. You see the text as you speak. It is less accurate.

Select **Start recording**. The bar next to the timer shows that the microphone hears you. **Pause** and **Resume** continue the same file; paused time is not recorded.

Recordings are saved in `Documents\EasyScribe`. To use a different folder, select **Change folder**.

<p align="center">
  <img src="docs/screenshots/recording-saved.png" alt="A saved recording with its live transcript and the Make transcript button" width="640">
</p>

After **Live words**, select **Make transcript** to get the best quality version too. After a best quality transcript, select **Find speakers** to name the voices. Each step makes a new file, so your earlier transcript is kept.

If your computer stops during a recording, EasyScribe offers to recover the audio the next time it opens.

### Name your files

After a result, the **Name** box shows the file's current name. Change it or add to it, then select **Rename** (or press Enter). You can also ignore it: nothing changes unless you select Rename. A recording and its transcripts are renamed together (`Team meeting.wav`, `Team meeting.txt`, `Team meeting (speakers).txt`). In **Transcribe files**, only the new transcript is renamed; your original file is not changed.

### Choose what does the work

**Settings → Speech** lists **Auto**, each graphics card in your computer, and the processor. **Auto** is right for most people: it uses a separate graphics card if there is one, otherwise the processor. If a graphics card fails, the processor takes over.

<p align="center">
  <img src="docs/screenshots/settings-speech.png" alt="Settings, Speech: Auto, two graphics cards and the processor" width="640">
</p>

**Settings → Privacy** shows what EasyScribe stores and where. **Settings → AI agents** lets AI apps on this computer use EasyScribe. It is off until you turn it on.

---

## Get started

### Windows

1. Download `EasyScribe-<version>.exe` from the [Releases](../../releases) page.
2. Put it in any folder you like. A local folder or a USB stick are both fine.
3. Double-click it. The first launch shows **Preparing EasyScribe** while it checks and unpacks its files once, into `%LOCALAPPDATA%\EasyScribe\runtime\<hash>`. Later launches reuse that cache and start in about a second.
4. Drag recordings onto the window and select **Transcribe**.

There is no install-location picker, no shortcut step and no admin rights. The executable is the whole application.

**To update:** close EasyScribe, download the new version and start it. If you already have version 5, the small `EasyScribe-update-<version>.exe` is enough: it reuses the speech model on your computer. Coming from version 4, use the full download.

> **Windows SmartScreen:** EasyScribe is not code-signed, so Windows may warn the first time. Select **More info → Run anyway**. You can also right-click the `.exe`, select **Properties → Unblock**, then **OK** before the first start.

> **Portable mode:** create an empty file named `EasyScribe.portable` next to the `.exe`. Settings, logs, temporary audio and the extracted runtime are then kept in `EasyScribe-data` beside the executable instead of `%LOCALAPPDATA%`.

### Mac

You need a Mac with Apple silicon (M1 or later) and macOS 13 or later.

1. Download `EasyScribe-<version>-mac-arm64.dmg` from the [Releases](../../releases) page and open it.
2. Drag **EasyScribe** into **Applications**, and start it from there.
3. The app is not signed with a paid Apple account, so macOS blocks the first start. Open **System Settings → Privacy & Security**, scroll down and select **Open Anyway**.
4. macOS asks for the microphone the first time you record. Select **Allow**.

### Linux

You need a 64-bit x86 computer with Ubuntu 22.04, Debian 12 or something as recent.

- **Ubuntu and Debian:** download `EasyScribe-<version>-linux-x64.deb`, then run `sudo apt install ./EasyScribe-<version>-linux-x64.deb`.
- **Other systems:** download `EasyScribe-<version>-linux-x64.AppImage`, allow it to run (`chmod +x`), and start it.

To update on Mac or Linux, install the new version over the old one.

---

## What you get

| Option | Example output |
|---|---|
| Plain text | `Hello, this is the first sentence. And here is another.` |
| **Add timestamps** | `[00:00:14]` at the start of each block of speech |
| **Name the speakers** | `[Alice]` / `[Bob]` at each change of speaker |

With both options:

```
[00:00:01] [Alice]
Hello, this is the first sentence.

[00:00:14] [Bob]
After a pause, the next block starts here.
```

**Supported files:** mp4, mkv, mov, avi, webm, mp3, wav, m4a, flac, ogg, opus, aac.

---

## Troubleshooting

| Problem | What to do |
|---|---|
| SmartScreen blocks the `.exe` | Select **More info → Run anyway**, or unblock the file first (**Properties → Unblock**). The app is not signed yet. |
| The first launch takes a while | That launch verifies and unpacks the bundled models once. Later launches reuse the cache and start quickly. |
| **Preparing EasyScribe** stops with an error | Download the `.exe` again. If it still fails, delete `%LOCALAPPDATA%\EasyScribe\runtime` and start once more. |
| **Name the speakers** cannot be turned on | The speaker models are missing from the runtime cache. Download the `.exe` again. |
| No microphones in the list | Check your microphone in the sound settings of your computer. On a Mac, also check **System Settings → Privacy & Security → Microphone**. |
| Antivirus flags the `.exe` | Unsigned single-file apps are sometimes flagged by mistake. Add an exclusion only for a file downloaded from this project's Releases page. |
| macOS says EasyScribe cannot be opened | Open **System Settings → Privacy & Security** and select **Open Anyway**. |
| Transcription is slow | Select **Log** to see which device did the work. In **Settings → Speech**, choose your graphics card or **Auto**. Updating the graphics driver can help. |
| An unfinished recording is found at startup | Choose **Yes** to rebuild it as a `.wav`; the raw audio is kept if you choose **No**. |

---
---

# Technical details

The sections below are for developers and IT staff.

## Speech engines

| Task | Engine | Device |
|---|---|---|
| File transcription | [OpenASR](https://github.com/QuintinShaw/openasr) with Cohere Transcribe 2.0 Nano (q8) | Vulkan graphics card, or processor |
| Live words | [TinyASR](https://github.com/dkaraush/tinyasr), compiled into the app | Processor |
| Speaker diarization | [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx): pyannote segmentation-3.0 + WeSpeaker ResNet34-LM | Processor |

`openasr` runs as a child process, so a driver crash cannot take the app down. **Auto** uses a dedicated graphics card and otherwise the processor; it does not pick graphics built into the processor, which were slower in our tests. A failure or a hang on the card is retried on the processor. **Log** names the device that ran.

Speaker diarization also runs in a child process, so Stop is immediate and its memory is released when it exits.

Audio is decoded with the bundled ffmpeg to 16 kHz mono. Recordings write raw PCM plus a JSON sidecar, so an interrupted recording can be rebuilt as a WAV on the next start.

## Offline guarantee and privacy (GDPR)

EasyScribe never sends data off the computer. How this is enforced:

- **All models are local.** They are extracted from the executable into the runtime cache. There are no model downloads at runtime.
- **The app has no network code.** `crates/easyscribe-core/tests/offline.rs` fails if a network-capable crate becomes a runtime dependency.
- **The speech program is started offline.** `openasr` is a separate open-source program that can download models. EasyScribe never uses that part: it always starts it with `--offline` and a model file from this computer.
- **ffmpeg and ffprobe read local files only.** They run with `-protocol_whitelist file`, so a playlist or concat file cannot make them fetch a URL.
- **Temporary audio is deleted.** Converted WAV files, speaker samples and decoder output are removed after each file, at startup and at exit.
- **No accounts, telemetry or update checks.**

| Data | Location | Kept until |
|---|---|---|
| Transcripts | Next to each recording, or the folder you choose | You delete them |
| Recordings | `Documents\EasyScribe`, or the folder you choose | You delete them |
| Settings, crash-recovery audio | `%LOCALAPPDATA%\EasyScribe` (or `EasyScribe-data` in portable mode) | You delete them |
| Technical logs | the same EasyScribe data folder. File names and progress only, never transcript text | The last 10 are kept |
| Runtime cache | `%LOCALAPPDATA%\EasyScribe\runtime\<hash>` | Replaced on update |

On a Mac, the data folder is `~/Library/Application Support/EasyScribe`. On Linux it is `~/.local/share/EasyScribe`. There is no runtime cache there.

To remove everything, delete your transcripts and the `%LOCALAPPDATA%\EasyScribe` folder (or `EasyScribe-data` in portable mode).

## Distribution layout

```
EasyScribe-<version>.exe
  ├── Windows executable (Rust, sherpa-onnx linked in)
  ├── ZIP payload (openasr, models, ffmpeg, assets, licenses)
  └── 128-byte footer (version, offsets, SHA-256 of the payload)
```

The executable is a normal Windows program with an appended archive; Windows ignores the overlay. On first launch the app verifies the payload hash, extracts it into `%LOCALAPPDATA%\EasyScribe\runtime\v1-<hash>`, writes a `.complete` marker, and removes runtimes left by older payloads. Re-launches open the cache directly. Nothing is unpacked to `%TEMP%`.

**Updates.** The payload hash is the cache key, so a new version extracts once. The small update executable lists every file but leaves out the large ones (speech models and ffmpeg). It takes those from an earlier runtime after checking size and SHA-256. If they are not there, it stops before it changes anything and asks for the full download.

**Mac and Linux.** The `.dmg`, `.deb` and `.AppImage` hold the same files as plain files, so nothing is unpacked on the first launch.

**Why extract at all?** openasr, ffmpeg and the models must exist as real files on disk. Extracting once keeps launches fast without an installer, registry entries or admin rights.

## Project layout

```
Cargo.toml                     Workspace: core, app, packer
crates/easyscribe-core/        Domain logic: ffmpeg, openasr, live words,
                               speakers, mic, recovery, settings, outputs,
                               agent tools, single-exe payload
crates/easyscribe/             Rune UI: views, app state, workers, dialogs
crates/easyscribe-pack/        Appends the payload and writes the footer
scripts/build-windows.ps1      Local single-exe build for Windows
scripts/package-unix.sh        Local .dmg, or .deb and .AppImage
.github/workflows/rune.yml     Linux and Mac tests, Windows check
.github/workflows/packages.yml Builds and tests the Mac and Linux packages
.github/workflows/openasr.yml  Builds the speech program
.github/workflows/rune-release.yml
                               Draft release for all three systems
docs/                          Agent API and the release test checklist
models/ openasr/ ffmpeg/       Development data folders (ignored by git)
```

The Python app (up to v3.2.3) is in the git history under its release tags.

## Building

Requirements for a Windows build:

- Windows 10/11 x64 and Rust stable with the MSVC toolchain.
- CMake and the Visual Studio C++ toolchain. `sherpa-rs-sys` builds the vendored sherpa-onnx **1.12.9** from source with text-to-speech disabled, so the GPL-3.0 `espeak-ng`/`piper` components are not compiled in. 1.12.9 matches the C API that `sherpa-rs` 0.6.8 binds; 1.13.x changed that struct layout.
- `openasr/`: the `openasr-win64` artifact of `openasr.yml`, plus the Cohere model file.
- `models/` and `ffmpeg/` (or `tools/ffmpeg/`). `rune-release.yml` lists each file with its source and hash.

```powershell
pwsh -File scripts/build-windows.ps1
# -> dist\EasyScribe.exe
```

The script builds the app and the packer together with the `release-static` feature (sherpa-onnx from source without text-to-speech, static MSVC runtime), then appends the payload. GitHub Actions runs the same build from **Actions → Release**, together with the Mac and Linux packages. It makes a draft release, tests every package, and stays a draft until someone publishes it.

On a Mac or on Linux, `scripts/package-unix.sh v<version>` downloads what it needs, checks each file against its hash and writes the packages to `dist/`. `packages.yml` lists the system packages it needs on Linux.

Local checks:

```bash
cargo test --workspace
cargo clippy --workspace --all-targets --features easyscribe/snap
```

The app version is the workspace version in `Cargo.toml`.

Build numbering: every build handed to testing increments the last component
(`5.0.9` → `5.0.10`). Do not bump the minor or major component without the
owner's approval.

---

## License

This project is released under the MIT License.

The app includes third-party programs and models. Each one keeps its own license:

- FFmpeg (GPL v3). The source and a written offer are in `licenses/THIRD-PARTY-NOTICES.txt`.
- OpenASR, Cohere Transcribe 2.0 Nano, TinyASR, sherpa-onnx and the Vulkan loader (Apache 2.0).
- ggml, ONNX Runtime, Silero VAD and pyannote segmentation (MIT).
- The Atkinson Hyperlegible fonts (SIL Open Font License 1.1).
- Rune and the Rust runtime dependencies (MIT / Apache 2.0).
- The WeSpeaker ResNet34-LM speaker model (CC BY 4.0, trained on VoxCeleb).

See [`licenses/THIRD-PARTY-NOTICES.txt`](licenses/THIRD-PARTY-NOTICES.txt) and the texts in [`licenses/`](licenses/). The build copies them into the payload inside the executable.
