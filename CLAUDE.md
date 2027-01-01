# EasyScribe: development rules

Every rule here comes from a real mistake. The Python app (up to v3.2.3) and its
rules are in the git history under its release tags.

## The program in one minute

- `crates/easyscribe-core`: all logic, no window code. `crates/easyscribe`: the Rune
  window, workers, command line and agent server. `crates/easyscribe-pack`: joins the
  program and its data files into one exe.
- Files are transcribed by a bundled child program, `openasr` (Cohere Transcribe 2.0
  Nano). Live words use TinyASR inside the app, on the processor. Finding speakers runs
  in a child process of our own exe.
- Children are separate processes so that Stop works at once, their memory comes back,
  and a graphics driver crash cannot take the app down.
- Checks before a commit: `cargo test --workspace` and
  `cargo clippy --workspace --all-targets --features easyscribe/snap`, both clean.

## Privacy

### 1. The app stays fully offline
"Nothing leaves this computer" is the promise the app is chosen for. No update checks,
telemetry, crash upload or model downloads. `tests/offline.rs` fails if a crate that can
use the network becomes a dependency.
- Every ffmpeg and ffprobe call keeps `-protocol_whitelist file`.
- `openasr` does contain download and server code. Always start it with `--offline` and
  `OPENASR_OFFLINE=1`. Do not use `--word-timestamps=aligned`: it can install a pack.

### 2. Logs never hold transcript text
File names and progress only. Child output goes through the same rule: do not log a line
from `openasr` that could contain words.

## Speech engines

### 3. Prove which device ran; never assume
v2.0 shipped "GPU support" that silently ran on the processor for months: sherpa-onnx has
no Vulkan provider and does not report an unknown one as an error. Read the device from
the engine's own output, and measure the speed.

### 4. Choosing the graphics card
`gpu.rs` lists the cards. Auto takes a dedicated card, otherwise the processor. It never
picks an integrated chip, which was slower than the processor when measured. A failure or
a hang on the card retries on the processor. A chosen card that is gone falls back to
Auto with a line in the log.

On a Mac, Auto always takes the graphics card (`metal`), without asking `doctor` first. The
first start there compiles the graphics code (22 to 37 s measured) and macOS keeps the
result, so the app runs `doctor` once in the background after the window opens. Two starts at
the same time both compile, so a job waits for that one.

### 5. No `ggml-*.dll` beside `openasr.exe`
It is built with Vulkan linked in. A loose ggml DLL in the same folder is loaded instead
and crashes it.

### 6. sherpa-onnx is pinned to 1.12.9, text-to-speech off
`sherpa-rs` 0.6.8 binds that C layout; 1.13 changed it. Text-to-speech would link GPL-3.0
code (espeak-ng, piper) into the program. The release build checks both.

## Packaging and updates

### 7. An update never downgrades and never touches user data
`recordings/`, `logs/` and settings are not moved or deleted. Runtimes are stored by
payload hash; old ones are removed only after the new one has started.

### 8. The update exe leaves out the big files
`UPDATE_KEEP` in `payload.rs` lists them. They are reused by SHA-256 and size from an
earlier runtime. If one of them changes, the release notes must say "use the full
download". Without a match the update stops before it changes anything.

### 9. Test the finished exe, not its parts
Run `--selftest` on the packed full exe with an empty data folder, then on the update exe
over it. A dev build passing proves nothing about the package.

### 10. Licences ship inside the exe
When a program, model, font or library is added, removed or upgraded, update
`licenses/THIRD-PARTY-NOTICES.txt` in the same commit. The ffmpeg build is GPL v3 and has
a three-year written offer for the source, so keep that source available.

### 11. Set the AppUserModelID first
Without it Windows groups the window by path and shows an old taskbar icon.

### 12. Version numbers
Every build handed to testing raises the last number. The first or second number changes
only with the owner's approval.

## Window code (Rune)

### 13. Look at every screen after a visual change
Build with `--features snap`, then `--scene NAME --snap out.png` renders a screen without
opening a window (`--list-scenes` names them; `scenes.rs` defines them). Check the
smallest window, 760 x 600, as well as the default. Without the feature these flags do not
exist and a real window opens.

### 14. List rows find their item by key, not by position
Lists are virtual and rows are reused. A handler that keeps an index acts on the wrong
file after a change.

### 15. No slow work in a view or an event
Views run on every change. Disk access, probing and engines go in `workers.rs`.

### 16. A button that appears under the pointer must not take the same click
Buttons that replace one another wait out `SETTLE` after a change, so a double click on
"Save with names" cannot also press Stop.

## Repository

- Never put real recordings, their names or their text in the repository, tests, CI or
  documents. Screenshots use the invented scenes. No personal folder paths.
- Release builds come from `.github/workflows/rune-release.yml`; `openasr.yml` builds the
  speech program. `scripts/build-windows.ps1` is the local equivalent.
