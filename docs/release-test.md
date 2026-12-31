# Clean-PC acceptance test (Windows 10/11 x64)

Run on a clean Windows 10 or 11 PC, or a VM with a snapshot. Note pass/fail
and timings. Use invented/public-domain audio only.

## 0. Preconditions

- 64-bit Windows 10/11, x86-64 CPU with AVX2, FMA, F16C and BMI2.
- Download the build from the draft release. Compare `Get-FileHash` with the SHA-256
  that GitHub shows beside the file.
- Do not install anything system-wide. Keep a snapshot before the first run.

## 1. Unpack

- [ ] Start with about 3 GB free (the 0.9 GB exe plus 0.9 GB of unpacked
      files). The first launch shows the preparing screen, then the main
      window; the runtime appears under
      `%LOCALAPPDATA%\EasyScribe\runtime\v1-<hash>`.
- [ ] Close and start again: the cached launch skips preparation and does not
      rewrite the `.complete` marker.
- [ ] Repeat from the snapshot with about 0.5 GB free: expect a clear
      "Not enough free disk space" message and no half-unpacked runtime that
      breaks the next start.
- [ ] Start a newer full exe while the old runtime still exists: the old runtime
      is removed after the new one has started.
- [ ] Start the update exe over the matching version 5: it starts without
      unpacking the speech model again.
- [ ] Start the update exe on a PC that has only version 4: a clear message asks
      for the full download, and version 4 still opens.

## 2. Microphone

- [ ] Record 2 min with the default microphone; the WAV and transcript save.
- [ ] During a recording, select **Pause**: the button becomes **Resume**, the
      timer and level meter stop, and the activity says `Recording paused`.
      Wait 10 s, select **Resume**, and finish. The saved WAV length excludes
      the paused 10 s, and the live transcript contains no audio from it.
- [ ] Stop while paused: the audio captured before the pause is saved and the
      paused tail is absent.
- [ ] Pause at 00:00 and stop immediately: the result is `Recording cancelled`
      with `Nothing was saved.`, not a save error.
- [ ] After Stop, "Recording saved" appears and the WAV plays from the chosen
      folder (or the default `Documents\EasyScribe`).
- [ ] Record 2 min with a USB headset; select it in the microphone menu.
- [ ] The microphone menu opens over the page without moving it; clicking
      elsewhere or pressing Escape closes it.
- [ ] Log during a recording: the log replaces the middle of the window, and
      the Pause and Stop buttons stay. Test this at 100% and 150% scaling and in
      the 600–678 pt short-window layouts.
- [ ] If an earlier build left `recording_*.pcm` and `.json` files in
      `%LOCALAPPDATA%\EasyScribe\recordings`, the next launch offers to recover
      them and writes a playable WAV.
- [ ] Unplug the microphone mid-recording: expect a message and the recording
      kept so far.

## 3. DPI and window

- [ ] Test at 100%, 150% and 200% scaling.
- [ ] Drag the window between monitors with different scaling.
- [ ] No clipped text, no blurry UI, and the naming panel is usable.
- [ ] The EasyScribe logo appears in the window's top-left title-bar icon and
      on the taskbar while the app is running.
- [ ] Click the rename box: a thin caret blinks at the insertion point, and it
      moves as you type or click elsewhere in the name.

## 4. Dialogs and drag and drop

- [ ] Open files with the file dialog.
- [ ] Choose the "Save recordings to" folder.
- [ ] Drop one audio file, then several, then a non-audio file.
- [ ] Use paths with spaces, non-ASCII characters (for example `Müller`) and a
      OneDrive folder.

## 5. Mark of the Web

- [ ] Download from the GitHub release and check SmartScreen.
- [ ] Confirm the README's Unblock tip still applies if Windows blocks it.

## 6. GPU matrix

Select **Log** after each run to see the device that did the work.

- [ ] Dedicated graphics card, **Auto**: the log says `Cohere Transcribe 2.0 Nano on
      the graphics card`, and Task Manager shows the dedicated card working.
- [ ] Integrated graphics only, **Auto**: the log says `on the processor`.
- [ ] No Vulkan driver: the app starts and transcribes on the processor.
- [ ] **Settings → Speech** lists every graphics card once. Choose each one, then
      **Processor**: the log names the chosen device each time.
- [ ] Force a failure (for example disable the card during a run): the log says
      `The graphics card failed` and the transcript is still complete.

## 7. Speed comparison

Use the same 5-10 min invented-content WAV on one real PC, on the GPU and on
the CPU, against the previous release. Pass: neither is more than 10% slower.

## 8. Diarization and Stop

- [ ] Long recording: press Stop during diarization; the worker exits within 1 s.
- [ ] Kill `EasyScribe.exe` in Task Manager: no worker process remains.
- [ ] The speaker transcript matches the in-process result for the test WAV.

## 9. Offline

- [ ] Run with the network unplugged; everything works.
- [ ] A firewall log shows zero outbound connections from EasyScribe,
      `openasr.exe`, `ffmpeg.exe` and the diarization worker.
