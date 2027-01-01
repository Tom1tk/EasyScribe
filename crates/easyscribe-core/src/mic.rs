//! Microphone capture, crash-safe PCM writing and level metering.

use std::collections::VecDeque;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, TrySendError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig};

use crate::audio::AntiAliasResampler;
use crate::config::VAD_SAMPLE_RATE;
use crate::recovery::{RecordingMetadata, recover_pcm_to_wav};
use crate::report::PauseToken;
use crate::{Error, Result};

pub const PCM_SAMPLE_RATE: u32 = 16_000;
const FSYNC_EVERY: usize = 50;
const PCM_QUEUE_CHUNKS: usize = 256;
const VAD_QUEUE_CHUNKS: usize = 60 * 16_000 / 512;

#[derive(Debug, Clone)]
pub struct MicDevice {
    pub name: String,
}

/// List every input device in the host's order. Errors mean "no devices".
pub fn list_input_devices() -> Vec<MicDevice> {
    let host = cpal::default_host();
    match host.input_devices() {
        Ok(devices) => devices
            .filter_map(|device| device.description().ok())
            .map(|description| MicDevice {
                name: description.name().to_owned(),
            })
            .collect(),
        Err(e) => {
            log::warn!("Could not enumerate microphones: {e}");
            Vec::new()
        }
    }
}

/// A bounded queue of audio blocks, newest dropped when full.
pub struct AudioQueue {
    inner: Mutex<VecDeque<Vec<f32>>>,
    ready: Condvar,
    capacity: usize,
    dropped: AtomicBool,
}

impl AudioQueue {
    pub fn new(capacity: usize) -> Self {
        Self {
            inner: Mutex::new(VecDeque::with_capacity(capacity)),
            ready: Condvar::new(),
            capacity,
            dropped: AtomicBool::new(false),
        }
    }

    pub fn push_drop_newest(&self, chunk: Vec<f32>) {
        let mut queue = self.inner.lock().expect("audio queue poisoned");
        if queue.len() < self.capacity {
            queue.push_back(chunk);
            self.ready.notify_one();
        } else if !self.dropped.swap(true, Ordering::SeqCst) {
            log::warn!("VAD queue full — dropping audio from live transcription");
        }
    }

    pub fn pop_timeout(&self, timeout: Duration) -> Option<Vec<f32>> {
        let queue = self.inner.lock().expect("audio queue poisoned");
        let (mut queue, _) = self
            .ready
            .wait_timeout_while(queue, timeout, |queue| queue.is_empty())
            .expect("audio queue poisoned");
        queue.pop_front()
    }

    pub fn try_pop(&self) -> Option<Vec<f32>> {
        self.pop_timeout(Duration::ZERO)
    }

    /// Audio was lost because the reader fell a full queue behind.
    pub fn dropped(&self) -> bool {
        self.dropped.load(Ordering::SeqCst)
    }
}

/// Counters the microphone callback, the writer and the window share.
#[derive(Default)]
struct Meters {
    stop: AtomicBool,
    samples_written: AtomicU64,
    pcm_drops: AtomicU64,
    /// Bits of an `f32`.
    peak: AtomicU32,
}

/// The raw audio and the sidecar that describes it. Crash recovery finds the
/// pair, so it is deleted only once the WAV is saved or nothing was recorded.
struct RawAudio {
    pcm: PathBuf,
    json: PathBuf,
}

impl RawAudio {
    fn new(folder: &Path, stem: &str) -> Self {
        Self {
            pcm: folder.join(format!("{stem}.pcm")),
            json: folder.join(format!("{stem}.json")),
        }
    }

    /// The sidecar exists from the first second, so a crash or power loss
    /// leaves a recoverable pair instead of an orphan PCM.
    fn create(&self) -> std::io::Result<File> {
        let file = File::create_new(&self.pcm)?;
        self.describe(0);
        Ok(file)
    }

    fn describe(&self, samples_written: u64) {
        if let Err(e) = self.write_sidecar(samples_written) {
            log::warn!("JSON sidecar write failed: {e}");
        }
    }

    fn write_sidecar(&self, samples_written: u64) -> std::io::Result<()> {
        let metadata = recorded(samples_written);
        let temp = self
            .json
            .with_extension(format!("json.tmp-{}", std::process::id()));
        let written = File::create(&temp).and_then(|mut file| {
            serde_json::to_writer(&mut file, &metadata)?;
            file.sync_all()
        });
        written
            .and_then(|()| std::fs::rename(&temp, &self.json))
            .inspect_err(|_| {
                let _ = std::fs::remove_file(&temp);
            })
    }

    fn delete(&self) {
        let _ = std::fs::remove_file(&self.pcm);
        let _ = std::fs::remove_file(&self.json);
    }

    /// Convert to WAV in `dest_dir`, or beside the raw audio when that fails.
    /// `None` when nothing was recorded.
    fn save(
        &self,
        writer: std::io::Result<()>,
        samples_written: u64,
        dest_dir: Option<&Path>,
    ) -> Result<Option<PathBuf>> {
        match (writer, samples_written) {
            (Err(e), 0) => {
                return Err(Error::Transcription(format!(
                    "The raw audio could not be written: {e}"
                )));
            }
            // Paused (or stopped) before a single sample was kept. An empty
            // "recording" is not an error.
            (Ok(()), 0) => {
                self.delete();
                log::info!("Recording stopped before any audio was captured");
                return Ok(None);
            }
            // A partial WAV is better than none.
            (Err(e), written) => log::warn!(
                "PCM writer stopped after {written} samples ({e}); saving the partial recording"
            ),
            (Ok(()), _) => {}
        }
        let raw_dir = self.pcm.parent().unwrap_or(Path::new("."));
        let wav = self.pcm.with_extension("wav");
        let mut last_error = String::new();
        for folder in [dest_dir, Some(raw_dir)].into_iter().flatten() {
            let wav_path = folder.join(wav.file_name().unwrap_or_default());
            let saved = std::fs::create_dir_all(folder)
                .map_err(Error::from)
                .and_then(|()| {
                    recover_pcm_to_wav(&self.pcm, &recorded(samples_written), &wav_path)
                });
            match saved {
                Ok(()) => {
                    self.delete();
                    log::info!("Recording saved: {}", wav_path.display());
                    return Ok(Some(wav_path));
                }
                Err(e) => {
                    log::error!("PCM→WAV conversion to {} failed: {e}", folder.display());
                    last_error = format!("{}: {e}", folder.display());
                }
            }
        }
        // Never swallow the reason: the UI shows it, and the PCM/sidecar pair
        // stays in the recordings folder so crash recovery can retry it.
        Err(Error::Recovery(format!(
            "The recording could not be converted to WAV. The raw audio is kept in {}.\nLast error: {last_error}",
            raw_dir.display()
        )))
    }
}

fn recorded(samples_written: u64) -> RecordingMetadata {
    RecordingMetadata {
        sample_rate: PCM_SAMPLE_RATE,
        channels: 1,
        bit_depth: 16,
        samples_written,
    }
}

/// A running recording. Keeping the stream here also keeps the callback alive.
struct Session {
    stream: Stream,
    writer: JoinHandle<std::io::Result<()>>,
    meters: Arc<Meters>,
    vad_queue: Option<Arc<AudioQueue>>,
    raw: Arc<RawAudio>,
    stem: String,
}

#[derive(Default)]
pub struct MicRecorder(Option<Session>);

impl MicRecorder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn vad_queue(&self) -> Option<Arc<AudioQueue>> {
        self.0.as_ref()?.vad_queue.clone()
    }

    pub fn session_stem(&self) -> Option<String> {
        Some(self.0.as_ref()?.stem.clone())
    }

    /// Peak amplitude (0.0..=1.0) since the previous call, then reset.
    pub fn get_level(&self) -> f32 {
        self.0.as_ref().map_or(0.0, |session| {
            f32::from_bits(session.meters.peak.swap(0, Ordering::SeqCst))
        })
    }

    /// Recorded duration in seconds. It follows the samples actually written,
    /// so it stops while capture is paused and always matches the WAV length.
    pub fn recorded_seconds(&self) -> f64 {
        self.0.as_ref().map_or(0.0, |session| {
            session.meters.samples_written.load(Ordering::SeqCst) as f64 / PCM_SAMPLE_RATE as f64
        })
    }

    /// Start capturing. `device_name == None` means the system default.
    pub fn start(
        &mut self,
        device_name: Option<&str>,
        output_dir: &Path,
        feed_vad: bool,
        pause: PauseToken,
    ) -> Result<()> {
        if self.0.is_some() {
            return Err(Error::Transcription(
                "a recording is already running".into(),
            ));
        }
        std::fs::create_dir_all(output_dir)?;
        let device = find_device(device_name)?;
        let config = choose_config(&device)?;

        let timestamp = chrono::Local::now().format("%Y%m%d_%H%M%S");
        let id = uuid::Uuid::new_v4().simple().to_string();
        let stem = format!("recording_{timestamp}_{}", &id[..8]);
        let raw = Arc::new(RawAudio::new(output_dir, &stem));
        // Do not open the microphone until the PCM file exists. A full or
        // read-only recordings folder must fail here, not after the meeting.
        let file = raw.create().map_err(|e| {
            Error::Transcription(format!("The raw audio file could not be created: {e}"))
        })?;
        let meters = Arc::new(Meters::default());
        let vad_queue = feed_vad.then(|| Arc::new(AudioQueue::new(VAD_QUEUE_CHUNKS)));

        let (pcm_tx, pcm_rx) = mpsc::sync_channel(PCM_QUEUE_CHUNKS);
        let capture = Capture {
            resampler: (config.sample_rate() != VAD_SAMPLE_RATE)
                .then(|| AntiAliasResampler::new(config.sample_rate(), VAD_SAMPLE_RATE)),
            pcm_tx,
            vad_queue: vad_queue.clone(),
            meters: meters.clone(),
            pause,
        };
        let started = open_stream(&device, &config, capture).and_then(|stream| {
            stream.play().map_err(|e| {
                Error::Transcription(format!("Could not start the microphone: {e}"))
            })?;
            let (raw, meters) = (raw.clone(), meters.clone());
            let writer = std::thread::Builder::new()
                .name("PCMWriter".into())
                .spawn(move || write_pcm(file, &pcm_rx, &raw, &meters))
                .map_err(|e| Error::Transcription(format!("Could not start PCM writer: {e}")))?;
            Ok((stream, writer))
        });
        let (stream, writer) = started.inspect_err(|_| raw.delete())?;
        log::info!("MicRecorder started: {}", raw.pcm.display());
        self.0 = Some(Session {
            stream,
            writer,
            meters,
            vad_queue,
            raw,
            stem,
        });
        Ok(())
    }

    /// Stop capture and convert the PCM to WAV. `dest_dir` is tried first;
    /// on failure the WAV is written next to the raw file.
    pub fn stop(
        &mut self,
        convert_to_wav: bool,
        dest_dir: Option<&Path>,
    ) -> Result<Option<PathBuf>> {
        let Some(session) = self.0.take() else {
            return Ok(None);
        };
        let _ = session.stream.pause();
        drop(session.stream);
        session.meters.stop.store(true, Ordering::SeqCst);
        let writer = session
            .writer
            .join()
            .unwrap_or_else(|_| Err(std::io::Error::other("the writer stopped unexpectedly")));
        let drops = session.meters.pcm_drops.load(Ordering::Relaxed);
        if drops > 0 {
            log::warn!(
                "PCM writer queue was full for {drops} audio block(s); the recording may have small gaps"
            );
        }
        if !convert_to_wav {
            return Ok(None);
        }
        let written = session.meters.samples_written.load(Ordering::SeqCst);
        session.raw.save(writer, written, dest_dir)
    }
}

fn find_device(name: Option<&str>) -> Result<cpal::Device> {
    let host = cpal::default_host();
    let Some(name) = name else {
        return host
            .default_input_device()
            .ok_or_else(|| Error::Transcription("No microphone was found.".into()));
    };
    host.input_devices()
        .map_err(|e| Error::Transcription(format!("Could not list microphones: {e}")))?
        .find(|device| device.description().is_ok_and(|found| found.name() == name))
        .ok_or_else(|| Error::Transcription(format!("Microphone not found: {name}")))
}

/// The order of preference, or `None` for a format [`open_stream`] cannot read.
fn format_rank(format: SampleFormat) -> Option<u8> {
    match format {
        SampleFormat::F32 => Some(0),
        SampleFormat::I16 => Some(1),
        SampleFormat::I24 => Some(2),
        SampleFormat::I32 => Some(3),
        SampleFormat::F64 => Some(4),
        SampleFormat::I8
        | SampleFormat::U8
        | SampleFormat::U16
        | SampleFormat::U24
        | SampleFormat::U32
        | SampleFormat::I64
        | SampleFormat::U64 => Some(5),
        _ => None,
    }
}

fn choose_config(device: &cpal::Device) -> Result<cpal::SupportedStreamConfig> {
    device
        .supported_input_configs()
        .into_iter()
        .flatten()
        .filter(|range| range.channels() > 0)
        .filter_map(|range| {
            let rank = format_rank(range.sample_format())?;
            // Prefer the native 16 kHz stream. Otherwise use 48 kHz rather
            // than whichever range happened to be enumerated first.
            let rates = range.min_sample_rate()..=range.max_sample_rate();
            let rate = [VAD_SAMPLE_RATE, 48_000]
                .into_iter()
                .find(|rate| rates.contains(rate))
                .unwrap_or_else(|| range.max_sample_rate().min(96_000));
            let config = range.try_with_sample_rate(rate)?;
            let score = (rate != VAD_SAMPLE_RATE, config.channels() != 1, rank, rate);
            Some((score, config))
        })
        .min_by_key(|(score, _)| *score)
        .map_or_else(
            || {
                device.default_input_config().map_err(|e| {
                    Error::Transcription(format!("Could not open the microphone: {e}"))
                })
            },
            |(_, config)| Ok(config),
        )
}

/// What the microphone callback does with each block of audio.
struct Capture {
    resampler: Option<AntiAliasResampler>,
    pcm_tx: mpsc::SyncSender<Vec<i16>>,
    vad_queue: Option<Arc<AudioQueue>>,
    meters: Arc<Meters>,
    pause: PauseToken,
}

impl Capture {
    fn take<T>(&mut self, data: &[T], channels: usize)
    where
        T: Sample,
        f32: FromSample<T>,
    {
        // Keep the device stream open (closing and reopening it could change
        // the format or fail), but append nothing while paused.
        if self.pause.is_paused() {
            self.meters.peak.store(0, Ordering::Relaxed);
            return;
        }
        // A stereo interface may put the only active mic on either channel;
        // average instead of taking channel 0.
        let mut mono: Vec<f32> = data
            .chunks(channels)
            .map(|frame| {
                frame.iter().map(|v| f32::from_sample(*v)).sum::<f32>() / frame.len() as f32
            })
            .collect();
        if let Some(resampler) = &mut self.resampler {
            mono = resampler.process(&mono);
        }
        if mono.is_empty() {
            return;
        }
        // The cast stops at the ends of the range by itself.
        let pcm: Vec<i16> = mono.iter().map(|value| (value * 32768.0) as i16).collect();
        let level = pcm.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0) as f32 / 32768.0;
        self.meters
            .peak
            .fetch_max(level.to_bits(), Ordering::Relaxed);
        if let Some(queue) = &self.vad_queue {
            queue.push_drop_newest(pcm.iter().map(|v| *v as f32 / 32768.0).collect());
        }
        if let Err(TrySendError::Full(_)) = self.pcm_tx.try_send(pcm) {
            self.meters.pcm_drops.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn open_stream(
    device: &cpal::Device,
    supported: &cpal::SupportedStreamConfig,
    capture: Capture,
) -> Result<Stream> {
    let config = supported.config();
    match supported.sample_format() {
        SampleFormat::F32 => open::<f32>(device, config, capture),
        SampleFormat::F64 => open::<f64>(device, config, capture),
        SampleFormat::I8 => open::<i8>(device, config, capture),
        SampleFormat::U8 => open::<u8>(device, config, capture),
        SampleFormat::I16 => open::<i16>(device, config, capture),
        SampleFormat::U16 => open::<u16>(device, config, capture),
        SampleFormat::I24 => open::<cpal::I24>(device, config, capture),
        SampleFormat::U24 => open::<cpal::U24>(device, config, capture),
        SampleFormat::I32 => open::<i32>(device, config, capture),
        SampleFormat::U32 => open::<u32>(device, config, capture),
        SampleFormat::I64 => open::<i64>(device, config, capture),
        SampleFormat::U64 => open::<u64>(device, config, capture),
        other => Err(Error::Transcription(format!(
            "unsupported microphone sample format: {other:?}"
        ))),
    }
}

fn open<T>(device: &cpal::Device, config: StreamConfig, mut capture: Capture) -> Result<Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let channels = usize::from(config.channels).max(1);
    device
        .build_input_stream(
            config,
            move |data: &[T], _| capture.take(data, channels),
            |e| log::warn!("microphone stream error: {e}"),
            None,
        )
        .map_err(|e| Error::Transcription(format!("Could not open the microphone: {e}")))
}

fn write_pcm(
    mut file: File,
    rx: &Receiver<Vec<i16>>,
    raw: &RawAudio,
    meters: &Meters,
) -> std::io::Result<()> {
    let sync = |file: &File| {
        let _ = file.sync_data();
        raw.describe(meters.samples_written.load(Ordering::SeqCst));
    };
    let chunks = std::iter::from_fn(|| next_chunk(rx, &meters.stop));
    for (chunk, count) in chunks.zip(1_usize..) {
        let bytes: Vec<u8> = chunk.iter().flat_map(|v| v.to_le_bytes()).collect();
        file.write_all(&bytes)
            .inspect_err(|e| log::error!("PCM writer error: {e}"))?;
        meters
            .samples_written
            .fetch_add(chunk.len() as u64, Ordering::SeqCst);
        if count.is_multiple_of(FSYNC_EVERY) {
            sync(&file);
        }
    }
    sync(&file);
    Ok(())
}

/// The next block, or `None` once the recording has stopped and every block
/// is out. The flag ends it even if the driver never lets go of the callback.
fn next_chunk(rx: &Receiver<Vec<i16>>, stop: &AtomicBool) -> Option<Vec<i16>> {
    loop {
        // Read before the wait, so a block sent just before Stop is not missed.
        let stopping = stop.load(Ordering::SeqCst);
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(chunk) => return Some(chunk),
            Err(RecvTimeoutError::Timeout) if !stopping => {}
            Err(_) => return None,
        }
    }
}

#[cfg(test)]
mod tests;
