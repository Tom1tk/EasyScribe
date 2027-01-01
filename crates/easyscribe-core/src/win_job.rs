//! Windows job object shared by every child process EasyScribe starts.
//!
//! `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` means Windows terminates the children
//! if the main app exits, crashes or is killed, so a long GPU decode or
//! diarization can never survive as an orphan.

use std::ffi::c_void;
use std::sync::OnceLock;

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
    SetInformationJobObject,
};

/// The job handle, or `None` if it could not be set up. Stored as a number
/// because a raw pointer cannot be shared between threads.
static JOB: OnceLock<Option<usize>> = OnceLock::new();

fn job() -> Option<HANDLE> {
    // SAFETY: plain Win32 calls. `info` is zeroed, which is valid for this C
    // struct, and outlives the call that reads it. The handle is closed only
    // on the failure path, where it is not stored.
    let stored = JOB.get_or_init(|| unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            log::warn!("Could not create the child-process job object");
            return None;
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast::<c_void>(),
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        if ok == 0 {
            log::warn!("Could not make the child-process job kill on close");
            CloseHandle(job);
            return None;
        }
        Some(job as usize)
    });
    stored.map(|job| job as HANDLE)
}

/// Assign a child to the kill-on-close job. Failure is non-fatal: the child
/// still runs, it just would not be reaped if the app were killed.
pub fn assign(child: &std::process::Child) {
    use std::os::windows::io::AsRawHandle;

    let Some(job) = job() else { return };
    let process = child.as_raw_handle() as HANDLE;
    // SAFETY: `job` is never closed once stored, and `process` is the live
    // handle owned by `child`.
    let ok = unsafe { AssignProcessToJobObject(job, process) };
    if ok == 0 {
        log::warn!(
            "Could not add child process {} to the kill-on-close job",
            child.id()
        );
    }
}
