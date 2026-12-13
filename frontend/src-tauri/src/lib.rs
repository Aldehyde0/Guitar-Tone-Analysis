use serde::Serialize;
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tauri::{Manager, RunEvent, WindowEvent};

#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x08000000;

#[cfg(windows)]
mod win_job {
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::ptr::null_mut;

    type Handle = *mut c_void;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *mut c_void, lp_name: *const u16) -> Handle;
        fn SetInformationJobObject(
            h_job: Handle,
            job_object_information_class: u32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: Handle, h_process: Handle) -> i32;
        fn CloseHandle(h_object: Handle) -> i32;
    }

    pub struct KillOnCloseJob(Handle);

    // SAFETY: Windows kernel HANDLE is thread-safe to pass across threads and close once.
    unsafe impl Send for KillOnCloseJob {}
    unsafe impl Sync for KillOnCloseJob {}

    impl KillOnCloseJob {
        pub fn create_and_assign(process_handle: Handle) -> Option<Self> {
            unsafe {
                let job = CreateJobObjectW(null_mut(), std::ptr::null());
                if job.is_null() {
                    return None;
                }
                let mut info: JobObjectExtendedLimitInformation = zeroed();
                info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok_set = SetInformationJobObject(
                    job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    &info as *const _ as *const c_void,
                    size_of::<JobObjectExtendedLimitInformation>() as u32,
                );
                if ok_set == 0 {
                    CloseHandle(job);
                    return None;
                }
                let ok_assign = AssignProcessToJobObject(job, process_handle);
                if ok_assign == 0 {
                    CloseHandle(job);
                    return None;
                }
                Some(Self(job))
            }
        }

        pub fn close(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CloseHandle(self.0);
                }
                self.0 = null_mut();
            }
        }
    }

    impl Drop for KillOnCloseJob {
        fn drop(&mut self) {
            self.close();
        }
    }
}

#[derive(Clone, Serialize)]
struct RuntimeConfig {
    api_base: String,
    api_token: String,
}

struct ManagedBackend {
    child: Child,
    #[cfg(windows)]
    job: Option<win_job::KillOnCloseJob>,
}

struct BackendGuard {
    inner: Mutex<Option<ManagedBackend>>,
}

impl BackendGuard {
    fn shutdown(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            if let Some(mut managed) = guard.take() {
                // Closing the Windows Job Object atomically terminates the ENTIRE process tree
                // (venv python shim + grandchild python.exe + any ffmpeg child processes).
                #[cfg(windows)]
                if let Some(mut job) = managed.job.take() {
                    job.close();
                }
                let _ = managed.child.kill();
                let _ = managed.child.wait();
            }
        }
    }
}

impl Drop for BackendGuard {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn generate_session_token() -> String {
    let mut bytes = [0u8; 32];
    if getrandom::getrandom(&mut bytes).is_err() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = std::process::id() as u128;
        let seed = nanos ^ (pid << 64);
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = ((seed >> ((i % 16) * 8)) as u8).wrapping_add((i as u8).wrapping_mul(37));
        }
    }
    let mut hex = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{:02x}", b);
    }
    hex
}

fn is_port_free(port: u16) -> bool {
    TcpListener::bind(("127.0.0.1", port)).is_ok()
}

fn locate_backend_root() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(env_root) = std::env::var("TONECRAFT_BACKEND_DIR") {
        candidates.push(PathBuf::from(env_root));
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur: Option<&Path> = exe.parent();
        for _ in 0..6 {
            if let Some(dir) = cur {
                candidates.push(dir.join("backend"));
                cur = dir.parent();
            } else {
                break;
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("backend"));
        if let Some(p) = cwd.parent() {
            candidates.push(p.join("backend"));
        }
    }
    for dir in candidates {
        if dir.join("run_server.py").is_file() {
            return Some(dir);
        }
    }
    None
}

fn spawn_local_backend(backend_dir: &Path, port: u16, token: &str) -> Option<ManagedBackend> {
    let venv_py = backend_dir.join(".venv").join("Scripts").join("python.exe");
    let python_exe = if venv_py.is_file() {
        venv_py
    } else {
        PathBuf::from("python")
    };
    let server_script = backend_dir.join("run_server.py");

    let mut cmd = Command::new(python_exe);
    cmd.arg(server_script)
        .current_dir(backend_dir)
        .env("TONECRAFT_PORT", port.to_string())
        .env("TONECRAFT_API_TOKEN", token)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let child = cmd.spawn().ok()?;
    #[cfg(windows)]
    let job = win_job::KillOnCloseJob::create_and_assign(child.as_raw_handle());

    Some(ManagedBackend {
        child,
        #[cfg(windows)]
        job,
    })
}

fn wait_for_backend(port: u16, timeout: Duration) {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return;
        }
        std::thread::sleep(Duration::from_millis(120));
    }
}

#[tauri::command]
fn get_runtime_config(state: tauri::State<'_, RuntimeConfig>) -> RuntimeConfig {
    state.inner().clone()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let port: u16 = if is_port_free(18765) { 18765 } else { 8765 };
    let session_token = generate_session_token();

    let spawned_backend = if is_port_free(port) {
        if let Some(backend_dir) = locate_backend_root() {
            let managed = spawn_local_backend(&backend_dir, port, &session_token);
            if managed.is_some() {
                wait_for_backend(port, Duration::from_secs(8));
            }
            managed
        } else {
            None
        }
    } else {
        None
    };

    let effective_token = if spawned_backend.is_some() {
        session_token
    } else {
        String::new()
    };

    let runtime_cfg = RuntimeConfig {
        api_base: format!("http://127.0.0.1:{}", port),
        api_token: effective_token,
    };

    let app = tauri::Builder::default()
        .manage(runtime_cfg)
        .manage(BackendGuard {
            inner: Mutex::new(spawned_backend),
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { .. } = event {
                if let Some(guard) = window.app_handle().try_state::<BackendGuard>() {
                    guard.shutdown();
                }
            }
        })
        .invoke_handler(tauri::generate_handler![get_runtime_config])
        .build(tauri::generate_context!())
        .expect("error while building ToneCraft desktop application");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            if let Some(guard) = app_handle.try_state::<BackendGuard>() {
                guard.shutdown();
            }
        }
    });
}
