//! sherpa-onnx's speaker embedding extractor through its C API, loaded with dlopen on first use.
//! Nothing here links ONNX Runtime at build time, so a run without voiceprints never maps it.
use std::ffi::{c_void, CString};
use std::os::raw::{c_char, c_int};
use std::path::PathBuf;

const SAMPLE_RATE: c_int = 16_000;

#[repr(C)]
struct ExtractorConfig {
    model: *const c_char,
    num_threads: i32,
    debug: i32,
    provider: *const c_char,
}

type CreateFn = unsafe extern "C" fn(*const ExtractorConfig) -> *const c_void;
type DestroyFn = unsafe extern "C" fn(*const c_void);
type DimFn = unsafe extern "C" fn(*const c_void) -> i32;
type StreamFn = unsafe extern "C" fn(*const c_void) -> *const c_void;
type AcceptFn = unsafe extern "C" fn(*const c_void, i32, *const f32, i32);
type FinishedFn = unsafe extern "C" fn(*const c_void);
type ComputeFn = unsafe extern "C" fn(*const c_void, *const c_void) -> *const f32;
type FreeEmbFn = unsafe extern "C" fn(*const f32);

struct Api {
    destroy: DestroyFn,
    dim: DimFn,
    create_stream: StreamFn,
    accept: AcceptFn,
    finished: FinishedFn,
    compute: ComputeFn,
    free_embedding: FreeEmbFn,
    destroy_stream: DestroyFn,
}

/// One loaded extractor. Used from one thread at a time; moving it to another thread is fine.
pub struct Extractor {
    api: Api,
    ptr: *const c_void,
    dim: usize,
}

unsafe impl Send for Extractor {}

#[cfg(target_os = "macos")]
const DYLIB_EXT: &str = "dylib";
#[cfg(all(unix, not(target_os = "macos")))]
const DYLIB_EXT: &str = "so";

#[cfg(unix)]
mod dl {
    use std::ffi::{c_void, CStr, CString};

    fn dl_error() -> String {
        let e = unsafe { libc::dlerror() };
        if e.is_null() {
            "unknown dlopen error".into()
        } else {
            unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
        }
    }

    pub fn open(path: &str) -> Result<*mut c_void, String> {
        let c = CString::new(path).map_err(|_| "library path holds a NUL byte".to_string())?;
        let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if h.is_null() {
            Err(format!("cannot load {path}: {}", dl_error()))
        } else {
            Ok(h)
        }
    }

    pub fn symbol(lib: *mut c_void, name: &str) -> Result<*mut c_void, String> {
        let c = CString::new(name).unwrap();
        let p = unsafe { libc::dlsym(lib, c.as_ptr()) };
        if p.is_null() {
            Err(format!("symbol {name} not found: {}", dl_error()))
        } else {
            Ok(p)
        }
    }
}

#[cfg(windows)]
mod dl {
    use std::ffi::{c_void, CString, OsStr};
    use std::os::windows::ffi::OsStrExt;

    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x8;

    extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
        fn GetLastError() -> u32;
    }

    /// Loads by absolute path; the altered search path lets the library find its own dependencies beside it.
    pub fn open(path: &str) -> Result<*mut c_void, String> {
        let wide: Vec<u16> = OsStr::new(path).encode_wide().chain(Some(0)).collect();
        let h = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
        if h.is_null() {
            Err(format!("cannot load {path}: error {}", unsafe { GetLastError() }))
        } else {
            Ok(h)
        }
    }

    pub fn symbol(lib: *mut c_void, name: &str) -> Result<*mut c_void, String> {
        let c = CString::new(name).unwrap();
        let p = unsafe { GetProcAddress(lib, c.as_ptr() as *const u8) };
        if p.is_null() {
            Err(format!("symbol {name} not found: error {}", unsafe { GetLastError() }))
        } else {
            Ok(p)
        }
    }
}

use dl::open;

fn sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<T, String> {
    let p = dl::symbol(lib, name)?;
    assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>());
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
}

/// The directory holding the shared libraries: `lib/` next to the executable, or the executable's own directory on Windows.
fn lib_dir() -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot find the executable: {e}"))?;
    let dir = exe.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    Ok(if cfg!(windows) { dir } else { dir.join("lib") })
}

/// File names of ONNX Runtime and the sherpa-onnx C API on this platform.
fn lib_names() -> (String, String) {
    #[cfg(windows)]
    return ("onnxruntime.dll".to_string(), "sherpa-onnx-c-api.dll".to_string());
    #[cfg(not(windows))]
    return (format!("libonnxruntime.{DYLIB_EXT}"), format!("libsherpa-onnx-c-api.{DYLIB_EXT}"));
}

impl Extractor {
    /// Loads ONNX Runtime and sherpa-onnx, then the TitaNet model, on CPU with one thread.
    pub fn load(model_path: &str) -> Result<Extractor, String> {
        Self::load_with_threads(model_path, 1)
    }

    /// Like `load`, with `threads` ONNX Runtime intra-op threads.
    pub fn load_with_threads(model_path: &str, threads: i32) -> Result<Extractor, String> {
        let dir = lib_dir()?;
        let (onnx, sherpa) = lib_names();
        open(&dir.join(onnx).to_string_lossy())?;
        let lib = open(&dir.join(sherpa).to_string_lossy())?;
        let create: CreateFn = sym(lib, "SherpaOnnxCreateSpeakerEmbeddingExtractor")?;
        let api = Api {
            destroy: sym(lib, "SherpaOnnxDestroySpeakerEmbeddingExtractor")?,
            dim: sym(lib, "SherpaOnnxSpeakerEmbeddingExtractorDim")?,
            create_stream: sym(lib, "SherpaOnnxSpeakerEmbeddingExtractorCreateStream")?,
            accept: sym(lib, "SherpaOnnxOnlineStreamAcceptWaveform")?,
            finished: sym(lib, "SherpaOnnxOnlineStreamInputFinished")?,
            compute: sym(lib, "SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding")?,
            free_embedding: sym(lib, "SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding")?,
            destroy_stream: sym(lib, "SherpaOnnxDestroyOnlineStream")?,
        };
        let model = CString::new(model_path).map_err(|_| "model path holds a NUL byte".to_string())?;
        let provider = CString::new("cpu").unwrap();
        let cfg = ExtractorConfig { model: model.as_ptr(), num_threads: threads.max(1), debug: 0, provider: provider.as_ptr() };
        let ptr = unsafe { create(&cfg) };
        if ptr.is_null() {
            return Err(format!("cannot load the voiceprint model {model_path}"));
        }
        let dim = unsafe { (api.dim)(ptr) }.max(0) as usize;
        Ok(Extractor { api, ptr, dim })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// L2-normalised embedding of 16 kHz mono audio, or None when the model returns a zero vector.
    pub fn embed(&self, audio: &[f32]) -> Option<Vec<f32>> {
        unsafe {
            let stream = (self.api.create_stream)(self.ptr);
            if stream.is_null() {
                return None;
            }
            (self.api.accept)(stream, SAMPLE_RATE, audio.as_ptr(), audio.len() as i32);
            (self.api.finished)(stream);
            let raw = (self.api.compute)(self.ptr, stream);
            let out = if raw.is_null() { None } else { Some(std::slice::from_raw_parts(raw, self.dim).to_vec()) };
            if !raw.is_null() {
                (self.api.free_embedding)(raw);
            }
            (self.api.destroy_stream)(stream);
            let mut v = out?;
            let norm = v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
            if norm == 0.0 || !norm.is_finite() {
                return None;
            }
            for x in v.iter_mut() {
                *x = (*x as f64 / norm) as f32;
            }
            Some(v)
        }
    }
}

impl Drop for Extractor {
    fn drop(&mut self) {
        unsafe { (self.api.destroy)(self.ptr) }
    }
}
