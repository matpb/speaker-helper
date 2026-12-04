//! Raw bindings to the NeMo-Speech.cpp C API (diar.h, asr.h) and ggml's device registry.
use std::os::raw::{c_char, c_int, c_void};

pub const STATUS_OK: c_int = 0;

#[repr(C)]
pub struct ModelConfig {
    pub size: usize,
    pub model_path: *const c_char,
    pub gpu: i32,
    pub preset: *const c_char,
    pub chunk_frames: i32,
    pub right_context_frames: i32,
    pub left_context_frames: i32,
    pub fifo_frames: i32,
    pub spkcache_frames: i32,
    pub update_period_frames: i32,
}

#[repr(C)]
pub struct DevCaps {
    pub async_: bool,
    pub host_buffer: bool,
    pub buffer_from_host_ptr: bool,
    pub events: bool,
    pub mmap_support: bool,
}

#[repr(C)]
pub struct DevProps {
    pub name: *const c_char,
    pub description: *const c_char,
    pub memory_free: usize,
    pub memory_total: usize,
    pub type_: c_int,
    pub device_id: *const c_char,
    pub caps: DevCaps,
}

pub const DEV_TYPE_CPU: c_int = 0;
pub const DEV_TYPE_GPU: c_int = 1;
pub const DEV_TYPE_IGPU: c_int = 2;

pub type DiarModel = c_void;
pub type DiarStream = c_void;
pub type BackendDev = *mut c_void;
pub type BackendReg = *mut c_void;

extern "C" {
    pub fn nemo_speech_asr_last_error() -> *const c_char;
    pub fn nemo_speech_diar_create(cfg: *const ModelConfig, out: *mut *mut DiarModel) -> c_int;
    pub fn nemo_speech_diar_destroy(model: *mut DiarModel);
    pub fn nemo_speech_diar_num_speakers(model: *const DiarModel) -> i32;
    pub fn nemo_speech_diar_seconds_per_frame(model: *const DiarModel) -> f64;
    pub fn nemo_speech_diar_stream_open(model: *mut DiarModel, out: *mut *mut DiarStream) -> c_int;
    pub fn nemo_speech_diar_stream_push_f32(
        stream: *mut DiarStream,
        samples: *const f32,
        n: usize,
        rate: i32,
    ) -> c_int;
    pub fn nemo_speech_diar_stream_finish(stream: *mut DiarStream) -> c_int;
    pub fn nemo_speech_diar_stream_close(stream: *mut DiarStream);
    pub fn nemo_speech_diar_frame_count(stream: *const DiarStream) -> i64;
    pub fn nemo_speech_diar_frame_probs_start(stream: *const DiarStream) -> i64;
    pub fn nemo_speech_diar_frame_probs(stream: *const DiarStream, out: *mut f32, cap: usize) -> c_int;

    pub fn ggml_backend_dev_count() -> usize;
    pub fn ggml_backend_dev_get(index: usize) -> BackendDev;
    pub fn ggml_backend_dev_get_props(dev: BackendDev, props: *mut DevProps);
    pub fn ggml_backend_dev_memory(dev: BackendDev, free: *mut usize, total: *mut usize);
    pub fn ggml_backend_dev_backend_reg(dev: BackendDev) -> BackendReg;
    pub fn ggml_backend_reg_name(reg: BackendReg) -> *const c_char;
}
