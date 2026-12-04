// Builds the pinned NeMo-Speech.cpp with CMake and copies its shared libraries next to the binary.
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const MACOS: bool = cfg!(target_os = "macos");

/// Flags of the Vulkan backend (Linux) or the Metal backend (macOS), then the flags shared by both.
#[cfg(not(target_os = "macos"))]
const BACKEND_FLAGS: &[&str] = &["-DGGML_VULKAN=ON"];
#[cfg(target_os = "macos")]
const BACKEND_FLAGS: &[&str] = &[
    "-DGGML_METAL=ON",
    "-DGGML_METAL_EMBED_LIBRARY=ON",
    "-DGGML_VULKAN=OFF",
    "-DNEMO_SPEECH_GGML_PATCHED=OFF",
    "-DCMAKE_SKIP_BUILD_RPATH=ON",
    "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
    "-DCMAKE_INSTALL_RPATH=@loader_path",
];

const FLAGS: &[&str] = &[
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_SHARED_LIBS=ON",
    "-DNEMO_SPEECH_WITH_FLASHLIGHT=OFF",
    "-DNEMO_SPEECH_BUILD_TTS=OFF",
    "-DNEMO_SPEECH_BUILD_CLI=OFF",
    "-DNEMO_SPEECH_BUILD_MIC_CAPTURE=OFF",
    "-DNEMO_SPEECH_BUILD_HTTP=OFF",
    "-DNEMO_SPEECH_BUILD_NMT=OFF",
    "-DNEMO_SPEECH_BUILD_GRPC=OFF",
    "-DNEMO_SPEECH_BUILD_S2S=OFF",
    "-DNEMO_SPEECH_BUILD_SPEECHLM=OFF",
    "-DNEMO_SPEECH_WITH_NORM=OFF",
    "-DNEMO_SPEECH_BUILD_EXAMPLES=OFF",
    "-DNEMO_SPEECH_BUILD_TESTS=OFF",
    "-DNEMO_SPEECH_BUILD_TOOLS=OFF",
];

fn run(cmd: &mut Command) {
    let status = cmd.status().unwrap_or_else(|e| panic!("cannot run {cmd:?}: {e}"));
    assert!(status.success(), "{cmd:?} failed with {status}");
}

fn submodule_head(src: &Path) -> String {
    let out = Command::new("git")
        .arg("-C")
        .arg(src)
        .args(["rev-parse", "HEAD"])
        .output();
    match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        _ => "unknown".to_string(),
    }
}

fn copy_libs(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name();
        let name_s = name.to_string_lossy().to_string();
        let shared = if MACOS { name_s.ends_with(".dylib") } else { name_s.contains(".so") };
        if !name_s.starts_with("lib") || !shared {
            continue;
        }
        let dest = to.join(&name);
        let _ = fs::remove_file(&dest);
        let ft = entry.file_type().unwrap();
        if ft.is_symlink() {
            let target = fs::read_link(entry.path()).unwrap();
            std::os::unix::fs::symlink(target, &dest).unwrap();
        } else {
            fs::copy(entry.path(), &dest).unwrap();
        }
    }
}

#[cfg(target_os = "macos")]
const SHERPA_NAME: &str = "sherpa-onnx-v2.0.3-osx-arm64-shared-no-tts-lib";
#[cfg(not(target_os = "macos"))]
const SHERPA_NAME: &str = "sherpa-onnx-v2.0.3-linux-x64-shared-no-tts-lib";
const DYLIB_EXT: &str = if MACOS { "dylib" } else { "so" };

/// Copies the cached sherpa-onnx and ONNX Runtime libraries next to the binary. Never downloads.
fn copy_sherpa(lib_dir: &Path) {
    println!("cargo:rerun-if-env-changed=SH_DEPS_DIR");
    println!("cargo:rerun-if-env-changed=XDG_CACHE_HOME");
    let base = env::var_os("SH_DEPS_DIR")
        .map(PathBuf::from)
        .or_else(|| env::var_os("XDG_CACHE_HOME").map(|c| PathBuf::from(c).join("speaker-helper")))
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/speaker-helper")))
        .unwrap_or_else(|| panic!("no cache directory: set SH_DEPS_DIR, then run scripts/fetch-deps.sh"));
    let from = base.join(SHERPA_NAME).join("lib");
    fs::create_dir_all(lib_dir).unwrap();
    for stem in ["libsherpa-onnx-c-api", "libonnxruntime"] {
        let name = format!("{stem}.{DYLIB_EXT}");
        let src = from.join(&name);
        if !src.is_file() {
            panic!("{} is missing: run scripts/fetch-deps.sh (cache directory {})", src.display(), base.display());
        }
        println!("cargo:rerun-if-changed={}", src.display());
        let dest = lib_dir.join(name);
        let _ = fs::remove_file(&dest);
        fs::copy(&src, &dest).unwrap();
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=SH_NEMO_REBUILD");
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let src = root.join("third_party/NeMo-Speech.cpp");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    // OUT_DIR is target/<profile>/build/<pkg>-<hash>/out
    let profile_dir = out_dir.ancestors().nth(3).unwrap().to_path_buf();
    let target_dir = profile_dir.parent().unwrap().to_path_buf();
    let build = target_dir.join("nemo-build");
    fs::create_dir_all(&build).unwrap();

    let mut flags: Vec<String> = BACKEND_FLAGS.iter().chain(FLAGS).map(|f| f.to_string()).collect();
    let cxx_flags = if MACOS {
        // SentencePiece is built per platform by scripts/build-macos.sh into target/deps.
        let prefix = target_dir.join("deps");
        let lib = prefix.join("sentencepiece/lib/libsentencepiece.a");
        if !lib.is_file() {
            panic!("{} is missing: run scripts/build-macos.sh", lib.display());
        }
        flags.push(format!("-DNEMO_SPEECH_DEPENDENCY_PREFIX={}", prefix.display()));
        String::new()
    } else {
        let spirv = root.join("third_party/spirv-headers/include");
        format!("-DCMAKE_CXX_FLAGS=-I{}", spirv.display())
    };
    let generator = if MACOS { "Unix Makefiles" } else { "Ninja" };
    let marker = if MACOS { "Makefile" } else { "build.ninja" };
    let head = submodule_head(&src);
    let stamp_path = build.join("head.stamp");
    let stamp = format!("{head}\n{}\n{cxx_flags}\n", flags.join(" "));
    let configured = build.join(marker).exists()
        && fs::read_to_string(&stamp_path).map(|s| s == stamp).unwrap_or(false)
        && env::var_os("SH_NEMO_REBUILD").is_none();
    if !configured {
        let mut cmd = Command::new("cmake");
        cmd.args(["-G", generator, "-S"]).arg(&src).arg("-B").arg(&build).args(&flags);
        if !cxx_flags.is_empty() {
            cmd.arg(&cxx_flags);
        }
        let shown = format!(
            "cmake -G {generator} -S third_party/NeMo-Speech.cpp -B target/nemo-build {} {}\n",
            flags.join(" "),
            cxx_flags.replace(&root.display().to_string(), ".")
        )
        .replace(&target_dir.display().to_string(), "target");
        fs::write(build.join("configure-command.txt"), shown).unwrap();
        run(&mut cmd);
        fs::write(&stamp_path, &stamp).unwrap();
    }
    let jobs = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).to_string();
    run(Command::new("cmake")
        .arg("--build")
        .arg(&build)
        .args(["--target", "nemo_speech_asr_c", "--parallel", &jobs]));

    let bin = build.join("bin");
    let lib_dir = profile_dir.join("lib");
    copy_libs(&bin, &lib_dir);
    copy_sherpa(&lib_dir);

    println!("cargo:rustc-link-arg-bins=-L{}", lib_dir.display());
    for lib in ["nemo_speech_asr_c", "ggml", "ggml-base"] {
        println!("cargo:rustc-link-arg-bins=-l{lib}");
    }
    if MACOS {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,@loader_path/lib");
    } else {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN/lib");
        println!("cargo:rustc-link-arg-bins=-Wl,--disable-new-dtags");
    }
}
