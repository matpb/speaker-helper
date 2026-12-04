// Builds the pinned NeMo-Speech.cpp with CMake and copies its shared libraries next to the binary.
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Flags of the Vulkan backend (Linux, Windows) or the Metal backend (macOS), then the flags shared by all.
/// Baseline CPU (AVX2 on x86_64), never the build machine's; ggml threads on its own pool, so no libgomp.
const VULKAN_FLAGS: &[&str] = &["-DGGML_VULKAN=ON", "-DGGML_NATIVE=OFF", "-DGGML_OPENMP=OFF"];
const METAL_FLAGS: &[&str] = &[
    "-DGGML_METAL=ON",
    "-DGGML_NATIVE=OFF",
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

/// Windows: ggml's CPU threading stays on its own pool, not OpenMP's vcomp140.dll; static CRT.
const WINDOWS_FLAGS: &[&str] = &[
    "-DGGML_VULKAN=ON",
    "-DGGML_OPENMP=OFF",
    "-DGGML_NATIVE=OFF",
    "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded",
    "-DCMAKE_C_FLAGS_RELEASE=/MT /O2 /Ob2 /DNDEBUG",
    "-DCMAKE_CXX_FLAGS_RELEASE=/MT /O2 /Ob2 /DNDEBUG",
];

fn copy_libs(from: &Path, to: &Path, os: &str) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name();
        let name_s = name.to_string_lossy().to_string();
        let wanted = match os {
            "macos" => name_s.starts_with("lib") && name_s.ends_with(".dylib"),
            "windows" => name_s.ends_with(".dll"),
            _ => name_s.starts_with("lib") && name_s.contains(".so"),
        };
        if !wanted {
            continue;
        }
        let dest = to.join(&name);
        let _ = fs::remove_file(&dest);
        let ft = entry.file_type().unwrap();
        if ft.is_symlink() {
            copy_symlink(&entry.path(), &dest);
        } else {
            fs::copy(entry.path(), &dest).unwrap();
        }
    }
}

#[cfg(unix)]
fn copy_symlink(from: &Path, dest: &Path) {
    let target = fs::read_link(from).unwrap();
    std::os::unix::fs::symlink(target, dest).unwrap();
}

#[cfg(not(unix))]
fn copy_symlink(from: &Path, dest: &Path) {
    fs::copy(from, dest).unwrap();
}

fn sherpa_name(os: &str) -> &'static str {
    match os {
        "macos" => "sherpa-onnx-v2.0.3-osx-arm64-shared-no-tts-lib",
        "windows" => "sherpa-onnx-v2.0.3-win-x64-shared-MT-Release-no-tts",
        _ => "sherpa-onnx-v2.0.3-linux-x64-shared-no-tts-lib",
    }
}

/// Library files copied from the sherpa-onnx archive.
fn sherpa_files(os: &str) -> Vec<String> {
    match os {
        "macos" => vec!["libsherpa-onnx-c-api.dylib".into(), "libonnxruntime.dylib".into()],
        "windows" => vec!["sherpa-onnx-c-api.dll".into(), "onnxruntime.dll".into(), "onnxruntime_providers_shared.dll".into()],
        _ => vec!["libsherpa-onnx-c-api.so".into(), "libonnxruntime.so".into()],
    }
}

/// Copies the cached sherpa-onnx and ONNX Runtime libraries next to the binary. Never downloads.
fn copy_sherpa(lib_dir: &Path, os: &str) {
    println!("cargo:rerun-if-env-changed=SH_DEPS_DIR");
    println!("cargo:rerun-if-env-changed=XDG_CACHE_HOME");
    let base = env::var_os("SH_DEPS_DIR")
        .map(PathBuf::from)
        .or_else(|| env::var_os("XDG_CACHE_HOME").map(|c| PathBuf::from(c).join("speaker-helper")))
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/speaker-helper")))
        .unwrap_or_else(|| panic!("no cache directory: set SH_DEPS_DIR, then run scripts/fetch-deps.sh"));
    let from = base.join(sherpa_name(os)).join("lib");
    fs::create_dir_all(lib_dir).unwrap();
    for name in sherpa_files(os) {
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

/// The pinned Vulkan-Headers and import library that scripts/fetch-deps.sh windows puts in the cache.
fn vulkan_sdk() -> PathBuf {
    let home = env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    let cache = env::var_os("SH_DEPS_DIR").map(PathBuf::from).unwrap_or_else(|| home.join(".cache/speaker-helper"));
    env::var_os("SH_VULKAN_SDK").map(PathBuf::from).unwrap_or_else(|| cache.join("vulkan-win64"))
}

/// Cross build for Windows with cargo-xwin's clang-cl toolchain file, a host glslc for the shaders, the pinned Vulkan
/// headers and import library, and a static SentencePiece from scripts/build-windows.sh. Returns the extra CXX flags.
fn windows_flags(target_dir: &Path, root: &Path, flags: &mut Vec<String>) -> String {
    for var in ["SH_VULKAN_SDK", "SH_GLSLC", "SH_DEPS_DIR", "XWIN_CACHE_DIR", "CMAKE_TOOLCHAIN_FILE_x86_64_pc_windows_msvc"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let home = env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    let sdk = vulkan_sdk();
    let toolchain = env::var_os("CMAKE_TOOLCHAIN_FILE_x86_64_pc_windows_msvc").map(PathBuf::from).unwrap_or_else(|| {
        let xwin = env::var_os("XWIN_CACHE_DIR").map(PathBuf::from).unwrap_or_else(|| home.join(".cache/cargo-xwin"));
        xwin.join("cmake/clang-cl/x86_64-pc-windows-msvc-toolchain.cmake")
    });
    let glslc = env::var("SH_GLSLC").unwrap_or_else(|_| "/usr/bin/glslc".to_string());
    let prefix = target_dir.join("deps/sentencepiece");
    for (what, path) in [
        ("the CMake toolchain file (run through cargo xwin)", toolchain.clone()),
        ("the Vulkan import library (run scripts/fetch-deps.sh windows)", sdk.join("lib/vulkan-1.lib")),
        ("glslc (set SH_GLSLC)", PathBuf::from(&glslc)),
        ("the static SentencePiece (run scripts/build-windows.sh)", prefix.join("lib/sentencepiece.lib")),
    ] {
        if !path.is_file() {
            panic!("{} is missing: {what}", path.display());
        }
    }
    flags.push(format!("-DCMAKE_TOOLCHAIN_FILE={}", toolchain.display()));
    flags.push(format!("-DVulkan_INCLUDE_DIR={}", sdk.join("include").display()));
    flags.push(format!("-DVulkan_LIBRARY={}", sdk.join("lib/vulkan-1.lib").display()));
    flags.push(format!("-DVulkan_GLSLC_EXECUTABLE={glslc}"));
    flags.push(format!("-DCMAKE_PREFIX_PATH={}", prefix.display()));
    flags.push(format!("-DCMAKE_PROJECT_INCLUDE={}", root.join("scripts/windows-cross.cmake").display()));
    flags.push(format!("-DCMAKE_ARCHIVE_OUTPUT_DIRECTORY={}", target_dir.join("nemo-build/implib").display()));
    format!("-DCMAKE_CXX_FLAGS=-I{}", root.join("third_party/spirv-headers/include").display())
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=SH_NEMO_REBUILD");
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let (macos, windows) = (os == "macos", os == "windows");
    let src = root.join("third_party/NeMo-Speech.cpp");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    // OUT_DIR is target/<profile>/build/<pkg>-<hash>/out
    let profile_dir = out_dir.ancestors().nth(3).unwrap().to_path_buf();
    let target_dir = profile_dir.parent().unwrap().to_path_buf();
    let build = target_dir.join("nemo-build");
    fs::create_dir_all(&build).unwrap();

    let backend: &[&str] = if macos {
        METAL_FLAGS
    } else if windows {
        WINDOWS_FLAGS
    } else {
        VULKAN_FLAGS
    };
    let mut flags: Vec<String> = backend.iter().chain(FLAGS).map(|f| f.to_string()).collect();
    if windows {
        // Everything links into the executable, see scripts/windows-cross.cmake.
        flags.retain(|f| f != "-DBUILD_SHARED_LIBS=ON");
        flags.push("-DBUILD_SHARED_LIBS=OFF".to_string());
    }
    let cxx_flags = if windows {
        windows_flags(&target_dir, &root, &mut flags)
    } else if macos {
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
    let generator = if macos { "Unix Makefiles" } else { "Ninja" };
    let marker = if macos { "Makefile" } else { "build.ninja" };
    let head = submodule_head(&src);
    let stamp_path = build.join("head.stamp");
    let stamp = format!("{head}\n{}\n{cxx_flags}\n", flags.join(" "));
    let configured = build.join(marker).exists()
        && fs::read_to_string(&stamp_path).map(|s| s == stamp).unwrap_or(false)
        && env::var_os("SH_NEMO_REBUILD").is_none();
    if !configured {
        // A stale cache would keep values the toolchain files seed from the first configure.
        let _ = fs::remove_file(build.join("CMakeCache.txt"));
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
    // Windows has no rpath: the DLLs sit in the executable's own directory.
    let lib_dir = if windows { profile_dir.clone() } else { profile_dir.join("lib") };
    if bin.is_dir() {
        copy_libs(&bin, &lib_dir, &os);
    }
    copy_sherpa(&lib_dir, &os);

    if windows {
        // Every static archive of the build, SentencePiece and the Vulkan loader, in one link.
        let implib = build.join("implib");
        println!("cargo:rustc-link-arg-bins=/LIBPATH:{}", implib.display());
        println!("cargo:rustc-link-arg-bins=/LIBPATH:{}", target_dir.join("deps/sentencepiece/lib").display());
        println!("cargo:rustc-link-arg-bins=/LIBPATH:{}", vulkan_sdk().join("lib").display());
        let mut libs: Vec<String> = fs::read_dir(&implib)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .filter(|n| n.ends_with(".lib"))
            .collect();
        libs.sort();
        for lib in libs.iter().map(String::as_str).chain(["sentencepiece.lib", "vulkan-1.lib", "advapi32.lib"]) {
            println!("cargo:rustc-link-arg-bins={lib}");
        }
        // A machine without a Vulkan loader must still start the exe, see vulkan_fallback in src/main.rs.
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:vulkan-1.dll");
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
        return;
    }
    println!("cargo:rustc-link-arg-bins=-L{}", lib_dir.display());
    for lib in ["nemo_speech_asr_c", "ggml", "ggml-base"] {
        println!("cargo:rustc-link-arg-bins=-l{lib}");
    }
    if macos {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,@loader_path/lib");
    } else {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN/lib");
        println!("cargo:rustc-link-arg-bins=-Wl,--disable-new-dtags");
    }
}
