//! Tests de integración de la librería `cuda` y del despacho a GPU.
//!
//! Ejecutan el binario como caja negra. Sin la feature `cuda` (el build
//! por defecto de `cargo test`) todo debe responder `false` y seguir en
//! CPU; con la feature pero sin GPU, igual. Con GPU (p. ej. Colab), las
//! comparaciones CPU-vs-GPU de abajo verifican paridad real.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn unique_dir(label: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "tensorlang_cuda_{}_{}_{}_{}",
        label,
        std::process::id(),
        nanos,
        n
    ))
}

fn ensure_end(source: &str) -> String {
    if source.trim_end().ends_with("<end>") {
        source.to_string()
    } else {
        format!("{}\n<end>\n", source.trim_end())
    }
}

fn run_program(dir: &Path, source: &str) -> Output {
    run_program_env(dir, source, &[])
}

fn run_program_env(dir: &Path, source: &str, envs: &[(&str, &str)]) -> Output {
    fs::create_dir_all(dir).expect("crear carpeta temporal");
    let path = dir.join("prog.tlang");
    fs::write(&path, ensure_end(source)).expect("escribir programa temporal");
    let mut command = Command::new(env!("CARGO_BIN_EXE_tensorlang"));
    command
        .arg(&path)
        .current_dir(dir)
        .stdin(Stdio::null())
        .envs(envs.iter().copied());
    command.output().expect("ejecutar el binario tensorlang")
}

fn stdout_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn assert_success(output: &Output) -> String {
    assert!(
        output.status.success(),
        "exit={:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(output),
        stderr_of(output)
    );
    stdout_of(output)
}

fn assert_error_contains(output: &Output, needle: &str) {
    assert!(
        !output.status.success(),
        "se esperaba error con '{}'\nstdout: {:?}\nstderr: {:?}",
        needle,
        stdout_of(output),
        stderr_of(output)
    );
    let stderr = stderr_of(output);
    assert!(
        stderr.contains(needle),
        "stderr debería contener '{}': {:?}",
        needle,
        stderr
    );
}

#[test]
fn cuda_estado_y_toggles() {
    let dir = unique_dir("estado");
    let code = r#"collect cuda
write(cuda.compiled())
write(cuda.disponible())
write(cuda.enabled())
write(cuda.disable())
write(cuda.enabled())
write(cuda.activar())
write(cuda.precision())
write(cuda.nombre().len == 0 || cuda.available())
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    let compiled = stdout.lines().next().unwrap_or("");
    // compiled() solo es true si el binario se buildeó con la feature.
    assert_eq!(
        compiled,
        if cfg!(feature = "cuda") {
            "true"
        } else {
            "false"
        }
    );
    assert!(
        stdout.contains("\nok\n"),
        "el programa debería llegar al final: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cuda_info_y_error_limpio() {
    let dir = unique_dir("info");
    let code = r#"collect cuda
write(cuda.info())
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    for needle in [
        "cuda compilado:",
        "disponible:",
        "dispositivos:",
        "activo:",
        "precision:",
    ] {
        assert!(
            stdout.contains(needle),
            "info sin '{}': {:?}",
            needle,
            stdout
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cuda_paridad_cpu_gpu_en_ops_grandes() {
    // Con GPU compara CPU vs GPU de verdad (tolerancia f64); sin GPU
    // ambas corridas son CPU y la diferencia es 0. En los dos casos el
    // programa debe terminar bien y reportar "true".
    let dir = unique_dir("paridad");
    let code = r#"collect cuda
let a = randn(256, 256)
let b = randn(256, 256)
cuda.disable()
let m_cpu = a @ b
let e_cpu = a * b + a
let s_cpu = a.sum()
let r_cpu = a.sum(1)
cuda.enable()
let m_gpu = a @ b
let e_gpu = a * b + a
let s_gpu = a.sum()
let r_gpu = a.sum(1)
write((m_cpu - m_gpu).abs().sum() < 1.0)
write((e_cpu - e_gpu).abs().sum() < 1.0)
let diff_s = s_cpu - s_gpu
write(diff_s < 0.01 && diff_s > -0.01)
write((r_cpu - r_gpu).abs().sum() < 1.0)
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert_eq!(
        stdout, "true\ntrue\ntrue\ntrue\nok\n",
        "stdout: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cuda_division_por_cero_grande_sigue_dando_error() {
    // Aunque haya GPU, dividir por cero debe dar el error claro de CPU,
    // nunca inf silencioso calculado en un kernel.
    let dir = unique_dir("divcero");
    let code = r#"collect cuda
cuda.enable()
let a = randn(256, 256)
let z = zeros(256, 256)
write(a / z)
"#;
    let output = run_program(&dir, code);
    assert_error_contains(&output, "División por cero");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cuda_env_apaga_la_gpu() {
    let dir = unique_dir("env0");
    let code = r#"collect cuda
write(cuda.enabled())
"#;
    let output = run_program_env(&dir, code, &[("TENSORLANG_CUDA", "0")]);
    let stdout = assert_success(&output);
    assert_eq!(stdout, "false\n", "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cuda_count_cero_sin_gpu() {
    // Sin la feature (build por defecto) el conteo es 0 siempre; con
    // la feature y sin GPU también. Con GPU sería >= 1.
    let dir = unique_dir("count");
    let code = "collect cuda\nwrite(cuda.count())\nwrite(cuda.dispositivos())\n";
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    let first: i64 = stdout
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .parse()
        .unwrap_or(-1);
    assert!(first >= 0, "count debería ser un entero >= 0: {:?}", stdout);
    if !cfg!(feature = "cuda") {
        assert_eq!(first, 0, "sin --features cuda el conteo es 0: {:?}", stdout);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cuda_miembro_inexistente() {
    let dir = unique_dir("noexiste");
    let code = "collect cuda\nlet x = cuda.noexiste()";
    let output = run_program(&dir, code);
    assert_error_contains(&output, "no tiene 'noexiste'");
    let _ = fs::remove_dir_all(&dir);
}
