//! Tests de integración de la librería `python` (Python embebido).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn run_source(label: &str, source: &str) -> Output {
    run_source_with_env(label, source, &[])
}

fn run_source_with_env(label: &str, source: &str, envs: &[(&str, &str)]) -> Output {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path: PathBuf = std::env::temp_dir().join(format!(
        "tensorlang_py_{}_{}_{}_{}.tlang",
        label,
        std::process::id(),
        nanos,
        n
    ));
    fs::write(&path, source).expect("escribir programa temporal");
    let mut command = Command::new(env!("CARGO_BIN_EXE_tensorlang"));
    command.arg(&path).stdin(Stdio::null());
    // Un MATHNOTE_PYTHON del entorno del test no debe tapar el AFT_PYTHON pedido.
    if envs.iter().any(|(key, _)| *key == "AFT_PYTHON") {
        command.env_remove("MATHNOTE_PYTHON");
    }
    for (key, value) in envs {
        command.env(key, value);
    }
    let result = command.output();
    let _ = fs::remove_file(&path);
    result.expect("ejecutar el binario tensorlang")
}

fn unique_temp(label: &str, extension: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "tensorlang_py_{}_{}_{}_{}.{}",
        label,
        std::process::id(),
        nanos,
        n,
        extension
    ))
}

fn escape_path_for_tlang(path: &Path) -> String {
    let raw = path.to_string_lossy().into_owned();
    assert!(
        !raw.contains('"'),
        "el path temporal no debe contener comillas: {:?}",
        raw
    );
    raw.replace('\\', "\\\\")
}

fn stdout_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn assert_success_with_stdout(output: &Output, expected: &str) {
    assert!(
        output.status.success(),
        "exit={:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(output),
        stderr_of(output)
    );
    assert_eq!(stdout_of(output), expected);
}

fn assert_error_contains(output: &Output, needle: &str) {
    assert!(
        !output.status.success(),
        "se esperaba exit != 0\nstdout: {:?}\nstderr: {:?}",
        stdout_of(output),
        stderr_of(output)
    );
    let stderr = stderr_of(output);
    assert!(
        stderr.contains(needle),
        "stderr {:?} debería contener {:?}",
        stderr,
        needle
    );
}

#[test]
fn exect_imprime_con_print() {
    let output = run_source(
        "exect_print",
        "python.exect = (\n    Print(\"hola mundo\")\n)\n<end>\n",
    );
    assert_success_with_stdout(&output, "hola mundo\n");
}

#[test]
fn exect_save_devuelve_variables_a_aft() {
    let output = run_source(
        "exect_save",
        "python.exect.save = (\n    a = 5\n)\nwrite(a)\n<end>\n",
    );
    assert_success_with_stdout(&output, "5\n");
}

#[test]
fn exect_recibe_variables_de_aft() {
    let output = run_source(
        "exect_vars",
        "let x = 7\npython.exect = (\n    print(x + 1)\n)\n<end>\n",
    );
    assert_success_with_stdout(&output, "8\n");
}

#[test]
fn exect_entiende_variable_externa() {
    let output = run_source(
        "exect_var_externa",
        "let a = 560\npython.exect = (\n    print(a)\n)\n<end>\n",
    );
    assert_success_with_stdout(&output, "560\n");
}

#[test]
fn exect_entiende_variable_de_loop() {
    let output = run_source(
        "exect_var_loop",
        "for i in 0..3 {\n    python.exect = (\n        print(i)\n    )\n}\n<end>\n",
    );
    assert_success_with_stdout(&output, "0\n1\n2\n");
}

#[test]
fn exect_save_modifica_variable_existente() {
    let output = run_source(
        "exect_save_modifica",
        "let b = 1\npython.exect.save = (\n    b = 560\n)\nwrite(b)\n<end>\n",
    );
    assert_success_with_stdout(&output, "560\n");
}

#[test]
fn exect_error_de_python_falla_el_programa() {
    let output = run_source("exect_error", "python.exect = (\n    1 / 0\n)\n<end>\n");
    assert!(!output.status.success(), "stdout: {:?}", stdout_of(&output));
    assert!(
        stderr_of(&output).contains("python.exect"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn version_y_path_reales() {
    let output = run_source(
        "version_path",
        "collect python\nwrite(python.version())\nwrite(python.path())\n<end>\n",
    );
    assert!(
        output.status.success(),
        "exit={:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    let stdout = stdout_of(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "stdout: {:?}", stdout);
    let version = lines[0].trim();
    assert!(!version.is_empty(), "versión vacía");
    assert!(
        version.chars().all(|ch| ch.is_ascii_digit() || ch == '.'),
        "versión inesperada: {:?}",
        version
    );
    assert!(
        version.matches('.').count() >= 2,
        "versión inesperada: {:?}",
        version
    );
    let path = lines[1].trim();
    assert!(!path.is_empty(), "path vacío");
    assert!(!path.contains('\\'), "path con backslash: {:?}", path);
    assert!(path.contains('/'), "path sin '/': {:?}", path);
}

#[test]
fn file_ejecuta_script_e_imprime_stdout() {
    let script = unique_temp("file_ok", "py");
    fs::write(&script, "print(\"hola desde archivo\")\nprint(2 + 3)\n").expect("escribir script");
    let escaped = escape_path_for_tlang(&script);
    let source = format!("collect python\npython.file(\"{}\")\n<end>\n", escaped);
    let output = run_source("file_ok", &source);
    let _ = fs::remove_file(&script);
    assert!(
        output.status.success(),
        "exit={:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    let stdout = stdout_of(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines,
        vec!["hola desde archivo", "5"],
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn file_con_error_falla_con_stderr() {
    let script = unique_temp("file_err", "py");
    fs::write(&script, "raise RuntimeError(\"boom\")\n").expect("escribir script");
    let escaped = escape_path_for_tlang(&script);
    let source = format!("collect python\npython.file(\"{}\")\n<end>\n", escaped);
    let output = run_source("file_err", &source);
    let _ = fs::remove_file(&script);
    assert!(!output.status.success(), "stdout: {:?}", stdout_of(&output));
    let stderr = stderr_of(&output);
    assert!(stderr.contains("El script Python"), "stderr: {:?}", stderr);
    assert!(stderr.contains("boom"), "stderr: {:?}", stderr);
}

#[test]
fn funciones_validan_argumentos() {
    let version = run_source(
        "version_args",
        "collect python\nwrite(python.version(1))\n<end>\n",
    );
    assert_error_contains(&version, "espera 0 argumentos");

    let file = run_source("file_tipo", "collect python\npython.file(123)\n<end>\n");
    assert_error_contains(&file, "espera un stringt");
}

#[test]
fn exect_usa_aft_python_y_reporta_si_no_existe() {
    let nonexistent = unique_temp("python_no_existe", "exe");
    let _ = fs::remove_file(&nonexistent);
    let path_text = nonexistent.display().to_string();
    let output = run_source_with_env(
        "aft_python_bad",
        "python.exect = (\n    print(1)\n)\n<end>\n",
        &[("AFT_PYTHON", path_text.as_str())],
    );
    let stderr = stderr_of(&output);
    assert_error_contains(&output, "No se pudo ejecutar Python");
    assert!(
        stderr.contains(&path_text),
        "stderr {:?} debería nombrar el ejecutable pedido {:?}",
        stderr,
        path_text
    );
}

#[test]
fn exect_respeta_aft_python_timeout() {
    let started = Instant::now();
    let output = run_source_with_env(
        "python_timeout",
        "python.exect = (\n    import time\n    time.sleep(30)\n)\n<end>\n",
        &[("AFT_PYTHON_TIMEOUT", "0.3")],
    );
    let elapsed = started.elapsed();
    assert_error_contains(&output, "superó el tiempo límite");
    assert!(
        elapsed.as_secs() < 8,
        "el timeout de Python tardó demasiado: {:?}",
        elapsed
    );
}
