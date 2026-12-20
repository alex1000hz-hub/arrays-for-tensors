//! Tests de integración de la librería `time` (`collect time`):
//! reloj Unix (`time.time`) y espera (`time.sleep`).

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn run_source(label: &str, source: &str) -> Output {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path: PathBuf = std::env::temp_dir().join(format!(
        "tensorlang_time_{}_{}_{}_{}.tlang",
        label,
        std::process::id(),
        nanos,
        n
    ));
    let code = if source.trim_end().ends_with("<end>") {
        source.to_string()
    } else {
        format!("{}\n<end>\n", source.trim_end())
    };
    fs::write(&path, code).expect("escribir programa temporal");
    let result = Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg(&path)
        .stdin(Stdio::null())
        .output();
    let _ = fs::remove_file(&path);
    result.expect("ejecutar el binario tensorlang")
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
        "se esperaba exit != 0\nstdout: {:?}",
        stdout_of(output)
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
fn time_time_es_unix_y_sleep_duerme() {
    let output = run_source(
        "time_basico",
        "collect time\nlet inicio = time.time()\nwrite(inicio > 1700000000)\ntime.sleep(0.05)\nlet fin = time.time()\nwrite(fin > inicio)\n",
    );
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines, vec!["true", "true"], "stdout: {:?}", stdout);
}

#[test]
fn time_sleep_rechaza_negativos_y_tipos_invalidos() {
    let output = run_source("time_sleep_negativo", "collect time\ntime.sleep(-1)\n");
    assert_error_contains(&output, "time.sleep espera segundos >= 0");

    let output = run_source("time_sleep_texto", "collect time\ntime.sleep(\"1\")\n");
    assert_error_contains(&output, "time.sleep espera un número de segundos");
}

#[test]
fn time_miembro_desconocido_lista_disponibles() {
    let output = run_source("time_miembro", "collect time\nwrite(time.noexiste)\n");
    assert_error_contains(&output, "no tiene 'noexiste'");
    assert_error_contains(&output, "time, sleep");
}

#[test]
fn time_time_sin_argumentos() {
    let output = run_source("time_argumentos", "collect time\nwrite(time.time(1))\n");
    assert_error_contains(&output, "time.time espera 0 argumentos");
}
