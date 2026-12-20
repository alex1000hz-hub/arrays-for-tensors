//! Tests de integración de librerías (`collect`), empezando por `computer`.
//!
//! Ejecutan el binario como caja negra. No afirman valores concretos de
//! hardware/SO (varía por máquina): solo tipos, no-vacío y errores.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn ensure_end(source: &str) -> String {
    if source.trim_end().ends_with("<end>") {
        source.to_string()
    } else {
        format!("{}\n<end>\n", source.trim_end())
    }
}

fn run_source(label: &str, source: &str) -> Output {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path: PathBuf = std::env::temp_dir().join(format!(
        "tensorlang_lib_{}_{}_{}_{}.tlang",
        label,
        std::process::id(),
        nanos,
        n
    ));
    fs::write(&path, ensure_end(source)).expect("escribir programa temporal");
    let result = Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg(&path)
        .stdin(Stdio::null())
        .output();
    let _ = fs::remove_file(&path);
    result.expect("ejecutar el binario tensorlang")
}

fn run_source_with_env(label: &str, source: &str, env: &[(&str, &str)]) -> Output {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path: PathBuf = std::env::temp_dir().join(format!(
        "tensorlang_lib_{}_{}_{}_{}.tlang",
        label,
        std::process::id(),
        nanos,
        n
    ));
    fs::write(&path, ensure_end(source)).expect("escribir programa temporal");
    let mut command = Command::new(env!("CARGO_BIN_EXE_tensorlang"));
    command.arg(&path).stdin(Stdio::null());
    for (key, value) in env {
        command.env(key, value);
    }
    let result = command.output();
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
        "se esperaba exit 0 y se obtuvo {:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(output),
        stderr_of(output)
    );
    stdout_of(output)
}

fn assert_error_contains(output: &Output, needle: &str) {
    assert!(
        !output.status.success(),
        "se esperaba exit != 0 y se obtuvo {:?}",
        output.status
    );
    assert!(
        stderr_of(output).contains(needle),
        "stderr {:?} debería contener {:?}",
        stderr_of(output),
        needle
    );
}

fn assert_bool_text(text: &str) {
    let trimmed = text.trim();
    assert!(
        trimmed == "true" || trimmed == "false",
        "se esperaba 'true' o 'false', se obtuvo {:?}",
        trimmed
    );
}

fn assert_nonempty_line(text: &str) {
    let trimmed = text.trim();
    assert!(!trimmed.is_empty(), "se esperaba texto no vacío");
    assert!(
        !trimmed.contains('\n'),
        "se esperaba una sola línea, se obtuvo {:?}",
        trimmed
    );
}

#[test]
fn collect_solo_no_imprime_ni_falla() {
    // Lazy: el collect solo registra el proxy, no ejecuta nada.
    let output = run_source("collect_solo", "collect computer\n");
    assert_eq!(assert_success(&output), "");
}

#[test]
fn collect_os_no_vacio() {
    let output = run_source("collect_os", "collect computer\nwrite(computer.os())\n");
    assert_nonempty_line(&assert_success(&output));
}

#[test]
fn collect_processor_no_vacio() {
    let output = run_source(
        "collect_processor",
        "collect computer\nwrite(computer.processor())\n",
    );
    assert_nonempty_line(&assert_success(&output));
}

#[test]
fn collect_gpu_available_es_bool() {
    let output = run_source(
        "collect_gpu",
        "collect computer\nwrite(computer.gpu.available())\n",
    );
    assert_bool_text(&assert_success(&output));
}

#[test]
fn collect_cuda_available_es_bool() {
    let output = run_source(
        "collect_cuda",
        "collect computer\nwrite(computer.cuda.available())\n",
    );
    assert_bool_text(&assert_success(&output));
}

#[test]
fn formas_cortas_tras_collect() {
    let source = concat!(
        "collect computer\n",
        "write(os())\n",
        "write(processor())\n",
        "write(gpu.available())\n",
        "write(cuda.available())\n",
    );
    let output = run_source("formas_cortas", source);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 4, "se esperaban 4 líneas: {:?}", stdout);
    assert_nonempty_line(lines[0]);
    assert_nonempty_line(lines[1]);
    assert_bool_text(lines[2]);
    assert_bool_text(lines[3]);
}

#[test]
fn collect_miembro_desconocido_falla() {
    let output = run_source(
        "miembro_bad",
        "collect computer\nwrite(computer.noexiste())\n",
    );
    assert_error_contains(&output, "no tiene");
}

#[test]
fn collect_libreria_desconocida_falla() {
    let output = run_source("lib_bad", "collect noexiste\n");
    assert_error_contains(&output, "noexiste");
}

#[test]
fn usar_computer_sin_collect_falla() {
    let output = run_source("sin_collect", "write(computer.os())\n");
    assert!(
        !output.status.success(),
        "sin collect debería fallar, stdout: {:?}",
        stdout_of(&output)
    );
}

#[test]
fn computer_nuevos_miembros() {
    let source = concat!(
        "collect computer\n",
        "write(computer.arch())\n",
        "write(computer.cores())\n",
        "write(computer.gpu.name())\n",
        "write(computer.gpu.count())\n",
        "write(computer.cuda.version())\n",
        "write(arch())\n",
        "write(cores())\n",
    );
    let output = run_source("computer_nuevos", source);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 7, "stdout: {:?}", stdout);
    assert_nonempty_line(lines[0]);
    let cores: i64 = lines[1].trim().parse().expect("cores debe ser un entero");
    assert!(cores >= 1, "cores: {}", cores);
    let count: i64 = lines[3]
        .trim()
        .parse()
        .expect("gpu.count debe ser un entero");
    assert!(count >= 0, "gpu.count: {}", count);
    assert_nonempty_line(lines[6]);
}

#[test]
fn computer_env_lee_existente_usa_defecto_y_falla() {
    let key = format!(
        "TENSORLANG_ENV_TEST_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::SeqCst)
    );
    let source = format!(
        "collect computer\nwrite(computer.env(\"{}\", \"respaldo\"))\n",
        key
    );
    let output = run_source_with_env("env_existente", &source, &[(key.as_str(), "valor-real")]);
    assert_eq!(assert_success(&output).trim_end(), "valor-real");

    let missing = format!(
        "TENSORLANG_ENV_FALTA_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::SeqCst)
    );
    let source = format!(
        "collect computer\nwrite(computer.env(\"{}\", \"respaldo\"))\nwrite(env(\"{}\", \"corto\"))\n",
        missing, missing
    );
    let output = run_source("env_defecto", &source);
    assert_eq!(assert_success(&output), "respaldo\ncorto\n");

    let source = format!("collect computer\nwrite(computer.env(\"{}\"))\n", missing);
    let output = run_source("env_falta", &source);
    assert_error_contains(&output, "no está definida");

    let source = format!(
        "collect computer\nwrite(computer.env(\"{}\", 123))\n",
        missing
    );
    let output = run_source("env_defecto_tipo", &source);
    assert_error_contains(&output, "valor por defecto");
}

#[test]
fn computer_nuevas_consultas_y_formas_cortas() {
    let source = concat!(
        "collect computer\n",
        "write(computer.cwd() == cwd())\n",
        "write(computer.home() == home())\n",
        "write(computer.temp() == temp())\n",
        "write(computer.user() == user())\n",
        "write(computer.pid() == pid())\n",
        "write(cwd())\n",
        "write(home())\n",
        "write(temp())\n",
        "write(user())\n",
        "write(pid())\n",
    );
    let output = run_source("computer_cortas", source);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 10, "stdout: {:?}", stdout);
    for (index, expected) in lines.iter().take(5).enumerate() {
        assert_eq!(*expected, "true", "comparación {}: {:?}", index, stdout);
    }
    for (index, line) in lines.iter().enumerate().skip(5).take(4) {
        assert_nonempty_line(line);
        assert!(
            !line.contains('\\'),
            "la salida {} debería usar '/': {:?}",
            index,
            line
        );
    }
    let pid: i64 = lines[9].trim().parse().expect("pid debe ser un entero");
    assert!(pid > 0, "pid: {}", pid);
}

#[test]
fn computer_info_expone_todos_los_campos() {
    let source = concat!(
        "collect computer\n",
        "let i = computer.info()\n",
        "write(i.os == os())\n",
        "write(i.arch == arch())\n",
        "write(i.cores == cores())\n",
        "write(i.hostname == hostname())\n",
        "write(i.processor == processor())\n",
        "write(i.user == user())\n",
        "write(i.home == home())\n",
        "write(i.cwd == cwd())\n",
        "write(i.temp == temp())\n",
        "write(i.pid == pid())\n",
        "write(i.gpu_available == gpu.available())\n",
        "write(i.gpu_name == gpu.name())\n",
        "write(i.gpu_count == gpu.count())\n",
        "write(i.cuda_available == cuda.available())\n",
        "write(i.cuda_version == cuda.version())\n",
        "write(i.cores >= 1)\n",
        "write(i.pid > 0)\n",
    );
    let output = run_source("computer_info", source);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 17, "stdout: {:?}", stdout);
    assert!(
        lines.iter().all(|line| *line == "true"),
        "todas las comparaciones deberían ser true: {:?}",
        stdout
    );

    let missing = run_source(
        "computer_info_name",
        "collect computer\nlet i = computer.info()\nwrite(i.name)\n",
    );
    assert_error_contains(&missing, "no tiene el campo 'name'");

    let arity = run_source(
        "computer_cwd_arity",
        "collect computer\nwrite(computer.cwd(1))\n",
    );
    assert_error_contains(&arity, "espera 0 argumentos");
}
