//! Tests de integración de las fechas de `time`: `fecha([ts])`
//! (UTC, dia_semana 0=lunes), `formatear(ts, patron)` y
//! `desde_texto(texto[, patron])` con ida y vuelta.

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
        "tensorlang_timefechas_{}_{}_{}_{}",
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
    fs::create_dir_all(dir).expect("crear carpeta temporal");
    let path = dir.join("prog.tlang");
    fs::write(&path, ensure_end(source)).expect("escribir programa temporal");
    Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg(&path)
        .current_dir(dir)
        .stdin(Stdio::null())
        .output()
        .expect("ejecutar el binario tensorlang")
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
    let stderr = stderr_of(output);
    assert!(
        !output.status.success() && stderr.contains(needle),
        "se esperaba error con {:?}\nexit={:?}\nstdout: {:?}\nstderr: {:?}",
        needle,
        output.status,
        stdout_of(output),
        stderr
    );
}

#[test]
fn fecha_del_epoch_y_de_un_bisiesto() {
    let dir = unique_dir("epoch");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect time
let e = time.fecha(0)
write(e.anio, e.mes, e.dia, e.hora, e.minuto, e.segundo, e.dia_semana)
let b = time.fecha(951825600)
write(b.anio, b.mes, b.dia, b.hora, b.dia_semana)
let n = time.fecha(-1)
write(n.anio, n.mes, n.dia, n.segundo, n.dia_semana)
"#,
    ));
    assert!(stdout.contains("1970 1 1 0 0 0 3"), "stdout: {:?}", stdout);
    assert!(stdout.contains("2000 2 29 12 1"), "stdout: {:?}", stdout);
    assert!(stdout.contains("1969 12 31 59 2"), "stdout: {:?}", stdout);
}

#[test]
fn fecha_sin_argumento_es_ahora() {
    let dir = unique_dir("ahora");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect time
let f = time.fecha()
write(f.anio > 2000)
write(f.mes >= 1)
write(f.mes <= 12)
write(f.dia >= 1)
write(f.dia <= 31)
write(f.dia_semana >= 0)
write(f.dia_semana <= 6)
"#,
    ));
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 7, "stdout: {:?}", stdout);
    assert!(
        lines.iter().all(|line| *line == "true"),
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn formatear_con_patrones() {
    let dir = unique_dir("formato");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect time
write(time.formatear(951825600, "%Y-%m-%d %H:%M:%S"))
write(time.formatear(951825600, "%d/%m/%y"))
write(time.formatear(951825600, "dia %j al %%100"))
write(time.formatear(0, "%Y"))
"#,
    ));
    assert!(
        stdout.contains("2000-02-29 12:00:00"),
        "stdout: {:?}",
        stdout
    );
    assert!(stdout.contains("29/02/00"), "stdout: {:?}", stdout);
    assert!(stdout.contains("dia 060 al %100"), "stdout: {:?}", stdout);
    assert!(stdout.contains("1970\n"), "stdout: {:?}", stdout);
}

#[test]
fn desde_texto_ida_y_vuelta() {
    let dir = unique_dir("vuelta");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect time
let ts = time.desde_texto("2026-12-28 20:30:15")
write(time.formatear(ts, "%Y-%m-%d %H:%M:%S"))
let f = time.fecha(ts)
write(f.anio, f.mes, f.dia, f.hora, f.minuto, f.segundo)
let d = time.desde_texto("2026-12-28")
write(time.fecha(d).hora, time.fecha(d).minuto)
let c = time.desde_texto("28/12/2026", "%d/%m/%Y")
write(c == d)
write(time.desde_texto("2000-02-29 12:00:00") == 951825600.0)
"#,
    ));
    assert!(
        stdout.contains("2026-12-28 20:30:15"),
        "stdout: {:?}",
        stdout
    );
    assert!(
        stdout.contains("2026 12 28 20 30 15"),
        "stdout: {:?}",
        stdout
    );
    assert!(stdout.contains("0 0\n"), "stdout: {:?}", stdout);
    assert!(stdout.contains("true\ntrue"), "stdout: {:?}", stdout);
}

#[test]
fn fechas_errores_claros() {
    let dir = unique_dir("errores");
    let output = run_program(&dir, "collect time\nlet f = time.fecha(\"ayer\")\n");
    assert_error_contains(&output, "espera un timestamp");

    let output = run_program(&dir, "collect time\nlet f = time.fecha(0, 1)\n");
    assert_error_contains(&output, "espera 0 o 1 argumentos");

    let output = run_program(&dir, "collect time\nwrite(time.formatear(0, \"%Q\"))\n");
    assert_error_contains(&output, "no soportado");

    let output = run_program(&dir, "collect time\nwrite(time.formatear(0))\n");
    assert_error_contains(&output, "espera 2 argumentos");

    let output = run_program(
        &dir,
        "collect time\nlet t = time.desde_texto(\"2023-02-29\")\n",
    );
    assert_error_contains(&output, "no se pudo interpretar");

    let output = run_program(&dir, "collect time\nlet t = time.desde_texto(123)\n");
    assert_error_contains(&output, "debe ser un stringt");
}
