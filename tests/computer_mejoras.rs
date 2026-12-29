//! Tests de `computer.disk_memory([ruta])`: disco (total/libre/
//! usado/porcentaje) + RAM, ruta por defecto/archivo/carpeta,
//! errores e `info()` extendido con disco/RAM.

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
        "tensorlang_computerdm_{}_{}_{}_{}",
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
fn disk_memory_sin_ruta_usa_la_carpeta_actual() {
    let dir = unique_dir("default");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect computer
let d = computer.disk_memory()
write(d.total > 0)
write(d.libre >= 0)
write(d.libre_total >= 0)
write(d.usado >= 0)
write(d.usado + d.libre_total == d.total)
write(d.libre <= d.total)
write(d.porcentaje_usado >= 0.0)
write(d.porcentaje_usado <= 100.0)
write(d.ram_total >= 0)
write(d.ram_libre >= 0)
write(d.ram_libre <= d.ram_total)
"#,
    ));
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 11, "stdout: {:?}", stdout);
    assert!(
        lines.iter().all(|line| *line == "true"),
        "todas las comparaciones deberian ser true: {:?}",
        stdout
    );
}

#[test]
fn disk_memory_con_ruta_de_archivo_usa_su_carpeta() {
    let dir = unique_dir("archivo");
    let sub = dir.join("sub");
    fs::create_dir_all(&sub).expect("crear subcarpeta");
    fs::write(sub.join("dato.txt"), b"hola").expect("escribir archivo");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect computer
let d = computer.disk_memory("sub/dato.txt")
write(d.total > 0)
write(d.ruta == "sub/dato.txt")
let c = computer.disk_memory("sub")
write(c.total > 0)
write(c.total == d.total)
"#,
    ));
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 4, "stdout: {:?}", stdout);
    assert!(
        lines.iter().all(|line| *line == "true"),
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn disk_memory_ruta_inexistente_es_error() {
    let dir = unique_dir("noexiste");
    let output = run_program(
        &dir,
        "collect computer\nlet d = computer.disk_memory(\"noexiste_xyz_123\")\n",
    );
    assert_error_contains(&output, "no existe la ruta");
}

#[test]
fn disk_memory_argumentos_invalidos_son_error() {
    let dir = unique_dir("args");
    let output = run_program(
        &dir,
        "collect computer\nlet d = computer.disk_memory(\".\", \"extra\")\n",
    );
    assert_error_contains(&output, "espera 0 o 1 argumentos");

    let output = run_program(
        &dir,
        "collect computer\nlet d = computer.disk_memory(123)\n",
    );
    assert_error_contains(&output, "debe ser un stringt");

    let output = run_program(
        &dir,
        "collect computer\nlet d = computer.disk_memory(\"\")\n",
    );
    assert_error_contains(&output, "no puede estar vacía");
}

#[test]
fn info_incluye_disco_y_ram() {
    let dir = unique_dir("info");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect computer
let i = computer.info()
write(i.disco_total > 0)
write(i.disco_libre >= 0)
write(i.disco_libre <= i.disco_total)
write(i.ram_total >= 0)
write(i.ram_libre >= 0)
write(i.ram_libre <= i.ram_total)
"#,
    ));
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 6, "stdout: {:?}", stdout);
    assert!(
        lines.iter().all(|line| *line == "true"),
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn disk_memory_via_import_de_miembro() {
    let dir = unique_dir("import");
    let stdout = assert_success(&run_program(
        &dir,
        r#"of computer collect disk_memory
let d = disk_memory()
write(d.total > 0)
"#,
    ));
    assert_eq!(stdout.trim(), "true", "stdout: {:?}", stdout);
}
