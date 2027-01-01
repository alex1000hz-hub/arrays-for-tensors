//! Tests de integración del segundo lote de upgrades (sin
//! commitear hasta el final): `time.cronometro`/`duracion`,
//! `computer.bateria`, `paths` BOM + alias ES, y `metrics` macro.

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
        "tensorlang_lote2_{}_{}_{}_{}",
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
fn cronometro_transcurrido_vuelta_y_reinicio() {
    let dir = unique_dir("crono");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect time
let c = time.cronometro()
time.sleep(0.05)
let t = c.transcurrido()
write(t >= 0.03)
c.reiniciar()
write(c.transcurrido() < t)
let vuelta = c.vuelta()
write(vuelta >= 0.0)
write(c.duracion_modelo().total_segundos >= 0.0)
"#,
    ));
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 4, "stdout: {:?}", stdout);
    assert!(
        lines.iter().all(|line| *line == "true"),
        "stdout: {:?}",
        stdout
    );

    let output = run_program(
        &dir,
        "collect time\nlet c = time.cronometro()\nwrite(c.noexiste())\n",
    );
    assert_error_contains(&output, "no tiene el método");
}

#[test]
fn duracion_descompone_segundos() {
    let dir = unique_dir("duracion");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect time
let d = time.duracion(90061.0)
write(d.dias, d.horas, d.minutos, d.segundos)
let z = time.duracion(0)
write(z.dias, z.horas, z.minutos, z.segundos, z.total_segundos)
"#,
    ));
    assert!(stdout.contains("1 1 1 1"), "stdout: {:?}", stdout);
    assert!(stdout.contains("0 0 0 0"), "stdout: {:?}", stdout);

    let output = run_program(&dir, "collect time\nlet d = time.duracion(-5.0)\n");
    assert_error_contains(&output, "segundos >= 0");
}

#[test]
fn bateria_modelo_coherente() {
    let dir = unique_dir("bateria");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect computer
let b = computer.bateria()
write(b.porcentaje >= -1)
write(b.porcentaje <= 100)
write(b.porcentaje >= 0 || b.disponible == false || b.porcentaje == -1)
"#,
    ));
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 3, "stdout: {:?}", stdout);
    assert!(
        lines.iter().all(|line| *line == "true"),
        "stdout: {:?}",
        stdout
    );

    let output = run_program(&dir, "collect computer\nwrite(computer.bateria(1))\n");
    assert_error_contains(&output, "espera 0 argumentos");
}

#[test]
fn paths_leer_escribir_y_bom() {
    let dir = unique_dir("paths");
    fs::create_dir_all(&dir).expect("crear carpeta del test");
    fs::write(dir.join("bom.txt"), "\u{FEFF}hola bom").expect("escribir bom");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect paths
write(paths.leer("bom.txt") == "hola bom")
write(paths.escribir("salida.txt", "texto plano"))
write(paths.leer("salida.txt") == "texto plano")
write(paths.read("salida.txt") == "texto plano")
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
fn metrics_macro_desde_matriz() {
    let dir = unique_dir("macro");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect metrics
let m = [[2, 1, 0], [1, 3, 0], [0, 0, 4]]
let mm = metrics.metricas_macro(m)
write(mm.clases == 3)
write(mm.precision > 0.8 && mm.precision < 0.81)
write(mm.recall > 0.8 && mm.recall < 0.81)
write(mm.f1 > 0.8 && mm.f1 < 0.81)
write(metrics.precision_macro(m) == mm.precision)
write(metrics.recall_macro(m) == mm.recall)
write(metrics.f1_macro(m) == mm.f1)
let perfecta = [[5, 0], [0, 5]]
write(metrics.f1_macro(perfecta) == 1.0)
"#,
    ));
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 8, "stdout: {:?}", stdout);
    assert!(
        lines.iter().all(|line| *line == "true"),
        "stdout: {:?}",
        stdout
    );

    let output = run_program(
        &dir,
        "collect metrics\nwrite(metrics.f1_macro([[1, 2, 3], [4, 5, 6]]))\n",
    );
    assert_error_contains(&output, "cuadrada");

    let output = run_program(&dir, "collect metrics\nwrite(metrics.metricas_macro(5))\n");
    assert_error_contains(&output, "lista");
}
