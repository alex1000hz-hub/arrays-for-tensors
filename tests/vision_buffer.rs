//! Tests del configurador de buffer de `live.on`: precarga por
//! adelantado sin adelantar la posición entregada, formas
//! `buffer=60` / `{buffer := 60}` / número pelado, y errores.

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
        "tensorlang_visionbuf_{}_{}_{}_{}",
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

fn foto_ppm(r: u8, g: u8, b: u8) -> Vec<u8> {
    let mut bytes = b"P6\n4 2\n255\n".to_vec();
    for _ in 0..8 {
        bytes.extend_from_slice(&[r, g, b]);
    }
    bytes
}

fn escribir_frames(dir: &Path) {
    let frames = dir.join("frames");
    fs::create_dir_all(&frames).expect("crear frames");
    fs::write(frames.join("f2.ppm"), foto_ppm(0, 0, 255)).expect("f2");
    fs::write(frames.join("f0.ppm"), foto_ppm(255, 0, 0)).expect("f0");
    fs::write(frames.join("f1.ppm"), foto_ppm(0, 255, 0)).expect("f1");
}

#[test]
fn buffer_nombrado_precarga_sin_adelantar_posicion() {
    let dir = unique_dir("buf60");
    escribir_frames(&dir);
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect vision
let v = live.on("frames", buffer=2)
let a = v.siguiente()
write(a.pixel(0, 0), v.posicion)
write(v.quemar())
let b = v.siguiente()
write(b.pixel(0, 0), v.posicion)
let c = v.siguiente()
write(c.pixel(0, 0), v.posicion)
write(v.siguiente() == nil, v.posicion)
"#,
    ));
    // Con buffer=2 el primero ya precargó los 3, pero la posición
    // cuenta entregados: 1, 2, 3. Quemar antes de entregar el verde
    // solo quema el rojo ya entregado (1).
    assert!(stdout.contains("[255, 0, 0] 1"), "stdout: {:?}", stdout);
    assert!(stdout.contains("1\n"), "stdout: {:?}", stdout);
    assert!(stdout.contains("[0, 255, 0] 2"), "stdout: {:?}", stdout);
    assert!(stdout.contains("[0, 0, 255] 3"), "stdout: {:?}", stdout);
    assert!(stdout.contains("true 3"), "stdout: {:?}", stdout);
}

#[test]
fn buffer_como_model_y_como_numero() {
    let dir = unique_dir("bufformas");
    escribir_frames(&dir);
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect vision
let v1 = live.on("frames", {buffer := 1})
write(v1.siguiente().pixel(0, 0))
let v2 = live.on("frames", 1)
write(v2.siguiente().pixel(0, 0))
write("formas ok")
"#,
    ));
    assert_eq!(
        stdout.matches("[255, 0, 0]").count(),
        2,
        "stdout: {:?}",
        stdout
    );
    assert!(stdout.contains("formas ok"), "stdout: {:?}", stdout);
}

#[test]
fn buffer_negativo_es_error() {
    let dir = unique_dir("bufneg");
    escribir_frames(&dir);
    let output = run_program(
        &dir,
        "collect vision\nlet v = live.on(\"frames\", buffer=-1)\n",
    );
    assert_error_contains(&output, "no puede ser negativo");
}

#[test]
fn sin_buffer_default_y_reiniciar() {
    let dir = unique_dir("bufdef");
    escribir_frames(&dir);
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect vision
let v = live.on("frames")
write(v.siguiente().pixel(0, 0), v.posicion)
v.reiniciar()
write(v.posicion, v.siguiente().pixel(0, 0))
"#,
    ));
    assert!(stdout.contains("[255, 0, 0] 1"), "stdout: {:?}", stdout);
    assert!(stdout.contains("0 [255, 0, 0]"), "stdout: {:?}", stdout);
}

#[test]
fn buffer_con_reiniciar_vuelve_a_precargar() {
    let dir = unique_dir("bufre");
    escribir_frames(&dir);
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect vision
let v = live.on("frames", buffer=2)
let a = v.siguiente()
v.reiniciar()
write(v.posicion, v.siguiente().pixel(0, 0), v.siguiente().pixel(0, 0))
"#,
    ));
    assert!(stdout.contains("0 [255, 0, 0]"), "stdout: {:?}", stdout);
    assert!(stdout.contains("[0, 255, 0]"), "stdout: {:?}", stdout);
}
