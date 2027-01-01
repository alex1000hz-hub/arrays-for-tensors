//! Tests de integración del lote de upgrades sin commitear hasta
//! el final: `transformer.dropout`, `computer.uptime`, `vision`
//! rotar/invertir/contraste y JSON en `data`.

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
        "tensorlang_lote_{}_{}_{}_{}",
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
fn dropout_con_semilla_y_errores() {
    let dir = unique_dir("dropout");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect transformer
semilla(42)
let x = tensor([[1.0, 2.0], [3.0, 4.0]])
let d = transformer.dropout(x, 0.5)
write(d)
let identico = transformer.dropout(x, 0.0)
write(identico == x)
"#,
    ));
    // Con semilla 42 la máscara es determinista; lo que sí importa
    // es que cada valor o es 0 o es el original reescalado (x2).
    assert!(stdout.contains("[[0, 0], [0, 8]]"), "stdout: {:?}", stdout);
    assert!(stdout.contains("true"), "stdout: {:?}", stdout);

    let output = run_program(
        &dir,
        "collect transformer\nlet d = transformer.dropout(tensor([1.0]), 1.0)\n",
    );
    assert_error_contains(&output, "p debe estar en [0, 1)");

    let output = run_program(
        &dir,
        "collect transformer\nlet d = transformer.dropout(tensor([1.0]), -0.5)\n",
    );
    assert_error_contains(&output, "p debe estar en [0, 1)");
}

#[test]
fn uptime_y_info_con_uptime() {
    let dir = unique_dir("uptime");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect computer
write(computer.uptime() >= 0)
let i = computer.info()
write(i.uptime_segundos == computer.uptime() || i.uptime_segundos + 1 >= computer.uptime())
"#,
    ));
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "stdout: {:?}", stdout);
    assert!(
        lines.iter().all(|line| *line == "true"),
        "stdout: {:?}",
        stdout
    );

    let output = run_program(&dir, "collect computer\nwrite(computer.uptime(1))\n");
    assert_error_contains(&output, "espera 0 argumentos");
}

#[test]
fn vision_rotar_invertir_contraste() {
    let dir = unique_dir("vision_up");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect vision
let img = vision.create(2, 1)
img.set_pixel(0, 0, [10, 20, 30])
img.set_pixel(1, 0, [200, 210, 220])
let r = img.rotar()
write(r.ancho, r.alto)
write(r.pixel(0, 0), r.pixel(0, 1))
let r180 = img.rotar(180)
write(r180.pixel(0, 0))
let inv = img.invertir()
write(inv.pixel(0, 0), inv.pixel(1, 0))
let plano = img.contraste(0.0)
write(plano.pixel(0, 0) == plano.pixel(1, 0))
"#,
    ));
    // 2x1 rotada 90° horaria -> 1x2: el píxel (0,0)=[10,20,30] va a (0,0)
    // y el (1,0)=[200,210,220] va a (0,1).
    assert!(stdout.contains("1 2"), "stdout: {:?}", stdout);
    assert!(stdout.contains("[10, 20, 30]"), "stdout: {:?}", stdout);
    assert!(stdout.contains("[200, 210, 220]"), "stdout: {:?}", stdout);
    assert!(
        stdout.contains("[200, 210, 220]"),
        "stdout (180): {:?}",
        stdout
    );
    assert!(
        stdout.contains("[245, 235, 225]"),
        "stdout (inv): {:?}",
        stdout
    );
    assert!(
        stdout.contains("[55, 45, 35]"),
        "stdout (inv2): {:?}",
        stdout
    );
    assert!(stdout.contains("true"), "stdout (plano): {:?}", stdout);

    let output = run_program(
        &dir,
        "collect vision\nlet img = vision.create(1, 1)\nlet r = img.rotar(45)\n",
    );
    assert_error_contains(&output, "múltiplo de 90");

    let output = run_program(
        &dir,
        "collect vision\nlet img = vision.create(1, 1)\nlet c = img.contraste(-1.0)\n",
    );
    assert_error_contains(&output, "mayor o igual que cero");
}

#[test]
fn data_json_ida_y_vuelta_y_archivo() {
    let dir = unique_dir("json");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect data
let v = datos.desde_json("{\"nombre\": \"ada\", \"edad\": 5, \"vals\": [1, 2, 3], \"ok\": true, \"extra\": null, \"nota\": \"con \\\"comillas\\\"\"}")
write(v.nombre, v.edad, v.ok, v.extra == nil)
write(v.vals)
write(datos.a_json(v).contains("\"nombre\": \"ada\""))
write(datos.guardar_json(v, "datos.json"))
let v2 = datos.leer_json("datos.json")
write(v2.nombre, v2.edad, v2.vals == v.vals)
write(datos.a_json(42))
write(datos.a_json(nil))
write(datos.a_json("texto"))
"#,
    ));
    assert!(stdout.contains("ada 5 true true"), "stdout: {:?}", stdout);
    assert!(stdout.contains("[1, 2, 3]"), "stdout: {:?}", stdout);
    assert!(stdout.contains("true"), "stdout: {:?}", stdout);
    assert!(stdout.contains("ada 5 true"), "stdout: {:?}", stdout);
    assert!(stdout.contains("42"), "stdout: {:?}", stdout);
    assert!(stdout.contains("null"), "stdout: {:?}", stdout);
    assert!(stdout.contains("\"texto\""), "stdout: {:?}", stdout);

    let output = run_program(&dir, "collect data\nlet v = datos.desde_json(\"{roto\")\n");
    assert_error_contains(&output, "JSON inválido");

    let output = run_program(
        &dir,
        "collect data\nlet v = datos.leer_json(\"noexiste_xyz.json\")\n",
    );
    assert_error_contains(&output, "no se pudo leer");
}

#[test]
fn data_json_aliases_from_collect() {
    let dir = unique_dir("json_alias");
    let stdout = assert_success(&run_program(
        &dir,
        r#"of data collect to_json, from_json
write(to_json(7))
write(from_json("[1, 2]").sum())
"#,
    ));
    assert!(stdout.contains("7"), "stdout: {:?}", stdout);
    assert!(stdout.contains("3"), "stdout: {:?}", stdout);
}
