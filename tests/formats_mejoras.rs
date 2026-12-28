//! Tests de las mejoras de `formats`: f16, int8 por canal, sparse,
//! inspeccionar, cargar_modelo y cargar_en (todo con la v3 nueva;
//! la v1/v2 clásicas siguen en la suite de `formats`).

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
        "tensorlang_fmtmej_{}_{}_{}_{}",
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
fn f16_roundtrip_e_inspeccion_v3() {
    let dir = unique_dir("f16");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect formats
let f = formats.formats("f16test")
f.guardar_f16("p.f16", [[1.5, -2.25, 100.0], [0.5, 0.25, -0.5]])
let c = f.cargar("p.f16")
write(c[0])
let info = f.inspeccionar("p.f16")
write(info.version, info.crc_ok, info.tensors[0].dtype, info.tensors[0].forma)
write("f16 ok")
"#,
    ));
    assert!(stdout.contains("-2.25"), "stdout: {:?}", stdout);
    assert!(stdout.contains("3"), "stdout: {:?}", stdout);
    assert!(stdout.contains("true"), "stdout: {:?}", stdout);
    assert!(stdout.contains("f16"), "stdout: {:?}", stdout);
    assert!(stdout.contains("[2, 3]"), "stdout: {:?}", stdout);
}

#[test]
fn int8_canal_roundtrip() {
    let dir = unique_dir("canal");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect formats
let f = formats.formats("canalt")
let t = [[100.0, 99.0, 101.0], [1.0, 0.9, 1.1]]
f.guardar_int8_canal("p.canal", t)
let info = f.inspeccionar("p.canal")
write(info.tensors[0].dtype, info.tensors[0].forma)
let c = f.cargar("p.canal")
assert(c[0].shape == [2, 3], "forma de canal se perdio")
write("canal ok")
"#,
    ));
    assert!(stdout.contains("int8_canal"), "stdout: {:?}", stdout);
    assert!(stdout.contains("canal ok"), "stdout: {:?}", stdout);
}

#[test]
fn sparse_roundtrip() {
    let dir = unique_dir("sparse");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect formats
let f = formats.formats("sparse")
f.guardar_sparse("p.sparse", [[0.0, 0.0, 5.0, 0.0], [0.0, -3.0, 0.0, 0.0]])
let info = f.inspeccionar("p.sparse")
write(info.tensors[0].dtype)
let c = f.cargar("p.sparse")
write(c[0])
write("sparse ok")
"#,
    ));
    assert!(stdout.contains("sparse"), "stdout: {:?}", stdout);
    assert!(stdout.contains("5"), "stdout: {:?}", stdout);
    assert!(stdout.contains("-3"), "stdout: {:?}", stdout);
    assert!(stdout.contains("sparse ok"), "stdout: {:?}", stdout);
}

#[test]
fn cargar_modelo_y_cargar_en() {
    let dir = unique_dir("modelos");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect formats
let f = formats.formats("pesosX")
let w = var([[1.0, 2.0]])
let b = var([0.5])
f.guardar("m.fmt", {wa := w, wb := b})
let m = f.cargar_modelo("m.fmt")
write(m.wa)
let w2 = var([[0.0, 0.0]])
let b2 = var([0.0])
f.cargar_en("m.fmt", [w2, b2])
write(w2, b2)
write("modelos ok")
"#,
    ));
    assert!(stdout.contains("[[1, 2]]"), "stdout: {:?}", stdout);
    assert!(stdout.contains("[0.5]"), "stdout: {:?}", stdout);
    assert!(stdout.contains("modelos ok"), "stdout: {:?}", stdout);
}

#[test]
fn cargar_en_forma_incorrecta_es_error() {
    let dir = unique_dir("enerr");
    let output = run_program(
        &dir,
        "collect formats\nlet f = formats.formats(\"pesosX\")\nlet w = var([[1.0, 2.0]])\nf.guardar(\"m.fmt\", [w])\nlet w2 = var([0.0, 0.0, 0.0])\nf.cargar_en(\"m.fmt\", [w2])\n",
    );
    assert_error_contains(&output, "no coincide");
}

#[test]
fn inspeccionar_magic_invalida_es_error() {
    let dir = unique_dir("inspmal");
    let output = run_program(
        &dir,
        "collect formats\ncollect paths\npaths.write(\"malo.txt\", \"esto no es\")\nlet f = formats.formats(\"pesosX\")\nwrite(f.inspeccionar(\"malo.txt\"))\n",
    );
    assert_error_contains(&output, "magic inválida");
}
