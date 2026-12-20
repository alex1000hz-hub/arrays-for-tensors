//! Tests de integración del alias en `collect`: `collect <lib> alias <corto>`
//! (también `as <corto>`), estilo Python.
//!
//! Ejecutan el binario como caja negra en una carpeta temporal única.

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
        "tensorlang_alias_{}_{}_{}_{}",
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
fn alias_time_y_constructors() {
    let dir = unique_dir("basico");
    let code = r#"collect time alias tm
collect constructors alias cr
write(tm.time() > 0.0)
tm.sleep(0.01)
model {
    steps := 5
}
let cfg = cr.training(model)
write(cfg.steps)
write(constructors.training(model).steps)
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert_eq!(stdout, "true\n5\n5\nok\n", "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn alias_as_y_paths() {
    let dir = unique_dir("as_paths");
    let code = r#"collect paths as p
write(p.join("a", "b", "c.txt"))
write(p.basename("x/y.txt"))
write(paths.join("a", "b"))
write(p.normalize("a\\b"))
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert_eq!(
        stdout, "a/b/c.txt\ny.txt\na/b\na/b\nok\n",
        "stdout: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn alias_computer_bpe_e_hiperbolica() {
    let dir = unique_dir("varias");
    let code = r#"collect computer alias cp
assert(cp.cores() >= 1)
assert(cp.os().len > 0)
collect bpe alias bp
let tok = bp.new()
write(tok.vocab_size())
collect hiperbolica alias hip
write(hip.sinh(0), hip.cosh(0))
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert_eq!(stdout, "0\n0 1\nok\n", "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn alias_no_consume_asignacion() {
    // Una sentencia `alias = 5` después de un collect NO es la cláusula
    // de alias: es una asignación normal a la variable existente.
    let dir = unique_dir("no_consume");
    let code = r#"let alias = 1
collect time
alias = 5
write(alias)
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert_eq!(stdout, "5\nok\n", "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn errores_de_alias() {
    let dir = unique_dir("errores");
    let cases: &[(&str, &[&str])] = &[
        (
            "collect time alias",
            &["se esperaba el nombre del alias después de 'alias'"],
        ),
        (
            "collect time alias 123",
            &["se esperaba el nombre del alias después de 'alias'"],
        ),
        (
            "collect noexiste alias nx",
            &["Librería no encontrada: 'noexiste'"],
        ),
    ];

    for (code, needles) in cases {
        let output = run_program(&dir, code);
        for needle in *needles {
            assert_error_contains(&output, needle);
        }
    }
    let _ = fs::remove_dir_all(&dir);
}
