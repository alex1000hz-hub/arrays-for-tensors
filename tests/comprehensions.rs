//! Tests de integración de comprehensions `[valor for x in iterable (if cond)]`.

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
        "tensorlang_comp_{}_{}_{}_{}.tlang",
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

fn stdout_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn assert_success_with_stdout(output: &Output, expected: &str) {
    assert!(
        output.status.success(),
        "se esperaba exit 0 y se obtuvo {:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(output),
        stderr_of(output)
    );
    assert_eq!(stdout_of(output), expected);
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

#[test]
fn basica_sobre_lista() {
    let output = run_source("basica", "write([x * 2 for x in lista(1, 2, 3)])\n");
    assert_success_with_stdout(&output, "[2, 4, 6]\n");
}

#[test]
fn con_if_filtra() {
    let output = run_source("con_if", "write([x for x in lista(1, 2, 3, 4) if x > 2])\n");
    assert_success_with_stdout(&output, "[3, 4]\n");
}

#[test]
fn sobre_tensor_1d() {
    let output = run_source("tensor", "write([x + 1 for x in [10, 20]])\n");
    assert_success_with_stdout(&output, "[11, 21]\n");
}

#[test]
fn con_llamada_a_funcion() {
    let output = run_source(
        "llamada",
        "let doble(n) { return n * 2 }\nwrite([doble(x) for x in lista(1, 2)])\n",
    );
    assert_success_with_stdout(&output, "[2, 4]\n");
}

#[test]
fn sobre_string() {
    let output = run_source("string", "write([c for c in \"ab\"])\n");
    assert_success_with_stdout(&output, "[a, b]\n");
}

#[test]
fn no_iterable_es_error() {
    let output = run_source("no_iterable", "write([x for x in 5])\n");
    assert_error_contains(&output, "iterable");
}

#[test]
fn la_variable_no_fuga() {
    // La variable del for vive solo adentro de la comprehension.
    let output = run_source("no_fuga", "write([x for x in lista(1)])\nwrite(x)\n");
    assert_eq!(stdout_of(&output), "[1]\n");
    assert_error_contains(&output, "Variable no definida");
}
