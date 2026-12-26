//! Tests de integración de diccionarios literales `{ clave := valor }`
//! (Model como expresión) y del builtin `lista(...)`.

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
        "tensorlang_ld_{}_{}_{}_{}.tlang",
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

#[test]
fn diccionario_basico() {
    let output = run_source(
        "dict_basico",
        "let cfg = {lr := 0.1, steps := 100}\nwrite(cfg.lr)\nwrite(cfg.steps)\n",
    );
    assert_success_with_stdout(&output, "0.1\n100\n");
}

#[test]
fn diccionario_vacio() {
    let output = run_source("dict_vacio", "let e = {}\nwrite(e)\n");
    assert_success_with_stdout(&output, "model()\n");
}

#[test]
fn diccionario_anidado() {
    let output = run_source("dict_anidado", "let x = {a := {b := 2}}\nwrite(x.a.b)\n");
    assert_success_with_stdout(&output, "2\n");
}

#[test]
fn diccionario_clave_repetida_gana_la_ultima() {
    let output = run_source("dict_dup", "let x = {a := 1, a := 2}\nwrite(x.a)\n");
    assert_success_with_stdout(&output, "2\n");
}

#[test]
fn diccionario_como_overrides_de_constructors() {
    let output = run_source(
        "dict_constructors",
        concat!(
            "collect constructors\n",
            "let cfg = constructors.training({lr := 0.5, steps := 7})\n",
            "write(cfg.lr)\n",
            "write(cfg.steps)\n",
        ),
    );
    assert_success_with_stdout(&output, "0.5\n7\n");
}

#[test]
fn lista_vacia() {
    let output = run_source(
        "lista_vacia",
        "let xs = lista()\nwrite(xs.len)\nwrite(xs.vacia)\n",
    );
    assert_success_with_stdout(&output, "0\ntrue\n");
}

#[test]
fn lista_heterogenea() {
    let output = run_source(
        "lista_hetero",
        "let xs = lista(1, \"a\", [3])\nwrite(xs.len)\nwrite(xs[1])\n",
    );
    assert_success_with_stdout(&output, "3\na\n");
}

#[test]
fn lista_agregar_y_alias_list() {
    let output = run_source(
        "lista_agregar",
        "let xs = list()\nxs = xs.agregar(7)\nwrite(xs[0])\n",
    );
    assert_success_with_stdout(&output, "7\n");
}
