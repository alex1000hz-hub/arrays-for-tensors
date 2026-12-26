//! Tests de las rápidas de expresividad: merge de diccionarios con
//! `+`, `keys()`/`values()`/`len` en Model, comprehensions con varios
//! `for`, literales 0x/0b/0o, shebang y declaraciones `const`.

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
        "tensorlang_rap_{}_{}_{}_{}.tlang",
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
fn merge_de_diccionarios_con_mas() {
    let output = run_source(
        "merge",
        concat!(
            "let base = {a := 1, b := 2}\n",
            "let c = base + {b := 9, c := 3}\n",
            "write(c.a)\n",
            "write(c.b)\n",
            "write(c.c)\n",
        ),
    );
    assert_success_with_stdout(&output, "1\n9\n3\n");
}

#[test]
fn keys_values_len() {
    let output = run_source(
        "keys_values",
        concat!(
            "let cfg = {b := 2, a := 1}\n",
            "write(cfg.keys())\n",
            "write(cfg.values())\n",
            "write(cfg.len)\n",
            "write(cfg.len())\n",
        ),
    );
    assert_success_with_stdout(&output, "[b, a]\n[2, 1]\n2\n2\n");
}

#[test]
fn campo_prevalece_sobre_builtin_len() {
    // Un campo llamado `len` manda sobre la propiedad builtin.
    let output = run_source("campo_len", "let cfg = {len := 99}\nwrite(cfg.len)\n");
    assert_success_with_stdout(&output, "99\n");
}

#[test]
fn comprehension_varios_for() {
    let output = run_source(
        "multi_for",
        "write([x + y for x in lista(1, 2) for y in lista(10, 20)])\n",
    );
    assert_success_with_stdout(&output, "[11, 21, 12, 22]\n");
}

#[test]
fn comprehension_multi_for_con_if() {
    let output = run_source(
        "multi_if",
        "write([x * y for x in lista(1, 2) for y in lista(3, 4) if x + y > 4])\n",
    );
    assert_success_with_stdout(&output, "[4, 6, 8]\n");
}

#[test]
fn literales_radix() {
    let output = run_source(
        "radix",
        "write(0xFF)\nwrite(0b1010)\nwrite(0o17)\nwrite(-0x10)\n",
    );
    assert_success_with_stdout(&output, "255\n10\n15\n-16\n");
}

#[test]
fn literal_radix_invalido_es_error() {
    let output = run_source("radix_malo", "write(0b12)\n");
    assert_error_contains(&output, "literal inválido");
}

#[test]
fn shebang_se_ignora() {
    // ensure_end agrega <end>; el shebang va primero, como en un script.
    let output = run_source("shebang", "#!/usr/bin/env tensorlang\nwrite(1)\n");
    assert_success_with_stdout(&output, "1\n");
}

#[test]
fn const_basica_y_reasignar_es_error() {
    let ok = run_source("const_ok", "const PI = 3\nwrite(PI)\n");
    assert_success_with_stdout(&ok, "3\n");
    let err = run_source("const_reasigna", "const X = 1\nX = 2\n");
    assert_error_contains(&err, "const");
}

#[test]
fn const_redeclarar_con_let_es_error() {
    let output = run_source("const_let", "const X = 1\nlet X = 2\n");
    assert_error_contains(&output, "const");
}
