//! Tests de integración de strings interpolados `i"..."`:
//! expresiones entre `[]`, formato `:.Nf`, escape `[[`, y que la
//! variable `i` y los strings normales no cambian.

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
        "tensorlang_interp_{}_{}_{}_{}.tlang",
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
fn ejemplo_del_pedido() {
    let output = run_source("basica", "let a = 6\nwrite(i\"numero [a]\")\n");
    assert_success_with_stdout(&output, "numero 6\n");
}

#[test]
fn expresion_compuesta() {
    let output = run_source("expr", "write(i\"total [1 + 2 * 3]\")\n");
    assert_success_with_stdout(&output, "total 7\n");
}

#[test]
fn formato_decimales() {
    let output = run_source("formato", "let x = 3.14159\nwrite(i\"pi~[x:.2f]\")\n");
    assert_success_with_stdout(&output, "pi~3.14\n");
}

#[test]
fn campo_de_model_y_llamada() {
    let output = run_source(
        "campo",
        concat!(
            "dgen {\n",
            "    nombre := \"red\"\n",
            "}\n",
            "let doble(n) { return n * 2 }\n",
            "write(i\"exp [dgen.nombre] doble [doble(21)]\")\n",
        ),
    );
    assert_success_with_stdout(&output, "exp red doble 42\n");
}

#[test]
fn escape_doble_corchete() {
    let output = run_source("escape", "write(i\"literal [[a]\")\n");
    assert_success_with_stdout(&output, "literal [a]\n");
}

#[test]
fn variable_i_sigue_siendo_variable() {
    // `i` como variable común no se confunde con el prefijo: solo
    // interpola si va pegada a un stringt.
    let output = run_source("var_i", "let i = 5\nwrite(i)\nwrite(i + 1)\n");
    assert_success_with_stdout(&output, "5\n6\n");
}

#[test]
fn string_normal_no_interpola() {
    let output = run_source("normal", "write(\"sin [interpolar]\")\n");
    assert_success_with_stdout(&output, "sin [interpolar]\n");
}

#[test]
fn formato_invalido_es_error() {
    let output = run_source("formato_malo", "write(i\"x [1:.2x]\")\n");
    assert_error_contains(&output, "formato no soportado");
}

#[test]
fn corchete_sin_cerrar_es_error() {
    let output = run_source("sin_cerrar", "write(i\"x [1\")\n");
    assert_error_contains(&output, "sin cerrar");
}
