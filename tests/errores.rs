//! Tests de errores de AFT: el stderr debe indicar la línea y el
//! motivo (formato "Error en línea N: <mensaje>" para errores de
//! runtime de statements de nivel superior).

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
        "tensorlang_errores_{}_{}_{}_{}.tlang",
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

fn stderr_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn assert_error_with_stderr_contains(output: &Output, needles: &[&str]) {
    assert!(
        !output.status.success(),
        "se esperaba exit != 0 y se obtuvo {:?}",
        output.status
    );
    let stderr = stderr_of(output);
    for needle in needles {
        assert!(
            stderr.contains(needle),
            "stderr {:?} debería contener {:?}",
            stderr,
            needle
        );
    }
}

// Error de runtime (variable no definida) en la línea 3: el mensaje
// debe decir la línea y el motivo.
#[test]
fn error_runtime_dice_la_linea() {
    let output = run_source(
        "error_runtime_linea",
        "let a = 1\nlet b = 2\nlet c = z + 1\n",
    );
    assert_error_with_stderr_contains(
        &output,
        &[
            "Error en línea 3",
            "Variable no definida: 'z'",
            "se esperaba que existiera",
        ],
    );
}

// Error de índice fuera de rango: línea + detalle (rango esperado).
#[test]
fn error_indice_fuera_de_rango_mensaje() {
    let output = run_source("error_indice_mensaje", "let a = [1, 2]\nwrite(a[5])\n");
    assert_error_with_stderr_contains(
        &output,
        &[
            "Error en línea 2",
            "Índice 5 fuera de rango",
            "el índice debe ser 0 <= i < 2",
        ],
    );
}
