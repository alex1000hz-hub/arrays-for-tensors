//! Tests de estabilidad: límites de recursión y de pasos de bucle,
//! para que programas con recursión infinita o bucles gigantes den
//! un error limpio (exit != 0) en vez de crashear el proceso.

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
        "tensorlang_estabilidad_{}_{}_{}_{}.tlang",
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

// Recursión infinita: en vez de stack overflow, error limpio con el
// límite de profundidad de llamadas.
#[test]
fn recursion_infinita_da_error_de_limite() {
    let output = run_source(
        "recursion_infinita",
        "let f(n) {\n    return f(n + 1)\n}\nwrite(f(0))\n",
    );
    assert_error_with_stderr_contains(
        &output,
        &[
            "Límite de recursión alcanzado al llamar a 'f'",
            "(máximo 25)",
        ],
    );
}

// Bucle `for` con rango gigante: en vez de iterar para siempre, error
// con el límite de pasos.
#[test]
fn for_gigante_da_error_de_limite_de_pasos() {
    let output = run_source(
        "for_gigante",
        "let x = 0\nfor i in 0..5000000 {\n    x = x + 1\n}\nwrite(x)\n",
    );
    assert_error_with_stderr_contains(
        &output,
        &["Límite de pasos del bucle alcanzado", "(máximo 1000000)"],
    );
}

// La recursión acotada (factorial) sigue funcionando.
#[test]
fn factorial_normal_sigue_ok() {
    let output = run_source(
        "factorial_normal",
        "let factorial(n) {\n    when n <= 1 {\n        return 1\n    }\n    return n * factorial(n - 1)\n}\nwrite(factorial(5))\n",
    );
    assert!(
        output.status.success(),
        "salida: {:?}",
        String::from_utf8_lossy(&output.stdout)
    );
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(
        stdout.contains("120"),
        "stdout {:?} debería contener 120",
        stdout
    );
}
