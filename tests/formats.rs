//! Tests de integración de la librería `formats` (formatos de pesos
//! definidos por el usuario): round-trip f64/int8 desde `.tlang`,
//! extensiones reservadas y magic ajena.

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
        "tensorlang_fmt_{}_{}_{}_{}.tlang",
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

/// Ruta única para el archivo de pesos, con `/` (válida en todo SO).
fn temp_data_path(label: &str) -> String {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir()
        .join(format!(
            "tensorlang_fmt_{}_{}_{}_{}.soygay",
            label,
            std::process::id(),
            nanos,
            n
        ))
        .to_string_lossy()
        .replace('\\', "/")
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
        "se esperaba exit 0 y se obtuvo {:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(output),
        stderr_of(output)
    );
    stdout_of(output)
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

/// Números decimales que aparecen en el texto (para chequeos aprox).
fn floats_in(text: &str) -> Vec<f64> {
    let mut values = Vec::new();
    let mut token = String::new();
    for c in text.chars().chain(std::iter::once(' ')) {
        if c.is_ascii_digit() || c == '.' || (c == '-' && token.is_empty()) {
            token.push(c);
        } else {
            if !token.is_empty() {
                if let Ok(v) = token.parse::<f64>() {
                    values.push(v);
                }
                token.clear();
            }
        }
    }
    values
}

#[test]
fn guardar_y_cargar_f64_exacto() {
    let ruta = temp_data_path("roundtrip");
    let code = format!(
        concat!(
            "collect formats\n",
            "let f = formats.formats(\"soy_gaY\")\n",
            "let w = var([[1.5, -2.25], [3.0, 0.125]])\n",
            "let b = var([0.5, -0.5])\n",
            "f.guardar(\"{}\", [w, b])\n",
            "let c = f.cargar(\"{}\")\n",
            "write(f.es_valido(\"{}\"))\n",
            "write(c[0])\n",
            "write(c[1])\n",
            "write(f.extension())\n",
            "write(f.nombre())\n",
        ),
        ruta, ruta, ruta
    );
    let stdout = assert_success(&run_source("roundtrip", &code));
    assert_eq!(
        stdout,
        "true\n[[1.5, -2.25], [3, 0.125]]\n[0.5, -0.5]\nsoygay\nsoy_gaY\n"
    );
    let _ = fs::remove_file(&ruta);
}

#[test]
fn guardar_int8_aproximado() {
    let ruta = temp_data_path("int8");
    let code = format!(
        concat!(
            "collect formats\n",
            "let f = formats.formats(\"soy_gaY\")\n",
            "let w = [[0.0, 1.0], [-1.0, 0.5]]\n",
            "f.guardar_int8(\"{}\", [w])\n",
            "let c = f.cargar(\"{}\")\n",
            "write(c[0])\n",
        ),
        ruta, ruta
    );
    let stdout = assert_success(&run_source("int8", &code));
    let values = floats_in(&stdout);
    assert_eq!(values.len(), 4, "stdout: {:?}", stdout);
    // 0 y ±1 se representan exactos en la rejilla; 0.5 queda a un
    // código de distancia (63 o 64 sobre 127).
    assert!(
        values.iter().any(|v| (v - 0.5).abs() < 0.004),
        "valores: {:?}",
        values
    );
    assert!(
        values.iter().any(|v| (v + 1.0).abs() < 1e-12),
        "valores: {:?}",
        values
    );
    assert!(
        values.iter().any(|v| v.abs() < 1e-12),
        "valores: {:?}",
        values
    );
    let _ = fs::remove_file(&ruta);
}

#[test]
fn extension_reservada_es_error() {
    let output = run_source(
        "reservada",
        "collect formats\nlet f = formats.formats(\"exe\")\nwrite(f)\n",
    );
    assert_error_contains(&output, "reservada");
}

#[test]
fn cargar_con_otra_magic_es_error() {
    let ruta = temp_data_path("magic");
    let code = format!(
        concat!(
            "collect formats\n",
            "let f = formats.formats(\"soy_gaY\")\n",
            "f.guardar(\"{}\", [[[1.0]]])\n",
            "let g = formats.formats(\"otra\")\n",
            "let x = g.cargar(\"{}\")\n",
            "write(x)\n",
        ),
        ruta, ruta
    );
    let output = run_source("magic", &code);
    assert_error_contains(&output, "no es un archivo");
    let _ = fs::remove_file(&ruta);
}

#[test]
fn atajo_formato_y_consultas() {
    let code = concat!(
        "collect formats\n",
        "let f = formato(\"tieso\")\n",
        "write(formats.es_reservada(\"exe\"))\n",
        "write(formats.es_reservada(\"soygay\"))\n",
        "write(f.extension())\n",
        "write(f.extension)\n",
    );
    let stdout = assert_success(&run_source("atajo", code));
    assert_eq!(stdout, "true\nfalse\ntieso\ntieso\n");
}

#[test]
fn guardar_f32_y_cargar() {
    let ruta = temp_data_path("f32");
    let code = format!(
        concat!(
            "collect formats\n",
            "let f = formats.formats(\"pesos\")\n",
            "let w = var([[0.1, 2.5]])\n",
            "f.guardar_f32(\"{}\", [w])\n",
            "let c = f.cargar(\"{}\")\n",
            "write(c[0])\n",
        ),
        ruta, ruta
    );
    let stdout = assert_success(&run_source("f32", &code));
    // 0.1 en f32 vuelve como f64 con la cola clásica de la conversión.
    assert!(
        stdout.contains("0.10000000149011612"),
        "stdout: {:?}",
        stdout
    );
    assert!(stdout.contains("2.5"), "stdout: {:?}", stdout);
    let _ = fs::remove_file(&ruta);
}

#[test]
fn cargar_archivo_truncado_nunca_panica() {
    // Generar un archivo válido chico y probar TODOS sus prefijos:
    // cada uno debe fallar con error limpio (exit 1), jamás éxito
    // ni panic (exit 101 del runtime de Rust).
    let ruta = temp_data_path("trunc_base");
    let code = format!(
        concat!(
            "collect formats\n",
            "let f = formats.formats(\"pesos\")\n",
            "f.guardar(\"{}\", [var([[1.0]])])\n",
        ),
        ruta
    );
    assert_success(&run_source("trunc_base", &code));
    let bytes = fs::read(&ruta).expect("leer el archivo válido");
    assert!(
        bytes.len() > 20,
        "archivo inesperadamente chico: {}",
        bytes.len()
    );

    for len in 0..bytes.len() {
        let trunc = temp_data_path("trunc");
        fs::write(&trunc, &bytes[..len]).expect("escribir truncado");
        let code = format!(
            "collect formats\nlet f = formats.formats(\"pesos\")\nlet c = f.cargar(\"{}\")\nwrite(c)\n",
            trunc
        );
        let output = run_source("trunc", &code);
        assert_eq!(
            output.status.code(),
            Some(1),
            "prefijo de {} bytes: se esperaba error limpio (exit 1), stdout={:?} stderr={:?}",
            len,
            stdout_of(&output),
            stderr_of(&output)
        );
        let _ = fs::remove_file(&trunc);
    }
    let _ = fs::remove_file(&ruta);
}
