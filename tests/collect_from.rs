//! Tests de integración del import `of <lib> collect <miembro>`
//! (y su alias `from`): miembros sueltos sin prefijo, errores claros
//! y compatibilidad de `of`/`from` como identificadores normales.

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
        "tensorlang_cf_{}_{}_{}_{}.tlang",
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
fn of_huggingface_collect_dataset() {
    // El ejemplo de la idea: alias de librería sin guión bajo e
    // import del miembro sin prefijo (lazy: no se ejecuta nada).
    let output = run_source("of_hf", "of huggingface collect dataset\nwrite(dataset)\n");
    assert_success_with_stdout(&output, "hugging_face.dataset\n");
}

#[test]
fn of_formats_uso_real() {
    let output = run_source(
        "of_formats",
        concat!(
            "of formats collect formats, es_reservada\n",
            "let f = formats(\"soy_gaY\")\n",
            "write(f.extension())\n",
            "write(es_reservada(\"exe\"))\n",
        ),
    );
    assert_success_with_stdout(&output, "soygay\ntrue\n");
}

#[test]
fn from_es_alias_de_of() {
    let output = run_source(
        "from_alias",
        concat!(
            "from formats collect formato\n",
            "let f = formato(\"tieso\")\n",
            "write(f.extension)\n",
        ),
    );
    assert_success_with_stdout(&output, "tieso\n");
}

#[test]
fn libreria_desconocida_es_error() {
    let output = run_source("lib_error", "of noexiste collect algo\nwrite(1)\n");
    assert_error_contains(&output, "Librería no encontrada");
}

#[test]
fn miembro_desconocido_es_error() {
    let output = run_source("member_error", "of formats collect noexiste\nwrite(1)\n");
    assert_error_contains(&output, "no tiene 'noexiste'");
}

#[test]
fn of_y_from_siguen_siendo_identificadores() {
    // Son contextuales: fuera del patrón `of <lib> collect ...` se
    // pueden usar como variables como siempre.
    let output = run_source(
        "identificadores",
        "let of = 5\nlet from = 7\nwrite(of)\nwrite(from)\n",
    );
    assert_success_with_stdout(&output, "5\n7\n");
}

#[test]
fn alias_simple_en_of() {
    let output = run_source(
        "alias_simple",
        "of formats collect es_reservada alias reservada\nwrite(reservada(\"exe\"))\n",
    );
    assert_success_with_stdout(&output, "true\n");
}

#[test]
fn alias_as_y_multiples() {
    let output = run_source(
        "alias_as",
        concat!(
            "of formats collect formats alias f, es_reservada as r\n",
            "let x = f(\"tieso\")\n",
            "write(x.extension())\n",
            "write(r(\"exe\"))\n",
        ),
    );
    assert_success_with_stdout(&output, "tieso\ntrue\n");
}

#[test]
fn alias_sin_nombre_es_error() {
    let output = run_source("alias_sin_nombre", "of formats collect formats alias\n");
    assert_error_contains(&output, "nombre del alias");
}

#[test]
fn alias_del_meme_of_time() {
    // La versión útil de la cadena: dormir con nombre propio.
    let output = run_source(
        "alias_dorminar",
        "of time collect sleep alias dorminar\ndorminar(0)\nwrite(\"ok\")\n",
    );
    assert_success_with_stdout(&output, "ok\n");
}

#[test]
fn wildcard_formats() {
    let output = run_source(
        "wildcard_formats",
        concat!(
            "of formats collect *\n",
            "write(es_reservada(\"exe\"))\n",
            "write(formato(\"tieso\").extension())\n",
        ),
    );
    assert_success_with_stdout(&output, "true\ntieso\n");
}

#[test]
fn wildcard_time() {
    // El comodín también trae el miembro `time` (la función reloj).
    let output = run_source("wildcard_time", "of time collect *\nwrite(time)\n");
    assert_success_with_stdout(&output, "time.time\n");
}

#[test]
fn wildcard_no_admite_alias() {
    let output = run_source("wildcard_alias", "of formats collect * alias f\nwrite(1)\n");
    assert_error_contains(&output, "no admite");
}

#[test]
fn wildcard_en_todas_las_librerias() {
    // El comodín tiene que funcionar (lazy: no ejecuta nada) en las
    // 20 librerías importables.
    for lib in [
        "computer",
        "cuda",
        "bpe",
        "tokenizer",
        "transformer",
        "paths",
        "processing",
        "notebooks",
        "python",
        "time",
        "hugging_face",
        "data",
        "constructors",
        "vision",
        "geometry",
        "hiperbolic",
        "metrics",
        "optimizers",
        "formats",
        "zipper",
    ] {
        let code = format!("of {} collect *\nwrite(\"ok\")\n", lib);
        let output = run_source("wildcard_todas", &code);
        assert_success_with_stdout(&output, "ok\n");
    }
}
