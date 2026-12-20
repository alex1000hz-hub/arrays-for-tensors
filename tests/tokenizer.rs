//! Tests de integración del tokenizer BPE (`collect tokenizer`).
//!
//! Ejecutan el binario como caja negra, igual que `tests/tensores.rs`:
//! programa `.tlang` temporal único + `ensure_end` si falta `<end>`.
//!
//! Ambigüedades / decisiones conservadoras:
//! - No se afirma vocabulario exacto ni cantidad de tokens al codificar:
//!   dependen de los merges. Solo cotas (vocab) y forma >= 1 (encode).
//! - `token(0)` no afirma qué string es; además no se usa `trim` para el
//!   no-vacío porque ese token podría ser un espacio en otra implementación.
//! - `save`/`load`: no se afirma el formato del archivo, solo el roundtrip.

use std::fs;
use std::path::{Path, PathBuf};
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
        "tensorlang_tok_{}_{}_{}_{}.tlang",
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

fn unique_save_path(label: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "tensorlang_tok_{}_{}_{}_{}.toksave",
        label,
        std::process::id(),
        nanos,
        n
    ))
}

/// Escapa un path para meterlo en un stringt de TensorLang: los backslashes
/// de Windows van como `\\`. El path temporal no contiene comillas.
fn escape_path_for_tlang(path: &Path) -> String {
    let raw = path.to_string_lossy().into_owned();
    assert!(
        !raw.contains('"'),
        "el path temporal no debe contener comillas: {:?}",
        raw
    );
    raw.replace('\\', "\\\\")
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

fn assert_success_with_stdout(output: &Output, expected: &str) {
    assert_eq!(assert_success(output), expected);
}

fn assert_error(output: &Output) {
    assert!(
        !output.status.success(),
        "se esperaba exit != 0 y se obtuvo {:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(output),
        stderr_of(output)
    );
    assert!(
        !stderr_of(output).trim().is_empty(),
        "se esperaba stderr no vacío en el error (status {:?})\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(output),
        stderr_of(output)
    );
}

// 1. Roundtrip: entrenar y decodificar lo codificado reproduce el texto.
#[test]
fn tokenizer_roundtrip_hola_mundo() {
    let output = run_source(
        "tok_roundtrip",
        r#"collect tokenizer
let tok = tokenizer.bpe()
tok.train("hola hola hola mundo mundo", 20)
write(tok.decode(tok.encode("hola mundo")))
"#,
    );
    assert_success_with_stdout(&output, "hola mundo\n");
}

// 2. vocab_size acotado (sin afirmar número exacto): el corpus tiene 9
//    caracteres únicos (h, o, l, a, espacio, m, u, n, d) y el vocab pedido
//    es 20, así que el tamaño debe estar entre 9 y 20 inclusive.
#[test]
fn tokenizer_vocab_size_acotado() {
    let output = run_source(
        "tok_vocab_size",
        r#"collect tokenizer
let tok = tokenizer.bpe()
tok.train("hola hola hola mundo mundo", 20)
write(tok.vocab_size())
"#,
    );
    let stdout = assert_success(&output);
    let v: i64 = stdout
        .trim()
        .parse()
        .unwrap_or_else(|_| panic!("vocab_size no es un entero único: {:?}", stdout));
    assert!(
        (9..=20).contains(&v),
        "vocab_size {} fuera de [9, 20] (stdout: {:?})",
        v,
        stdout
    );
}

// 3. Forma de encode: tensor 1D; su shape es una sola línea con un entero
//    >= 1. No se afirma la cantidad exacta (depende de los merges).
#[test]
fn tokenizer_encode_forma_1d() {
    let output = run_source(
        "tok_encode_shape",
        r#"collect tokenizer
let tok = tokenizer.bpe()
tok.train("hola hola hola mundo mundo", 20)
let ids = tok.encode("hola")
write(ids.shape)
"#,
    );
    let stdout = assert_success(&output);
    let trimmed = stdout.trim();
    assert!(
        !trimmed.contains('\n') && !trimmed.contains('\r'),
        "se esperaba una sola línea de shape, se obtuvo {:?}",
        stdout
    );
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or_else(|| panic!("shape 1D con corchetes esperado, se obtuvo {:?}", stdout));
    let inner = inner.trim();
    assert!(
        !inner.is_empty() && !inner.contains(','),
        "shape 1D esperado (un solo entero), se obtuvo {:?}",
        stdout
    );
    let len: i64 = inner
        .parse()
        .unwrap_or_else(|_| panic!("len del shape no es entero: {:?}", stdout));
    assert!(
        len >= 1,
        "encode de \"hola\" no debería ser vacío: {:?}",
        stdout
    );
}

// 4. save/load: se guarda el tokenizer entrenado en un path temporal único
//    y, tras cargarlo con `tokenizer.load(path)`, el roundtrip sigue igual.
#[test]
fn tokenizer_save_load_roundtrip() {
    let save_path = unique_save_path("save_load_roundtrip");
    let escaped = escape_path_for_tlang(&save_path);
    let source = format!(
        r#"collect tokenizer
let tok = tokenizer.bpe()
tok.train("hola hola hola mundo mundo", 20)
tok.save("{}")
let t2 = tokenizer.load("{}")
write(t2.decode(t2.encode("hola mundo")))
"#,
        escaped, escaped
    );
    let output = run_source("tok_save_load", &source);
    let _ = fs::remove_file(&save_path);
    assert_success_with_stdout(&output, "hola mundo\n");
}

// 5. Forma corta: tras `collect tokenizer`, `bpe()` a secas equivale a
//    `tokenizer.bpe()`.
#[test]
fn tokenizer_forma_corta_bpe_roundtrip() {
    let output = run_source(
        "tok_forma_corta",
        r#"collect tokenizer
let tok = bpe()
tok.train("hola hola hola mundo mundo", 20)
write(tok.decode(tok.encode("hola mundo")))
"#,
    );
    assert_success_with_stdout(&output, "hola mundo\n");
}

// 6. Método desconocido sobre el tokenizer: error, stderr no vacío.
#[test]
fn tokenizer_metodo_desconocido_falla() {
    let output = run_source(
        "tok_noexiste",
        r#"collect tokenizer
let tok = tokenizer.bpe()
tok.train("hola hola hola mundo mundo", 20)
tok.noexiste()
"#,
    );
    assert_error(&output);
}

// 7. token(id) válido: tras entrenar, token(0) imprime algo sin newline
//    interno. No se afirma qué token es (en este corpus el primero sería
//    'h', pero el orden no forma parte del contrato a fijar acá).
#[test]
fn tokenizer_token_cero_no_vacio_sin_salto() {
    let output = run_source(
        "tok_token0",
        r#"collect tokenizer
let tok = tokenizer.bpe()
tok.train("hola hola hola mundo mundo", 20)
write(tok.token(0))
"#,
    );
    let stdout = assert_success(&output);
    assert!(!stdout.is_empty(), "stdout vacío para token(0)");
    // Sin `trim` general: un token " " (espacio) es contenido válido y
    // `trim` lo borraría. Solo se sacan los saltos del final que agrega write.
    let body = stdout.trim_end_matches('\n').trim_end_matches('\r');
    assert!(
        !body.is_empty(),
        "token(0) no debería ser vacío: {:?}",
        stdout
    );
    assert!(
        !body.contains('\n') && !body.contains('\r'),
        "token(0) no debería tener newline interno: {:?}",
        stdout
    );
}

#[test]
fn tokenizer_train_file_y_listas() {
    let corpus = unique_save_path("train_file_corpus");
    fs::write(&corpus, "hola hola hola mundo mundo").expect("escribir corpus");
    let escaped = escape_path_for_tlang(&corpus);
    let source = format!(
        r#"collect tokenizer
let tok = tokenizer.new()
tok.train_file("{}", 20)
write(tok.decode(tok.encode("hola mundo")))
write(tok.vocab.len == tok.vocab_size())
let reglas = tok.merge_rules()
write(reglas.len == tok.merges())
let tok2 = tokenizer.train_file("{}", 20)
let voc = tok2.vocab
let toks = tok2.tokens
write(voc[0] == toks[0])
"#,
        escaped, escaped
    );
    let output = run_source("tok_train_file", &source);
    let _ = fs::remove_file(&corpus);
    assert_success_with_stdout(&output, "hola mundo\ntrue\ntrue\ntrue\n");
}
