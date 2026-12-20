//! Tests de integración de la librería `bpe` (`collect bpe`) y de su
//! alias de compatibilidad `tokenizer`.
//!
//! Caja negra: programa `.tlang` temporal + binario `tensorlang`.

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

fn unique_temp(label: &str, extension: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "tensorlang_bpe_{}_{}_{}_{}.{}",
        label,
        std::process::id(),
        nanos,
        n,
        extension
    ))
}

fn run_source(label: &str, source: &str) -> Output {
    let path = unique_temp(label, "tlang");
    fs::write(&path, ensure_end(source)).expect("escribir programa temporal");
    let result = Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg(&path)
        .stdin(Stdio::null())
        .output();
    let _ = fs::remove_file(&path);
    result.expect("ejecutar el binario tensorlang")
}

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

fn parse_int_line(text: &str) -> i64 {
    text.trim()
        .parse::<i64>()
        .unwrap_or_else(|_| panic!("se esperaba un entero, se obtuvo {:?}", text))
}

#[test]
fn bpe_new_train_roundtrip() {
    let output = run_source(
        "new_train",
        r#"collect bpe
let tok = bpe.new()
tok.train("hola hola hola mundo mundo", 20)
write(tok.decode(tok.encode("hola mundo")))
"#,
    );
    assert_eq!(assert_success(&output), "hola mundo\n");
}

#[test]
fn bpe_train_atajo_y_consultas() {
    let output = run_source(
        "train_atajo",
        r#"collect bpe
let tok = bpe.train("hola hola hola mundo mundo", 20)
write(tok.vocab_size())
write(tok.merges())
write(tok.contains("h"))
write(tok.contains("zzz"))
write(tok.id("h"))
write(tok.decode(tok.encode("hola mundo")))
"#,
    );
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 6, "stdout: {:?}", stdout);
    let vocab = parse_int_line(lines[0]);
    assert!(
        (9..=20).contains(&vocab),
        "vocab_size {} fuera de [9,20]",
        vocab
    );
    let merges = parse_int_line(lines[1]);
    assert!(
        merges >= 1,
        "se esperaban merges >= 1, se obtuvo {}",
        merges
    );
    assert_eq!(lines[2], "true", "contains('h')");
    assert_eq!(lines[3], "false", "contains('zzz')");
    let id = parse_int_line(lines[4]);
    assert!(id >= 0, "id('h') debería ser >= 0, se obtuvo {}", id);
    assert_eq!(lines[5], "hola mundo");
}

#[test]
fn bpe_save_load_roundtrip() {
    let save_path = unique_temp("save_load", "bpe");
    let escaped = escape_path_for_tlang(&save_path);
    let source = format!(
        r#"collect bpe
let tok = bpe.train("hola hola hola mundo mundo", 20)
write(tok.vocab_size())
tok.save("{}")
let t2 = bpe.load("{}")
write(t2.vocab_size())
write(t2.decode(t2.encode("hola mundo")))
"#,
        escaped, escaped
    );
    let output = run_source("save_load", &source);
    let _ = fs::remove_file(&save_path);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 3, "stdout: {:?}", stdout);
    assert_eq!(lines[0], lines[1], "vocab_size debería preservarse");
    assert_eq!(lines[2], "hola mundo");
}

#[test]
fn bpe_encode_strict_falla_con_simbolo_desconocido() {
    let output = run_source(
        "encode_strict",
        r#"collect bpe
let tok = bpe.train("ab ab", 10)
write(tok.decode(tok.encode_strict("abz")))
"#,
    );
    assert_error_contains(&output, "no está en el vocabulario");
}

#[test]
fn bpe_encode_strict_funciona_con_texto_conocido() {
    let output = run_source(
        "encode_strict_ok",
        r#"collect bpe
let tok = bpe.train("ab ab", 10)
write(tok.decode(tok.encode_strict("ab")))
"#,
    );
    assert_eq!(assert_success(&output), "ab\n");
}

#[test]
fn bpe_miembro_desconocido_falla() {
    let output = run_source("miembro_bad", "collect bpe\nwrite(bpe.noexiste())\n");
    assert_error_contains(&output, "no tiene 'noexiste'");
}

#[test]
fn bpe_metodo_desconocido_falla() {
    let output = run_source(
        "metodo_bad",
        r#"collect bpe
let tok = bpe.new()
tok.noexiste()
"#,
    );
    assert_error_contains(&output, "no tiene el método");
}

#[test]
fn bpe_alias_tokenizer_conserva_la_api() {
    let output = run_source(
        "alias_tokenizer",
        r#"collect tokenizer
let tok = bpe()
tok.train("hola hola hola mundo mundo", 20)
write(tok.decode(tok.encode("hola mundo")))
let t2 = tokenizer.train("hola hola mundo mundo", 20)
write(t2.decode(t2.encode("hola mundo")))
let t3 = tokenizer.new()
t3.train("hola mundo", 10)
write(t3.vocab_size() > 0)
"#,
    );
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines,
        vec!["hola mundo", "hola mundo", "true"],
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn bpe_valida_argumentos() {
    let output = run_source(
        "vocab_cero",
        r#"collect bpe
let tok = bpe.train("abc", 0)
"#,
    );
    assert_error_contains(&output, "vocab_size >= 1");
}

#[test]
fn bpe_tokens_vocab_y_reglas() {
    let output = run_source(
        "tokens_vocab_reglas",
        r#"collect bpe
let tok = bpe.train("hola hola hola mundo mundo", 20)
let vocab = tok.vocab
write(vocab.len == tok.vocab_size())
let toks = tok.tokens
write(toks.len == vocab.len)
write(vocab[0] == tok.token(0))
write(vocab[-1] == tok.token(tok.vocab_size() - 1))
let ids = tok.encode("hola mundo")
write(tok.token_count("hola mundo") == ids.numel)
let reglas = tok.merge_rules()
write(reglas.len == tok.merges())
let regla = reglas[0]
write(regla.izquierda + regla.derecha == regla.resultado)
write(regla.orden)
write(regla.izquierda != "")
write(regla.derecha != "")
let vacio = bpe.train("a", 1)
let rv = vacio.merge_rules()
write(rv.len)
write(rv.vacia)
"#,
    );
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines,
        vec![
            "true", "true", "true", "true", "true", "true", "true", "0", "true", "true", "0",
            "true",
        ],
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn bpe_train_file_entrena_desde_archivo() {
    let corpus = unique_temp("corpus_train_file", "txt");
    fs::write(&corpus, "hola hola hola mundo mundo").expect("escribir corpus");
    let escaped = escape_path_for_tlang(&corpus);
    let source = format!(
        r#"collect bpe
let tok = bpe.train_file("{}", 20)
write(tok.decode(tok.encode("hola mundo")))
let tok2 = bpe.new()
tok2.train_file("{}", 20)
write(tok2.decode(tok2.encode("hola mundo")))
"#,
        escaped, escaped
    );
    let output = run_source("train_file", &source);
    let _ = fs::remove_file(&corpus);
    assert_eq!(assert_success(&output), "hola mundo\nhola mundo\n");
}

#[test]
fn bpe_train_file_inexistente_falla() {
    let corpus = unique_temp("corpus_inexistente", "txt");
    let escaped = escape_path_for_tlang(&corpus);
    let source = format!(
        r#"collect bpe
let tok = bpe.train_file("{}", 20)
"#,
        escaped
    );
    let output = run_source("train_file_inexistente", &source);
    assert_error_contains(&output, "No se pudo leer el corpus BPE");
}

#[test]
fn bpe_load_contador_falso_falla_sin_reservar() {
    let file = unique_temp("bpe_contador", "bpe");
    fs::write(&file, "TENSORLANG-BPE-1\nvocab\t1000000000\n").expect("escribir bpe falso");
    let escaped = escape_path_for_tlang(&file);
    let source = format!("collect bpe\nlet tok = bpe.load(\"{}\")\n", escaped);
    let output = run_source("load_contador", &source);
    let _ = fs::remove_file(&file);
    assert_error_contains(&output, "Formato BPE invalido");
}
