//! Tests de integración de las librerías `paths` y `notebooks` de AFT.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn unique_dir(label: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "tensorlang_nb_{}_{}_{}_{}",
        label,
        std::process::id(),
        nanos,
        n
    ))
}

fn run_program_file(dir: &Path, code: &str) -> Output {
    run_program_file_with_env(dir, code, &[])
}

fn run_program_file_with_env(dir: &Path, code: &str, envs: &[(&str, &str)]) -> Output {
    let program_path = dir.join("prog.tlang");
    fs::write(&program_path, code).expect("escribir programa");
    let mut command = Command::new(env!("CARGO_BIN_EXE_tensorlang"));
    command.arg(&program_path).stdin(Stdio::null());
    for (key, value) in envs {
        command.env(key, value);
    }
    command.output().expect("ejecutar el binario tensorlang")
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
        "exit={:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(output),
        stderr_of(output)
    );
    stdout_of(output)
}

fn normalized_dir(path: &Path) -> String {
    let mut text = path.to_string_lossy().replace('\\', "/");
    if !text.ends_with('/') {
        text.push('/');
    }
    text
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

#[test]
fn paths_here_y_out_segun_el_archivo() {
    let root = unique_dir("paths");
    let sub = root.join("sub");
    fs::create_dir_all(&sub).expect("crear subcarpeta");
    let code = concat!(
        "collect paths\n",
        "write(relative.path(__here__))\n",
        "write(relative.path(__out__))\n",
        "write(paths.path(__here__))\n",
        "write(relative.path(\"a\\\\b\"))\n",
        "<end>\n",
    );
    let output = run_program_file(&sub, code);
    let stdout = assert_success(&output);
    let here = normalized_dir(&sub);
    let out = normalized_dir(&root);
    let expected_lines = vec![here.as_str(), out.as_str(), here.as_str(), "a/b/"];
    let actual_lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(actual_lines, expected_lines, "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn notebooks_read_y_run_math() {
    let root = unique_dir("notebooks");
    let sub = root.join("sub");
    fs::create_dir_all(&sub).expect("crear subcarpeta");
    fs::write(
        sub.join("demo.note"),
        r#"{"format":"TENSORLANG-NOTE","version":1,"title":"demo","created":"2026-12-15T00:00:00Z","cells":[{"formula":"x^2 - 4 = 0","strokes":"[]","result":"","procedure":""}]}"#,
    )
    .expect("escribir demo.note");
    let code = concat!(
        "collect paths\n",
        "collect notebooks\n",
        "let archivo = relative.path(__here__) + \"demo.note\"\n",
        "let nb = notebooks.file(archivo, \"read\")\n",
        "write(nb.formula)\n",
        "let resultado = run.math(nb)\n",
        "write(resultado.result)\n",
        "write(resultado.procedure)\n",
        "<end>\n",
    );
    let output = run_program_file(&sub, code);
    let stdout = assert_success(&output);
    assert!(stdout.contains("x^2 - 4 = 0"), "stdout: {:?}", stdout);
    assert!(stdout.contains("x = -2, x = 2"), "stdout: {:?}", stdout);
    assert!(stdout.contains("Planteo"), "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn notebooks_tensor_roundtrip_write_read() {
    let root = unique_dir("tensor_rt");
    let sub = root.join("sub");
    fs::create_dir_all(&sub).expect("crear subcarpeta");
    let note_path = sub.join("t.note");
    let note_path_str = note_path.to_string_lossy().replace('\\', "/");
    let code = format!(
        r#"collect notebooks
model {{
    name := "t"
    formula := "x"
    result_tensor := [[1, 2], [3, 4]]
}}
notebooks.file("{}", "write", model)
let nb = notebooks.file("{}", "read")
write(nb.result_tensor)
write(nb.result_tensor + 1)
<end>
"#,
        note_path_str, note_path_str
    );
    let output = run_program_file(&sub, &code);
    let stdout = assert_success(&output);
    assert_eq!(
        stdout, "[[1, 2], [3, 4]]\n[[2, 3], [4, 5]]\n",
        "stdout: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn notebooks_run_math_tensorial_en_aft() {
    let root = unique_dir("tensor_run");
    let sub = root.join("sub");
    fs::create_dir_all(&sub).expect("crear subcarpeta");
    fs::write(
        sub.join("demo.note"),
        r#"{"format":"TENSORLANG-NOTE","version":1,"title":"t","cells":[{"formula":"[[1, 2], [3, 4]] @ [[5, 6], [7, 8]]","strokes":"[]","result":"","procedure":""}]}"#,
    )
    .expect("escribir demo.note");
    let code = concat!(
        "collect paths\n",
        "collect notebooks\n",
        "let archivo = relative.path(__here__) + \"demo.note\"\n",
        "let nb = notebooks.file(archivo, \"read\")\n",
        "let resultado = run.math(nb)\n",
        "write(resultado.result)\n",
        "write(resultado.result_tensor + 1)\n",
        "<end>\n",
    );
    let output = run_program_file(&sub, code);
    let stdout = assert_success(&output);
    assert!(
        stdout.contains("[[19, 22], [43, 50]]"),
        "stdout: {:?}",
        stdout
    );
    assert!(
        stdout.contains("[[20, 23], [44, 51]]"),
        "stdout: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&root);
}

const NOTA_MULTI: &str = r#"{"format":"TENSORLANG-NOTE","version":1,"title":"multi","created":"2026-12-15T00:00:00Z","cells":[{"formula":"1 + 1","strokes":"[]","result":"2","procedure":"sumar"},{"formula":"x^2 - 4 = 0","strokes":"[]","result":"x = -2, x = 2","procedure":"factorizar","result_tensor":[[2, 3], [4, 5]]}]}"#;

#[test]
fn notebooks_multi_celda_cuenta_y_cell() {
    let root = unique_dir("multi");
    let sub = root.join("sub");
    fs::create_dir_all(&sub).expect("crear subcarpeta");
    fs::write(sub.join("multi.note"), NOTA_MULTI).expect("escribir multi.note");
    let code = concat!(
        "collect paths\n",
        "collect notebooks\n",
        "let archivo = relative.path(__here__) + \"multi.note\"\n",
        "write(notebooks.count(archivo))\n",
        "let nb = notebooks.file(archivo, \"read\")\n",
        "let celdas = nb.celdas\n",
        "write(celdas.len)\n",
        "let c0 = celdas[0]\n",
        "let c1 = celdas[1]\n",
        "write(c0.formula)\n",
        "write(c1.formula)\n",
        "let ultima = notebooks.cell(archivo, -1)\n",
        "write(ultima.indice)\n",
        "write(ultima.total)\n",
        "write(ultima.formula)\n",
        "write(ultima.title)\n",
        "write(ultima.created)\n",
        "write(ultima.result_tensor)\n",
        "let primera = notebooks.cell(archivo, 0)\n",
        "write(primera.indice)\n",
        "write(primera.total)\n",
        "write(primera.formula)\n",
        "write(primera.title)\n",
        "write(primera.created)\n",
        "write(primera.result_tensor)\n",
        "<end>\n",
    );
    let output = run_program_file(&sub, code);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines,
        vec![
            "2",
            "2",
            "1 + 1",
            "x^2 - 4 = 0",
            "1",
            "2",
            "x^2 - 4 = 0",
            "multi",
            "2026-12-15T00:00:00Z",
            "[[2, 3], [4, 5]]",
            "0",
            "2",
            "1 + 1",
            "multi",
            "2026-12-15T00:00:00Z",
            "",
        ],
        "stdout: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn notebooks_cell_indice_fuera_de_rango_falla() {
    let root = unique_dir("cell_bad");
    let sub = root.join("sub");
    fs::create_dir_all(&sub).expect("crear subcarpeta");
    fs::write(sub.join("multi.note"), NOTA_MULTI).expect("escribir multi.note");
    let code = concat!(
        "collect paths\n",
        "collect notebooks\n",
        "let archivo = relative.path(__here__) + \"multi.note\"\n",
        "let c = notebooks.cell(archivo, 5)\n",
        "<end>\n",
    );
    let output = run_program_file(&sub, code);
    assert_error_contains(&output, "fuera de rango");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn notebooks_append_conserva_created_y_agrega_celdas() {
    let root = unique_dir("append");
    let sub = root.join("sub");
    fs::create_dir_all(&sub).expect("crear subcarpeta");
    let code = concat!(
        "collect paths\n",
        "collect notebooks\n",
        "let archivo = relative.path(__here__) + \"diario.note\"\n",
        "model {\n",
        "    title := \"Diario\"\n",
        "    formula := \"1 + 1\"\n",
        "    result := \"2\"\n",
        "}\n",
        "write(notebooks.file(archivo, \"write\", model))\n",
        "let nb1 = notebooks.file(archivo, \"read\")\n",
        "write(nb1.created != \"\")\n",
        "write(nb1.title)\n",
        "let creado = nb1.created\n",
        "model {\n",
        "    title := \"Diario\"\n",
        "    formula := \"2 + 2\"\n",
        "    result := \"4\"\n",
        "    result_tensor := [7, 8]\n",
        "}\n",
        "write(notebooks.file(archivo, \"append\", model))\n",
        "let nb2 = notebooks.file(archivo, \"read\")\n",
        "write(nb2.title)\n",
        "write(nb2.created == creado)\n",
        "write(notebooks.count(archivo))\n",
        "let c0 = notebooks.cell(archivo, 0)\n",
        "let c1 = notebooks.cell(archivo, 1)\n",
        "write(c0.formula)\n",
        "write(c1.formula)\n",
        "let t1 = c1.result_tensor\n",
        "write(t1)\n",
        "write(c1.result)\n",
        "let nuevo = relative.path(__here__) + \"nuevo.note\"\n",
        "model {\n",
        "    title := \"Nuevo\"\n",
        "    formula := \"3 + 3\"\n",
        "    result := \"6\"\n",
        "}\n",
        "write(notebooks.file(nuevo, \"append\", model))\n",
        "write(notebooks.count(nuevo))\n",
        "let nn = notebooks.file(nuevo, \"read\")\n",
        "write(nn.title)\n",
        "write(nn.formula)\n",
        "write(nn.created != \"\")\n",
        "<end>\n",
    );
    let output = run_program_file(&sub, code);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines,
        vec![
            "true", "true", "Diario", "true", "Diario", "true", "2", "1 + 1", "2 + 2", "[7, 8]",
            "4", "true", "1", "Nuevo", "3 + 3", "true",
        ],
        "stdout: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn notebooks_eval_formula_y_tensorial() {
    let root = unique_dir("eval");
    let sub = root.join("sub");
    fs::create_dir_all(&sub).expect("crear subcarpeta");
    let code = concat!(
        "collect notebooks\n",
        "let r = notebooks.eval(\"x^2 - 4 = 0\")\n",
        "write(r.result)\n",
        "let r2 = notebooks.eval(\"[[1, 2], [3, 4]] @ [[5, 6], [7, 8]]\")\n",
        "write(r2.result)\n",
        "write(r2.result_tensor)\n",
        "<end>\n",
    );
    let output = run_program_file(&sub, code);
    let stdout = assert_success(&output);
    assert_eq!(
        stdout, "x = -2, x = 2\n[[19, 22], [43, 50]]\n[[19, 22], [43, 50]]\n",
        "stdout: {:?}",
        stdout
    );

    let bad = concat!(
        "collect notebooks\n",
        "let r = notebooks.eval(123)\n",
        "<end>\n",
    );
    let output = run_program_file(&sub, bad);
    assert_error_contains(&output, "debe ser un stringt");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn notebooks_version_no_entera_falla() {
    let root = unique_dir("version_mala");
    let sub = root.join("sub");
    fs::create_dir_all(&sub).expect("crear subcarpeta");
    fs::write(
        sub.join("mala.note"),
        r#"{"format":"TENSORLANG-NOTE","version":"1","title":"mala","cells":[]}"#,
    )
    .expect("escribir mala.note");
    let code = concat!(
        "collect paths\n",
        "collect notebooks\n",
        "let archivo = relative.path(__here__) + \"mala.note\"\n",
        "let nb = notebooks.file(archivo, \"read\")\n",
        "<end>\n",
    );
    let output = run_program_file(&sub, code);
    assert_error_contains(&output, "'version' debe ser el número entero 1");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn notebooks_result_tensor_irregular_falla_en_vez_de_nil() {
    let root = unique_dir("irregular");
    let sub = root.join("sub");
    fs::create_dir_all(&sub).expect("crear subcarpeta");
    fs::write(
        sub.join("irregular.note"),
        r#"{"format":"TENSORLANG-NOTE","version":1,"title":"irregular","cells":[{"formula":"x","strokes":"[]","result":"","procedure":"","result_tensor":[[1, 2], [3]]}]}"#,
    )
    .expect("escribir irregular.note");
    let read_code = concat!(
        "collect paths\n",
        "collect notebooks\n",
        "let archivo = relative.path(__here__) + \"irregular.note\"\n",
        "let nb = notebooks.file(archivo, \"read\")\n",
        "<end>\n",
    );
    let read = run_program_file(&sub, read_code);
    assert_error_contains(&read, "result_tensor irregular");

    let cell_code = concat!(
        "collect paths\n",
        "collect notebooks\n",
        "let archivo = relative.path(__here__) + \"irregular.note\"\n",
        "let c = notebooks.cell(archivo, 0)\n",
        "<end>\n",
    );
    let cell = run_program_file(&sub, cell_code);
    assert_error_contains(&cell, "result_tensor irregular");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn notebooks_run_math_respeta_timeout_del_engine() {
    let root = unique_dir("engine_timeout");
    let sub = root.join("sub");
    fs::create_dir_all(&sub).expect("crear subcarpeta");
    fs::write(
        sub.join("nota.note"),
        r#"{"format":"TENSORLANG-NOTE","version":1,"title":"t","cells":[{"formula":"x^2 - 4 = 0","strokes":"[]","result":"","procedure":""}]}"#,
    )
    .expect("escribir nota.note");
    let engine = root.join("engine_lento.py");
    fs::write(
        &engine,
        "import sys, time\nsys.stdin.read()\ntime.sleep(30)\nprint('{}')\n",
    )
    .expect("escribir engine lento");
    let engine_text = engine.to_string_lossy().replace('\\', "/");
    let code = concat!(
        "collect paths\n",
        "collect notebooks\n",
        "let archivo = relative.path(__here__) + \"nota.note\"\n",
        "let nb = notebooks.file(archivo, \"read\")\n",
        "let r = run.math(nb)\n",
        "write(r.result)\n",
        "<end>\n",
    );
    let started = Instant::now();
    let output = run_program_file_with_env(
        &sub,
        code,
        &[
            ("MATHNOTE_ENGINE", engine_text.as_str()),
            ("MATHNOTE_TIMEOUT", "0.3"),
        ],
    );
    let elapsed = started.elapsed();
    assert_error_contains(&output, "superó el tiempo límite");
    assert!(
        elapsed.as_secs() < 8,
        "el timeout del engine tardó demasiado: {:?}",
        elapsed
    );
    let _ = fs::remove_dir_all(&root);
}
