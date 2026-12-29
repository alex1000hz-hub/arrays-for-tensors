//! Tests de `trial`/`error`/`final`: el `try`/`except`/`finally`
//! de TensorLang, con categorías por mensaje y variable ligada.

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
        "tensorlang_trial_{}_{}_{}_{}.tlang",
        label,
        std::process::id(),
        nanos,
        n
    ));
    fs::write(&path, ensure_end(source)).expect("escribir programa temporal");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tensorlang"));
    cmd.arg(&path).stdin(Stdio::null());
    let result = cmd.output();
    let _ = fs::remove_file(&path);
    result.expect("ejecutar el binario tensorlang")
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

fn assert_error_contains(output: &Output, needle: &str) {
    let stderr = stderr_of(output);
    assert!(
        !output.status.success() && stderr.contains(needle),
        "se esperaba error con {:?}\nexit={:?}\nstdout: {:?}\nstderr: {:?}",
        needle,
        output.status,
        stdout_of(output),
        stderr
    );
}

#[test]
fn atrapa_y_continua_con_final() {
    let stdout = assert_success(&run_source(
        "atrapa",
        "trial {\n    write(1 / 0)\n} error {\n    write(\"atrapado\")\n} final {\n    write(\"siempre\")\n}\nwrite(\"despues\")\n<end>\n",
    ));
    assert_eq!(stdout, "atrapado\nsiempre\ndespues\n");
}

#[test]
fn sin_error_no_corren_los_brazos() {
    let stdout = assert_success(&run_source(
        "sinerror",
        "trial {\n    write(\"ok\")\n} error {\n    write(\"no\")\n} final {\n    write(\"fin\")\n}\n<end>\n",
    ));
    assert_eq!(stdout, "ok\nfin\n");
}

#[test]
fn error_e_liga_el_mensaje() {
    let stdout = assert_success(&run_source(
        "ligare",
        "trial {\n    write(nope)\n} error e {\n    write(e)\n}\n<end>\n",
    ));
    assert!(stdout.contains("no definida"), "stdout: {:?}", stdout);
    assert!(stdout.contains("nope"), "stdout: {:?}", stdout);
}

#[test]
fn categoria_name_antes_que_all() {
    let stdout = assert_success(&run_source(
        "catname",
        "trial {\n    write(nope)\n} error name {\n    write(\"es name\")\n} error all {\n    write(\"otro\")\n}\n<end>\n",
    ));
    assert_eq!(stdout, "es name\n");
}

#[test]
fn categoria_value_division_por_cero() {
    let stdout = assert_success(&run_source(
        "catvalue",
        "trial {\n    let x = 1 / 0\n} error value {\n    write(\"valor\")\n}\n<end>\n",
    ));
    assert_eq!(stdout, "valor\n");
}

#[test]
fn categoria_indexerror() {
    let stdout = assert_success(&run_source(
        "catindex",
        "let xs = lista(1, 2)\ntrial {\n    write(xs[9])\n} error indexerror {\n    write(\"indice\")\n}\n<end>\n",
    ));
    assert_eq!(stdout, "indice\n");
}

#[test]
fn categoria_attribution() {
    let stdout = assert_success(&run_source(
        "catattr",
        "let t = var([[1.0]])\ntrial {\n    write(t.noexiste())\n} error attribution {\n    write(\"atribucion\")\n}\n<end>\n",
    ));
    assert_eq!(stdout, "atribucion\n");
}

#[test]
fn categoria_no_coincide_relanza() {
    let output = run_source(
        "nomatch",
        "trial {\n    write(nope)\n} error value {\n    write(\"valor\")\n}\n<end>\n",
    );
    assert_error_contains(&output, "no definida");
    assert!(
        !stdout_of(&output).contains("valor"),
        "stdout: {:?}",
        stdout_of(&output)
    );
}

#[test]
fn retorno_atraviesa_el_final() {
    let stdout = assert_success(&run_source(
        "retfinal",
        "let f() {\n    trial {\n        return 5\n    } final {\n        write(\"fin\")\n    }\n}\nwrite(f())\n<end>\n",
    ));
    assert_eq!(stdout, "fin\n5\n");
}

#[test]
fn error_en_el_brazo_propaga_tras_final() {
    let output = run_source(
        "errbrazo",
        "trial {\n    write(1 / 0)\n} error {\n    write(1 / 0)\n} final {\n    write(\"siempre\")\n}\n<end>\n",
    );
    assert_error_contains(&output, "División por cero");
    assert!(
        stdout_of(&output).contains("siempre"),
        "stdout: {:?}",
        stdout_of(&output)
    );
}

#[test]
fn zerofault_especifica_y_generica_atrapan() {
    let stdout = assert_success(&run_source(
        "zerofault",
        "trial {\n    let x = 1 / 0\n} error ZeroFault {\n    write(\"cero\")\n}\ntrial {\n    let y = 1 / 0\n} error value {\n    write(\"valor\")\n}\n<end>\n",
    ));
    assert_eq!(stdout, "cero\nvalor\n");
}

#[test]
fn shapemismatch_en_matmul() {
    let stdout = assert_success(&run_source(
        "shape",
        "let a = [[1.0, 2.0]]\nlet b = [[1.0], [2.0], [3.0]]\ntrial {\n    let c = a @ b\n} error ShapeMismatch {\n    write(\"forma\")\n}\n<end>\n",
    ));
    assert_eq!(stdout, "forma\n");
}

#[test]
fn filemissing_al_leer_ausente() {
    let stdout = assert_success(&run_source(
        "filemissing",
        "collect paths\ntrial {\n    write(paths.read(\"no_esta_xyz.txt\"))\n} error FileMissing {\n    write(\"archivo\")\n}\n<end>\n",
    ));
    assert_eq!(stdout, "archivo\n");
}

#[test]
fn brokensyntax_desde_launch() {
    let stdout = assert_success(&run_source(
        "brokensyn",
        "trial {\n    launch(\"write(\")\n} error BrokenSyntax {\n    write(\"sintaxis\")\n}\n<end>\n",
    ));
    assert_eq!(stdout, "sintaxis\n");
}

#[test]
fn badvalue_generico() {
    let stdout = assert_success(&run_source(
        "badvalue",
        "trial {\n    let t = zeros(-1)\n} error BadValue {\n    write(\"mal valor\")\n}\n<end>\n",
    ));
    assert_eq!(stdout, "mal valor\n");
}

#[test]
fn missingkey_en_modelo() {
    let stdout = assert_success(&run_source(
        "missingkey",
        "let m = {a := 1}\ntrial {\n    write(m.b)\n} error MissingKey {\n    write(\"clave\")\n}\n<end>\n",
    ));
    assert_eq!(stdout, "clave\n");
}
