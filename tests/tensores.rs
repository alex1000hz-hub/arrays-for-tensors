//! Tests de integración de tensores.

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
        "tensorlang_ten_{}_{}_{}_{}.tlang",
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
fn literal_imprime() {
    let output = run_source("literal", "write([[1, 2], [3, 4]])\n");
    assert_success_with_stdout(&output, "[[1, 2], [3, 4]]\n");
}

#[test]
fn suma_broadcast_escalar() {
    let output = run_source("bcast_scalar", "write([[1, 2], [3, 4]] + 10)\n");
    assert_success_with_stdout(&output, "[[11, 12], [13, 14]]\n");
}

#[test]
fn broadcasting_filas() {
    let output = run_source("bcast_filas", "write([[1], [2]] + [10, 20, 30])\n");
    assert_success_with_stdout(&output, "[[11, 21, 31], [12, 22, 32]]\n");
}

#[test]
fn matmul_con_transpose() {
    let output = run_source("matmul", "let a = [[1, 2], [3, 4]]\nwrite(a @ a.T)\n");
    assert_success_with_stdout(&output, "[[5, 11], [11, 25]]\n");
}

#[test]
fn shape_ndim_numel() {
    let output = run_source(
        "props",
        "let a = [[1, 2, 3], [4, 5, 6]]\nwrite(a.shape)\nwrite(a.ndim)\nwrite(a.numel)\n",
    );
    assert_success_with_stdout(&output, "[2, 3]\n2\n6\n");
}

#[test]
fn constructores() {
    let output = run_source(
        "constructores",
        "write(zeros([2, 2]))\nwrite(ones(3))\nwrite(arange(4))\nwrite(eye(2))\n",
    );
    assert_success_with_stdout(
        &output,
        "[[0, 0], [0, 0]]\n[1, 1, 1]\n[0, 1, 2, 3]\n[[1, 0], [0, 1]]\n",
    );
}

#[test]
fn reshape_y_transpose() {
    let output = run_source(
        "reshape",
        "let a = arange(6)\nwrite(a.reshape(2, 3))\nwrite(a.reshape([3, 2]).T)\n",
    );
    assert_success_with_stdout(&output, "[[0, 1, 2], [3, 4, 5]]\n[[0, 2, 4], [1, 3, 5]]\n");
}

#[test]
fn reducciones() {
    let output = run_source(
        "reducciones",
        "let a = [[1, 2], [3, 4]]\nwrite(a.sum())\nwrite(a.mean())\nwrite(a.min())\nwrite(a.max())\nwrite(a.sum(0))\n",
    );
    assert_success_with_stdout(&output, "10\n2.5\n1\n4\n[4, 6]\n");
}

#[test]
fn indexacion_y_slicing() {
    let output = run_source(
        "index",
        "let a = [[1, 2], [3, 4], [5, 6]]\nwrite(a[1])\nwrite(a[:, 1])\nwrite(a[0, 0])\nwrite(a[1:])\n",
    );
    assert_success_with_stdout(&output, "[3, 4]\n[2, 4, 6]\n1\n[[3, 4], [5, 6]]\n");
}

#[test]
fn potencia_y_unarias() {
    let output = run_source(
        "potencia",
        "write([1, 2, 3] ** 2)\nwrite(-[1, 2])\nwrite([-1, 2].abs())\nwrite([4, 9].sqrt())\n",
    );
    assert_success_with_stdout(&output, "[1, 4, 9]\n[-1, -2]\n[1, 2]\n[2, 3]\n");
}

#[test]
fn tipo_tensor_declarado() {
    let output = run_source("tipo_tensor", "let x: tensor = [1, 2]\nwrite(x)\n");
    assert_success_with_stdout(&output, "[1, 2]\n");
}

#[test]
fn rand_tiene_forma_pedida() {
    let output = run_source("rand", "write(rand([2, 2]).shape)\n");
    assert_success_with_stdout(&output, "[2, 2]\n");
}

#[test]
fn forma_incompatible_falla() {
    let output = run_source("bcast_bad", "write([[1, 2], [3, 4]] + [1, 2, 3])\n");
    assert_error_contains(&output, "forma");
}

#[test]
fn matmul_incompatible_falla() {
    let output = run_source("matmul_bad", "write([[1, 2]] @ [[1, 2]])\n");
    assert_error_contains(&output, "@");
}

#[test]
fn literal_irregular_falla() {
    let output = run_source("irregular", "write([[1, 2], [3]])\n");
    assert_error_contains(&output, "forma");
}

#[test]
fn indice_fuera_de_rango_falla() {
    let output = run_source("indice_bad", "let a = [1, 2]\nwrite(a[5])\n");
    assert_error_contains(&output, "fuera de rango");
}

#[test]
fn matmul_batched_3d() {
    let output = run_source(
        "matmul3d",
        "let a = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]\nlet b = [[[1, 0], [0, 1]], [[1, 0], [0, 1]]]\nwrite(a @ b)\n",
    );
    assert_success_with_stdout(&output, "[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]\n");
}

#[test]
fn matmul_batch_broadcast_2d() {
    let output = run_source(
        "matmul_bcast",
        "let a = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]\nwrite(a @ [[1, 0], [0, 1]])\n",
    );
    assert_success_with_stdout(&output, "[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]\n");
}

#[test]
fn matmul_dot_1d() {
    let output = run_source("matmul_dot", "write([1.0, 2.0] @ [3.0, 4.0])\n");
    assert_success_with_stdout(&output, "11\n");
}

#[test]
fn matmul_3d_incompatible_falla() {
    let output = run_source(
        "matmul3d_bad",
        "write([[[1, 2, 3], [4, 5, 6]]] @ [[1, 2], [3, 4]])\n",
    );
    assert_error_contains(&output, "@");
}

#[test]
fn constructores_gigantes_fallan_con_error_claro() {
    for (source, expected) in [
        (
            "let t = zeros(5000, 5000)\n",
            "zeros: dimensiones demasiado grandes",
        ),
        (
            "let t = ones(5000, 5000)\n",
            "ones: dimensiones demasiado grandes",
        ),
        (
            "let t = rand(5000, 5000)\n",
            "rand: dimensiones demasiado grandes",
        ),
        (
            "let t = randn(5000, 5000)\n",
            "randn: dimensiones demasiado grandes",
        ),
        ("let t = eye(5000)\n", "eye: dimensiones demasiado grandes"),
        (
            "let t = linear_var(5000, 5000)\n",
            "linear_var: dimensiones demasiado grandes",
        ),
    ] {
        let output = run_source("limite_gigante", source);
        assert_error_contains(&output, expected);
    }
}

#[test]
fn tensor_summary_campos_y_formato() {
    let output = run_source(
        "summary",
        concat!(
            "let t = [[1, 2], [3, 4]]\n",
            "let s = t.summary()\n",
            "write(s.shape)\n",
            "write(s.ndim)\n",
            "write(s.numel)\n",
            "write(s.min)\n",
            "write(s.max)\n",
            "write(s.mean)\n",
            "write(s)\n",
        ),
    );
    assert_success_with_stdout(
        &output,
        concat!(
            "[2, 2]\n",
            "2\n",
            "4\n",
            "1\n",
            "4\n",
            "2.5\n",
            "model(shape=[2, 2], ndim=2, numel=4, min=1, max=4, mean=2.5)\n",
        ),
    );
}

#[test]
fn tensor_summary_vacio_y_errores() {
    let output = run_source(
        "summary_vacio",
        concat!(
            "let e = zeros(0)\n",
            "let s = e.summary()\n",
            "write(s.shape)\n",
            "write(s.numel)\n",
            "write(s.min)\n",
            "write(s.mean)\n",
        ),
    );
    assert_success_with_stdout(&output, "[0]\n0\nNaN\nNaN\n");

    let output = run_source("summary_arg", "write([[1]].summary(1))\n");
    assert_error_contains(&output, "'summary' espera 0 argumentos");
}

#[test]
fn semilla_determinista() {
    // Misma semilla => misma secuencia (randn y rand comparten el
    // generador y la secuencia continua entre llamadas); otra
    // semilla => otra secuencia. Valores fijados al algoritmo actual.
    let output = run_source(
        "semilla",
        concat!(
            "semilla(42)\n",
            "write(randn(2, 2))\n",
            "write(rand(3))\n",
            "semilla(42)\n",
            "write(randn(2, 2))\n",
            "write(rand(3))\n",
            "seed(7)\n",
            "write(rand(2))\n",
        ),
    );
    assert_success_with_stdout(
        &output,
        "[[0.25082516255876386, 0.04666134800194286], [0.17682463132061896, -0.2593292972715813]]\n\
         [0.8070075367247221, 0.5199935267075775, 0.8256282516629384]\n\
         [[0.25082516255876386, 0.04666134800194286], [0.17682463132061896, -0.2593292972715813]]\n\
         [0.8070075367247221, 0.5199935267075775, 0.8256282516629384]\n\
         [0.3973336773078522, 0.5905832143364661]\n",
    );
}

#[test]
fn semilla_errores() {
    let output = run_source("semilla_sin_arg", "semilla()\n");
    assert_error_contains(&output, "'semilla' espera 1 argumento");
    let output = run_source("semilla_decimal", "semilla(1.5)\n");
    assert_error_contains(&output, "debe ser un número entero");
    let output = run_source("semilla_texto", "semilla(\"x\")\n");
    assert_error_contains(&output, "debe ser un número entero");
}
