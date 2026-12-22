//! Tests de integración del módulo `transformer` (`collect transformer`)
//! y de los loops `for` / `while` con `break` / `continue`.
//!
//! Ejecutan el binario como caja negra, igual que `tests/tensores.rs`:
//! programa `.tlang` temporal único + `ensure_end` si falta `<end>`.
//! Donde el contrato encadena (p. ej. `softmax(...).sum(1)`), se usa una
//! variable intermedia (`let s = ...; write(s.sum(1))`): verifica lo mismo
//! sin depender de que el postfix funcione sobre el resultado de una llamada.
//!
//! Ambigüedades / firmas asumidas (no están en BASE.md; van según el contrato):
//! - `embed(tabla, ids)`: tabla primero, ids después.
//! - `layernorm(x)`, `softmax(x)` (último eje), `relu(x)`, `gelu(x)`:
//!   un solo argumento tensorial.
//! - `block(x, wq, wk, wv, wo, w1, w2)`: firma final de la implementación
//!   (atención con proyecciones q/k/v/o + MLP, post-norm, sin biases).
//! - layernorm de fila constante: se afirma media `[0]` exacta porque
//!   `(x - media) / desvío` es 0 exacto si todo vale lo mismo. Si el formato
//!   de salida difiriera (p. ej. decimales), ese test es el único a relajar
//!   a "success + forma"; la forma `[2, 3]` se afirma en un test aparte.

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
        "tensorlang_tr_{}_{}_{}_{}.tlang",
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

fn assert_error_contains(output: &Output, needle: &str) {
    assert!(
        !output.status.success(),
        "se esperaba exit != 0 y se obtuvo {:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(output),
        stderr_of(output)
    );
    assert!(
        stderr_of(output).contains(needle),
        "stderr {:?} debería contener {:?}",
        stderr_of(output),
        needle
    );
}

// 1a. embedding: tabla de forma [vocab, dim].
#[test]
fn transformer_embedding_forma() {
    let output = run_source(
        "tr_embedding_shape",
        r#"collect transformer
let e = transformer.embedding(50, 16)
write(e.shape)
"#,
    );
    assert_success_with_stdout(&output, "[50, 16]\n");
}

// 1b. positional: tabla de posiciones [largo, dim].
#[test]
fn transformer_positional_forma() {
    let output = run_source(
        "tr_positional_shape",
        r#"collect transformer
let p = transformer.positional(4, 16)
write(p.shape)
"#,
    );
    assert_success_with_stdout(&output, "[4, 16]\n");
}

// 2. embed: busca los ids [1, 2, 3] en una tabla [50, 16] -> [3, 16].
#[test]
fn transformer_embed_forma() {
    let output = run_source(
        "tr_embed_shape",
        r#"collect transformer
let tabla = transformer.embedding(50, 16)
let x = transformer.embed(tabla, [1, 2, 3])
write(x.shape)
"#,
    );
    assert_success_with_stdout(&output, "[3, 16]\n");
}

// 3. linear: [2, 3] con pesos 3->4 y bias [4] -> [2, 4].
#[test]
fn transformer_linear_forma() {
    let output = run_source(
        "tr_linear_shape",
        r#"collect transformer
let x = zeros([2, 3])
let w = transformer.linear_layer(3, 4)
let b = zeros(4)
let y = transformer.linear(x, w, b)
write(y.shape)
"#,
    );
    assert_success_with_stdout(&output, "[2, 4]\n");
}

// 4. softmax por filas (último eje): cada fila suma 1.
//    [[1, 1], [0, 0]] -> [[0.5, 0.5], [0.5, 0.5]] -> sumas por fila [1, 1].
#[test]
fn transformer_softmax_filas_suman_1() {
    let output = run_source(
        "tr_softmax_sum",
        r#"collect transformer
let s = transformer.softmax([[1, 1], [0, 0]])
write(s.sum(1))
"#,
    );
    assert_success_with_stdout(&output, "[1, 1]\n");
}

// 5a. layernorm con fila constante: normalizado = 0 en toda la fila, así que
//     la media sobre el eje 1 es exactamente [0].
#[test]
fn transformer_layernorm_fila_constante_media_cero() {
    let output = run_source(
        "tr_layernorm_mean",
        r#"collect transformer
let n = transformer.layernorm([[2, 2, 2]])
write(n.mean(1))
"#,
    );
    assert_success_with_stdout(&output, "[0]\n");
}

// 5b. layernorm conserva la forma.
#[test]
fn transformer_layernorm_forma() {
    let output = run_source(
        "tr_layernorm_shape",
        r#"collect transformer
let n = transformer.layernorm([[1, 2, 3], [4, 5, 6]])
write(n.shape)
"#,
    );
    assert_success_with_stdout(&output, "[2, 3]\n");
}

// 6a. relu: negativos a 0, positivos intactos.
#[test]
fn transformer_relu_valores_exactos() {
    let output = run_source(
        "tr_relu",
        r#"collect transformer
write(transformer.relu([-1, 2]))
"#,
    );
    assert_success_with_stdout(&output, "[0, 2]\n");
}

// 6b. gelu(0) = 0 exacto.
#[test]
fn transformer_gelu_cero() {
    let output = run_source(
        "tr_gelu",
        r#"collect transformer
write(transformer.gelu([0]))
"#,
    );
    assert_success_with_stdout(&output, "[0]\n");
}

// 7. attention: q [2, 3], k [4, 3], v [4, 2] -> salida [2, 2]
//    (forma de v, filas = filas de q).
#[test]
fn transformer_attention_forma() {
    let output = run_source(
        "tr_attention_shape",
        r#"collect transformer
let q = [[1, 2, 3], [4, 5, 6]]
let k = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]
let v = [[1, 2], [3, 4], [5, 6], [7, 8]]
let a = transformer.attention(q, k, v)
write(a.shape)
"#,
    );
    assert_success_with_stdout(&output, "[2, 2]\n");
}

// 8. block: conserva la forma de entrada.
//    Programa reducido estilo examples/transformer.tlang: x = embed +
//    positional [3, 16], proyecciones q/k/v/o 16x16 y MLP 16->32->16.
#[test]
fn transformer_block_forma() {
    let output = run_source(
        "tr_block_shape",
        r#"collect transformer
let tabla = transformer.embedding(50, 16)
let x0 = transformer.embed(tabla, [1, 2, 3])
let pos = transformer.positional(3, 16)
let x = x0 + pos
let wq = transformer.linear_layer(16, 16)
let wk = transformer.linear_layer(16, 16)
let wv = transformer.linear_layer(16, 16)
let wo = transformer.linear_layer(16, 16)
let w1 = transformer.linear_layer(16, 32)
let w2 = transformer.linear_layer(32, 16)
let y = transformer.block(x, wq, wk, wv, wo, w1, w2)
write(y.shape)
"#,
    );
    assert_success_with_stdout(&output, "[3, 16]\n");
}

// 9. for con asignación a variable ya declarada con let:
//    0 + 1 + 2 + 3 + 4 = 10 (rango 0..5, extremo superior excluido).
#[test]
fn loops_for_asignacion_suma_10() {
    let output = run_source(
        "loop_for",
        r#"let total = 0
for i in 0..5 {
    total = total + i
}
write(total)
"#,
    );
    assert_success_with_stdout(&output, "10\n");
}

// 10. while con continue y break. Traza (el increment va primero):
//     i=1: suma 1 -> total 1
//     i=2: suma 2 -> total 3
//     i=3: when i == 3 { continue } saltea la suma (total sigue 3)
//     i=4: suma 4 -> total 7
//     i=5: suma 5 -> total 12
//     i=6: when i > 5 { break } corta ANTES de sumar (total sigue 12)
//     Esperado: 1 + 2 + 4 + 5 = 12.
#[test]
fn loops_while_break_continue_traza_12() {
    let output = run_source(
        "loop_while",
        r#"let total = 0
let i = 0
while i < 10 {
    i = i + 1
    when i == 3 {
        continue
    }
    when i > 5 {
        break
    }
    total = total + i
}
write(total)
"#,
    );
    assert_success_with_stdout(&output, "12\n");
}

// 11a. Asignar sin `let` previo a una variable inexistente: error.
#[test]
fn asignacion_sin_let_previo_falla() {
    let output = run_source(
        "assign_sin_let",
        r#"total = 10
write(total)
"#,
    );
    assert_error(&output);
}

// 11b. break fuera de cualquier loop: error.
#[test]
fn break_fuera_de_loop_falla() {
    let output = run_source("break_fuera", "break\n");
    assert_error(&output);
}

// 12. linear con formas incompatibles: error y stderr con "forma".
//     Se usa bias incompatible (5 contra salida 4) a propósito: un mismatch
//     entrada/pesos delegaría en el error de matmul, que en tests/tensores.rs
//     se verifica por "@", mientras que el contrato acá pide "forma".
#[test]
fn transformer_linear_formas_incompatibles_falla_con_forma() {
    let output = run_source(
        "tr_linear_bad_shape",
        r#"collect transformer
let x = zeros([2, 3])
let w = transformer.linear_layer(3, 4)
let b = zeros(5)
write(transformer.linear(x, w, b))
"#,
    );
    assert_error_contains(&output, "forma");
}

#[test]
fn transformer_causal_mask_valores() {
    let output = run_source(
        "tr_causal_mask",
        r#"collect transformer
write(transformer.causal_mask(3))
"#,
    );
    assert_success_with_stdout(
        &output,
        "[[0, -1000000000, -1000000000], [0, 0, -1000000000], [0, 0, 0]]\n",
    );
    let bad = run_source(
        "tr_causal_mask_neg",
        r#"collect transformer
write(transformer.causal_mask(-1))
"#,
    );
    assert_error_contains(&bad, "entero no negativo");
}

#[test]
fn transformer_attention_causal_solo_pasado() {
    let output = run_source(
        "tr_attention_causal",
        r#"collect transformer
let q = [[1, 0], [0, 1]]
let k = [[1, 0], [0, 1]]
let v = [[1, 2], [3, 4]]
let a = transformer.attention_causal(q, k, v)
write(a.shape)
let fila0 = a[0]
write(fila0)
"#,
    );
    assert_success_with_stdout(&output, "[2, 2]\n[1, 2]\n");
}

#[test]
fn transformer_layernorm_eps() {
    let output = run_source(
        "tr_layernorm_eps",
        r#"collect transformer
let y = transformer.layernorm([1, 2], 1)
write(y)
write(y.shape)
let c = transformer.layernorm([[5, 5]], 1)
write(c)
"#,
    );
    assert_success_with_stdout(
        &output,
        "[-0.4472135954999579, 0.4472135954999579]\n[2]\n[[0, 0]]\n",
    );
    for eps in ["0", "-1"] {
        let bad = run_source(
            "tr_layernorm_eps_bad",
            &format!(
                "collect transformer\nwrite(transformer.layernorm([1, 2], {}))\n",
                eps
            ),
        );
        assert_error_contains(&bad, "eps debe ser un número positivo");
    }
}

#[test]
fn transformer_layernorm_var_gradientes() {
    let output = run_source(
        "tr_ln_var",
        r#"collect transformer
let p = transformer.layernorm_params(2)
let gamma = p[0]
let beta = p[1]
let x = var([[1.0, 3.0]])
let y = transformer.layernorm_var(x, gamma, beta)
write(y)
let loss = mse(y, [[0.0, 0.0]])
loss.backward()
write(gamma.grad)
write(beta.grad)
write(x.grad)
"#,
    );
    assert!(
        output.status.success(),
        "exit={:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    let stdout = stdout_of(&output);
    assert!(stdout.contains("-0.99999"), "y[0]: {:?}", stdout);
    assert!(stdout.contains("0"), "forward ok: {:?}", stdout);
    // dgamma ≈ [-1·xhat0 - 0, ...]: con gamma=1 inicial, gradiente
    // de gamma es dy·xhat ≈ [0.99999, 1.99998]-ish; dbeta = dy ≈ y.
    assert!(stdout.contains("0.9999"), "dgamma: {:?}", stdout);
}

#[test]
fn transformer_batchnorm_train_eval_y_running() {
    let output = run_source(
        "tr_bn",
        r#"collect transformer
let p = transformer.batchnorm_params(2)
let gamma = p[0]
let beta = p[1]
let media_run = p[2]
let var_run = p[3]
let x = var([[1.0, 10.0], [3.0, 20.0]])
let ytr = transformer.batchnorm_var(x, gamma, beta, media_run, var_run, true, 0.1)
write(ytr)
write(media_run)
write(var_run)
let yev = transformer.batchnorm_var(x, gamma, beta, media_run, var_run, false, 0.1)
write(yev)
let loss = mse(ytr, [[0.0, 0.0], [0.0, 0.0]])
loss.backward()
write(gamma.grad)
write(beta.grad)
write("ok")
"#,
    );
    assert!(
        output.status.success(),
        "exit={:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    let stdout = stdout_of(&output);
    assert!(stdout.contains("ok"), "batchnorm completo: {:?}", stdout);
    // running media tras 1 paso: momentum·0 + (1−momentum)·lote
    // = 0.9·[2, 15] = [1.8, 13.5] (convención PyTorch).
    assert!(
        stdout.contains("1.8") && stdout.contains("13.5"),
        "media_run actualizada: {:?}",
        stdout
    );
}

#[test]
fn transformer_batchnorm_errores() {
    for (source, needle) in [
        (
            "collect transformer\nlet p = transformer.layernorm_params(3)\nlet y = transformer.layernorm_var([[1.0, 2.0]], p[0], p[1])\n",
            "gamma debe ser 1D de 2 elementos",
        ),
        (
            "collect transformer\nlet p = transformer.batchnorm_params(3)\nlet y = transformer.batchnorm_var([[1.0, 2.0]], p[0], p[1], p[2], p[3], true)\n",
            "gamma debe ser 1D de 2 elementos",
        ),
        (
            "collect transformer\nlet p = transformer.batchnorm_params(2)\nlet y = transformer.batchnorm_var([[1.0, 2.0]], p[0], p[1], p[2], p[3], true, 1.5)\n",
            "momentum debe cumplir",
        ),
        (
            "collect transformer\nlet y = transformer.batchnorm_var([1.0, 2.0], [1.0], [0.0], [0.0], [1.0], true)\n",
            "al menos 2 dimensiones",
        ),
    ] {
        let output = run_source("tr_bn_bad", source);
        assert_error_contains(&output, needle);
    }
}

#[test]
fn transformer_dimensiones_enormes_fallan_con_error_claro() {
    for (call, expected) in [
        ("transformer.embedding(5000, 5000)", "demasiado grandes"),
        ("transformer.positional(5000, 5000)", "demasiado grandes"),
        ("transformer.linear_layer(5000, 5000)", "demasiado grandes"),
        ("transformer.causal_mask(5000)", "demasiado grandes"),
    ] {
        let source = format!("collect transformer\nlet t = {}\n", call);
        let output = run_source("tr_dims_enormes", &source);
        assert_error_contains(&output, expected);
        assert!(
            stderr_of(&output).contains("transformer."),
            "stderr debería nombrar la función: {:?}",
            stderr_of(&output)
        );
    }
}

#[test]
fn transformer_multihead_attention_valores_y_causal() {
    let output = run_source(
        "tr_mha",
        r#"collect transformer
let q = zeros(2, 4)
let v = [[1, 2, 3, 4], [5, 6, 7, 8]]
let y = transformer.multihead_attention(q, q, v, 2)
write(y)
write(y.shape)
let c = transformer.multihead_attention(q, q, v, 2, true)
write(c)
"#,
    );
    assert_success_with_stdout(
        &output,
        "[[3, 4, 5, 6], [3, 4, 5, 6]]\n[2, 4]\n[[1, 2, 3, 4], [3, 4, 5, 6]]\n",
    );
}

#[test]
fn transformer_multihead_attention_errores() {
    for (expr, needle) in [
        (
            "transformer.multihead_attention(zeros(2, 4), zeros(2, 4), zeros(2, 4), 0)",
            "heads debe ser >= 1",
        ),
        (
            "transformer.multihead_attention(zeros(2, 4), zeros(2, 4), zeros(2, 4), 3)",
            "divisible",
        ),
        (
            "transformer.multihead_attention(zeros(2, 4), zeros(2, 4), zeros(3, 4), 2)",
            "filas de k y v",
        ),
        (
            "transformer.multihead_attention(zeros(2, 4), zeros(2, 3), zeros(2, 3), 2)",
            "no coinciden",
        ),
        (
            "transformer.multihead_attention(zeros(2, 4), zeros(2, 4), zeros(2, 4), 2, 1)",
            "'causal' debe ser bool",
        ),
        (
            "transformer.multihead_attention(zeros(2, 4), zeros(2, 4), zeros(2, 4))",
            "espera 4 o 5",
        ),
    ] {
        let source = format!("collect transformer\nlet y = {}\n", expr);
        let output = run_source("tr_mha_bad", &source);
        assert_error_contains(&output, needle);
    }
}

#[test]
fn transformer_block_multihead_forma_y_errores() {
    let output = run_source(
        "tr_block_mha",
        r#"collect transformer
let x = [[1, 0, 0, 0], [0, 1, 0, 0]]
let wq = transformer.linear_layer(4, 4)
let wk = transformer.linear_layer(4, 4)
let wv = transformer.linear_layer(4, 4)
let wo = transformer.linear_layer(4, 4)
let w1 = transformer.linear_layer(4, 8)
let w2 = transformer.linear_layer(8, 4)
let y = transformer.block_multihead(x, wq, wk, wv, wo, w1, w2, 2)
write(y.shape)
let yc = transformer.block_multihead(x, wq, wk, wv, wo, w1, w2, 2, true)
write(yc.shape)
"#,
    );
    assert_success_with_stdout(&output, "[2, 4]\n[2, 4]\n");

    let bad = run_source(
        "tr_block_mha_bad",
        r#"collect transformer
let x = [[1, 0, 0, 0], [0, 1, 0, 0]]
let w = transformer.linear_layer(4, 4)
let w1 = transformer.linear_layer(4, 8)
let w2 = transformer.linear_layer(8, 4)
write(transformer.block_multihead(x, w, w, w, w, w1, w2, 3))
"#,
    );
    assert_error_contains(&bad, "divisible");
}
