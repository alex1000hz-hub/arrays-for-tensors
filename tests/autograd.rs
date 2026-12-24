//! Tests de integración del autograd mínimo de AFT (var/backward/sgd).

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn run_source(label: &str, source: &str) -> Output {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path: PathBuf = std::env::temp_dir().join(format!(
        "tensorlang_ag_{}_{}_{}_{}.tlang",
        label,
        std::process::id(),
        nanos,
        n
    ));
    fs::write(&path, source).expect("escribir programa temporal");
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
    assert!(
        !output.status.success(),
        "se esperaba exit != 0 y se obtuvo {:?}\nstdout: {:?}",
        output.status,
        stdout_of(output)
    );
    let stderr = stderr_of(output);
    assert!(
        stderr.contains(needle),
        "stderr {:?} debería contener {:?}",
        stderr,
        needle
    );
}

fn first_float(line: &str) -> f64 {
    line.split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
        .find(|token| !token.is_empty())
        .and_then(|token| token.parse::<f64>().ok())
        .unwrap_or(f64::NAN)
}

fn floats_in(line: &str) -> Vec<f64> {
    let mut values = Vec::new();
    let mut token = String::new();
    for ch in line.chars() {
        if ch.is_ascii_digit() || matches!(ch, '-' | '+' | '.' | 'e' | 'E') {
            token.push(ch);
        } else if !token.is_empty() {
            if let Ok(value) = token.parse::<f64>() {
                values.push(value);
            }
            token.clear();
        }
    }
    if !token.is_empty() {
        if let Ok(value) = token.parse::<f64>() {
            values.push(value);
        }
    }
    values
}

#[test]
fn gradiente_simple() {
    let output = run_source(
        "grad_simple",
        "let x = var(2.0)\nlet y = x * x + x\ny.backward()\nwrite(x.grad)\n<end>\n",
    );
    let stdout = assert_success(&output);
    assert_eq!(stdout.trim(), "5", "stdout: {:?}", stdout);
}

#[test]
fn entrena_regresion_lineal() {
    let code = concat!(
        "let X = [[1.0], [2.0], [3.0], [4.0]]\n",
        "let Y = [[5.0], [8.0], [11.0], [14.0]]\n",
        "let w = var([[0.0]])\n",
        "let b = var(0.0)\n",
        "for step in 0..200 {\n",
        "    let pred = X @ w + b\n",
        "    let loss = mse(pred, Y)\n",
        "    when step == 0 {\n",
        "        write(loss)\n",
        "    }\n",
        "    loss.backward()\n",
        "    sgd_step([w, b], 0.05)\n",
        "    zero_grad([w, b])\n",
        "}\n",
        "write(w)\n",
        "write(b)\n",
        "write(mse(X @ w + b, Y))\n",
        "<end>\n",
    );
    let output = run_source("entrena_regresion", code);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 4, "stdout: {:?}", stdout);
    let initial_loss = first_float(lines[0]);
    let w_value = first_float(lines[1]);
    let b_value = first_float(lines[2]);
    let final_loss = first_float(lines[3]);
    assert!(
        (initial_loss - 101.5).abs() < 1e-9,
        "loss inicial: {}",
        initial_loss
    );
    assert!((w_value - 3.0).abs() < 0.05, "w: {}", w_value);
    assert!((b_value - 2.0).abs() < 0.05, "b: {}", b_value);
    assert!(final_loss < 0.01, "loss final: {}", final_loss);
}

#[test]
fn entrena_clasificacion_cross_entropy() {
    let code = concat!(
        "let X = [[1.0, 0.0], [0.0, 1.0]]\n",
        "let targets = [0, 1]\n",
        "let W = var([[0.0, 0.0], [0.0, 0.0]])\n",
        "let b = var([0.0, 0.0])\n",
        "for step in 0..200 {\n",
        "    let logits = X @ W + b\n",
        "    let loss = cross_entropy(logits, targets)\n",
        "    when step == 0 {\n",
        "        write(loss)\n",
        "    }\n",
        "    loss.backward()\n",
        "    sgd_step([W, b], 0.5)\n",
        "    zero_grad([W, b])\n",
        "}\n",
        "write(cross_entropy(X @ W + b, targets))\n",
        "<end>\n",
    );
    let output = run_source("entrena_ce", code);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "stdout: {:?}", stdout);
    let initial_loss = first_float(lines[0]);
    let final_loss = first_float(lines[1]);
    // Con label smoothing 0.05 por defecto el loss inicial ya no es
    // ln(2) exacto (queda un poco arriba) y el final tiene piso
    // anti-overconfidence: no persigue 0.
    assert!(
        (initial_loss - std::f64::consts::LN_2).abs() < 0.05,
        "loss inicial: {}",
        initial_loss
    );
    assert!(final_loss < 0.15, "loss final: {}", final_loss);
}

#[test]
fn adam_entrena_regresion() {
    let code = concat!(
        "let X = [[1.0], [2.0], [3.0], [4.0]]\n",
        "let Y = [[5.0], [8.0], [11.0], [14.0]]\n",
        "let w = var([[0.0]])\n",
        "let b = var(0.0)\n",
        "let opt = adam([w, b], 0.05)\n",
        "for step in 0..800 {\n",
        "    let loss = mse(X @ w + b, Y)\n",
        "    loss.backward()\n",
        "    opt.step()\n",
        "    opt.zero_grad()\n",
        "}\n",
        "write(mse(X @ w + b, Y))\n",
        "<end>\n",
    );
    let output = run_source("adam_regresion", code);
    let stdout = assert_success(&output);
    let final_loss = first_float(stdout.lines().last().unwrap_or(""));
    assert!(
        final_loss < 0.05,
        "loss final adam: {} ({:?})",
        final_loss,
        stdout
    );
}

#[test]
fn adamw_y_rmsprop_y_sgd_momentum_entrenan() {
    for (label, opt_line, final_limit) in [
        ("adamw_regresion", "let opt = adamw([w, b], 0.05)\n", 0.05),
        (
            "rmsprop_regresion",
            "let opt = rmsprop([w, b], 0.05, 0.99, 0.00000001, 0.0)\n",
            0.1,
        ),
        (
            "sgdm_regresion",
            "let opt = sgd([w, b], 0.05, 0.9, 0.0)\n",
            0.1,
        ),
    ] {
        let full = format!(
            "let X = [[1.0], [2.0], [3.0], [4.0]]\nlet Y = [[5.0], [8.0], [11.0], [14.0]]\nlet w = var([[0.0]])\nlet b = var(0.0)\n{opt_line}for step in 0..800 {{\n    let loss = mse(X @ w + b, Y)\n    loss.backward()\n    opt.step()\n    opt.zero_grad()\n}}\nwrite(mse(X @ w + b, Y))\n<end>\n"
        );
        let output = run_source(label, &full);
        let stdout = assert_success(&output);
        let final_loss = first_float(stdout.lines().last().unwrap_or(""));
        assert!(
            final_loss < final_limit,
            "{} loss final: {} ({:?})",
            label,
            final_loss,
            stdout
        );
    }
}

#[test]
fn optimizadores_nuevos_errores_claros() {
    for (label, source, needle) in [
        (
            "rmsprop_lr_cero",
            "let w = var([[0.0]])\nlet o = rmsprop([w], 0.0)\n<end>\n",
            "rmsprop: la tasa debe ser positiva",
        ),
        (
            "rmsprop_alpha_malo",
            "let w = var([[0.0]])\nlet o = rmsprop([w], 0.01, 1.5)\n<end>\n",
            "rmsprop: alpha debe cumplir",
        ),
        (
            "rmsprop_eps_cero",
            "let w = var([[0.0]])\nlet o = rmsprop([w], 0.01, 0.99, 0.0)\n<end>\n",
            "rmsprop: epsilon debe ser positivo",
        ),
        (
            "sgd_momentum_malo",
            "let w = var([[0.0]])\nlet o = sgd([w], 0.01, 1.0)\n<end>\n",
            "sgd: el momentum debe cumplir",
        ),
        (
            "adamw_aridad",
            "let w = var([[0.0]])\nlet o = adamw([w])\n<end>\n",
            "adam espera (params, lr",
        ),
        (
            "sgd_sin_vars",
            "let o = sgd([[1.0]], 0.01)\n<end>\n",
            "sgd espera una variable",
        ),
    ] {
        let output = run_source(label, source);
        assert_error_contains(&output, needle);
    }
}

#[test]
fn gather_argmax_item() {
    let code = concat!(
        "let tabla = var([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])\n",
        "let filas = gather(tabla, [2, 0])\n",
        "write(filas)\n",
        "let loss = mse(filas, [[0.0, 0.0], [0.0, 0.0]])\n",
        "loss.backward()\n",
        "write(tabla.grad)\n",
        "write([1.0, 7.0, 3.0].argmax())\n",
        "write(var(2.5).item())\n",
        "<end>\n",
    );
    let output = run_source("gather_argmax", code);
    let stdout = assert_success(&output);
    assert_eq!(
        stdout, "[[5, 6], [1, 2]]\n[[0.5, 1], [0, 0], [2.5, 3]]\n1\n2.5\n",
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn save_load_params() {
    let code = concat!(
        "collect paths\n",
        "let X = [[1.0], [2.0], [3.0], [4.0]]\n",
        "let Y = [[5.0], [8.0], [11.0], [14.0]]\n",
        "let w = var([[0.0]])\n",
        "let b = var(0.0)\n",
        "let opt = adam([w, b], 0.05)\n",
        "for step in 0..100 {\n",
        "    let loss = mse(X @ w + b, Y)\n",
        "    loss.backward()\n",
        "    opt.step()\n",
        "    opt.zero_grad()\n",
        "}\n",
        "let ruta = relative.path(__here__) + \"params.json\"\n",
        "save_params(ruta, [w, b])\n",
        "let w2 = var([[0.0]])\n",
        "let b2 = var(0.0)\n",
        "load_params(ruta, [w2, b2])\n",
        "write(mse(X @ w2 + b2, Y))\n",
        "write(mse(X @ w + b, Y))\n",
        "<end>\n",
    );
    // relative.path/__here__ los define el interprete al ejecutar el
    // archivo (run_with_source_path); collect no hace falta para __here__.
    let output = run_source("save_load", code);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "stdout: {:?}", stdout);
    let loaded_loss = first_float(lines[0]);
    let original_loss = first_float(lines[1]);
    assert!(
        (loaded_loss - original_loss).abs() < 1e-9,
        "loaded {} vs original {}",
        loaded_loss,
        original_loss
    );
    assert!(loaded_loss < 0.2, "loss cargada: {}", loaded_loss);
}

#[test]
fn clip_grad_limita_la_norma() {
    let output = run_source(
        "clip_grad",
        "let x = var(3.0)\nlet y = x * x\ny.backward()\nclip_grad([x], 1.0)\nwrite(x.grad)\n<end>\n",
    );
    let stdout = assert_success(&output);
    let grad = first_float(stdout.lines().next().unwrap_or(""));
    assert!(
        (grad - 1.0).abs() < 1e-9,
        "grad recortado: {} ({:?})",
        grad,
        stdout
    );
}

#[test]
fn adamw_aplica_weight_decay() {
    let output = run_source(
        "adamw",
        concat!(
            "let x = var(100.0)\n",
            "let y = x * 0.0\n",
            "y.backward()\n",
            "let opt = adam([x], 0.1, 0.01)\n",
            "opt.step()\n",
            "write(x)\n",
            "<end>\n",
        ),
    );
    let stdout = assert_success(&output);
    let value = first_float(stdout.lines().next().unwrap_or(""));
    assert!(
        (value - 99.9).abs() < 1e-6,
        "x tras decay: {} ({:?})",
        value,
        stdout
    );
}

#[test]
fn gradiente_matmul_batched() {
    let code = concat!(
        "let a = var([[[1.0, 2.0], [3.0, 4.0]]])\n",
        "let b = var([[1.0, 0.0], [0.0, 1.0]])\n",
        "let y = a @ b\n",
        "let loss = mse(y, [[0.0, 0.0], [0.0, 0.0]])\n",
        "loss.backward()\n",
        "write(a.grad)\n",
        "write(b.grad)\n",
        "<end>\n",
    );
    let output = run_source("grad_batched", code);
    let stdout = assert_success(&output);
    assert_eq!(
        stdout, "[[[0.5, 1], [1.5, 2]]]\n[[5, 7], [7, 10]]\n",
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn transformer_embed_diferenciable() {
    let code = concat!(
        "collect transformer\n",
        "let tabla = var([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])\n",
        "let filas = transformer.embed(tabla, [2, 0])\n",
        "write(filas)\n",
        "let loss = mse(filas, [[0.0, 0.0], [0.0, 0.0]])\n",
        "loss.backward()\n",
        "write(tabla.grad)\n",
        "<end>\n",
    );
    let output = run_source("embed_diff", code);
    let stdout = assert_success(&output);
    assert_eq!(
        stdout, "[[5, 6], [1, 2]]\n[[0.5, 1], [0, 0], [2.5, 3]]\n",
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn transformer_block_entrena() {
    let code = concat!(
        "semilla(42)\n",
        "collect transformer\n",
        "let x = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]\n",
        "let target = [[1.0, -1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0]]\n",
        "let wq = linear_var(4, 4)\n",
        "let wk = linear_var(4, 4)\n",
        "let wv = linear_var(4, 4)\n",
        "let wo = linear_var(4, 4)\n",
        "let w1 = linear_var(4, 8)\n",
        "let w2 = linear_var(8, 4)\n",
        "let opt = adam([wq, wk, wv, wo, w1, w2], 0.05)\n",
        "for step in 0..800 {\n",
        "    let y = transformer.block(x, wq, wk, wv, wo, w1, w2)\n",
        "    let loss = mse(y, target)\n",
        "    when step == 0 {\n",
        "        write(loss)\n",
        "    }\n",
        "    loss.backward()\n",
        "    opt.step()\n",
        "    opt.zero_grad()\n",
        "}\n",
        "write(mse(transformer.block(x, wq, wk, wv, wo, w1, w2), target))\n",
        "<end>\n",
    );
    let output = run_source("block_entrena", code);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "stdout: {:?}", stdout);
    let initial_loss = first_float(lines[0]);
    let final_loss = first_float(lines[1]);
    assert!(initial_loss > 0.3, "loss inicial: {}", initial_loss);
    assert!(
        final_loss < initial_loss * 0.5 && final_loss < 0.05,
        "loss final: {} (inicial {})",
        final_loss,
        initial_loss
    );
}

#[test]
fn layernorm_gradiente_suma_cero() {
    let code = concat!(
        "collect transformer\n",
        "let x = var([1.0, 2.0, 4.0])\n",
        "let y = x.layernorm(0.01)\n",
        "let s = y.sum()\n",
        "s.backward()\n",
        "write(x.grad)\n",
        "<end>\n",
    );
    let output = run_source("layernorm_grad", code);
    let stdout = assert_success(&output);
    let values = floats_in(stdout.lines().next().unwrap_or(""));
    assert_eq!(values.len(), 3, "stdout: {:?}", stdout);
    for value in &values {
        assert!(value.is_finite(), "grad no finito: {:?}", stdout);
        assert!(
            value.abs() < 1e-9,
            "grad {} demasiado grande (stdout: {:?})",
            value,
            stdout
        );
    }
}

#[test]
fn attention_causal_gradientes() {
    let code = concat!(
        "collect transformer\n",
        "let q = var([[1.0, 0.0], [0.0, 1.0]])\n",
        "let k = var([[1.0, 0.0], [0.0, 1.0]])\n",
        "let v = var([[1.0, 2.0], [3.0, 4.0]])\n",
        "let out = transformer.attention_causal(q, k, v)\n",
        "write(out)\n",
        "let loss = mse(out, [[1.0, 2.0], [0.0, 0.0]])\n",
        "loss.backward()\n",
        "write(q.grad)\n",
        "write(k.grad)\n",
        "write(v.grad)\n",
        "<end>\n",
    );
    let output = run_source("attention_causal_grad", code);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 4, "stdout: {:?}", stdout);
    assert!(lines[0].contains("[1, 2]"), "salida: {:?}", lines[0]);
    for line in &lines[1..] {
        let values = floats_in(line);
        assert_eq!(values.len(), 4, "línea: {:?}", line);
        for value in &values {
            assert!(value.is_finite(), "grad no finito: {:?}", line);
        }
        assert!(
            values.iter().any(|value| value.abs() > 1e-6),
            "grad sin valores no nulos: {:?}",
            line
        );
    }
}

#[test]
fn block_causal_entrena() {
    let code = concat!(
        "semilla(42)\n",
        "collect transformer\n",
        "let x = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]\n",
        "let target = [[1.0, -1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0]]\n",
        "let wq = linear_var(4, 4)\n",
        "let wk = linear_var(4, 4)\n",
        "let wv = linear_var(4, 4)\n",
        "let wo = linear_var(4, 4)\n",
        "let w1 = linear_var(4, 8)\n",
        "let w2 = linear_var(8, 4)\n",
        "let opt = adam([wq, wk, wv, wo, w1, w2], 0.05)\n",
        "for step in 0..800 {\n",
        "    let y = transformer.block_causal(x, wq, wk, wv, wo, w1, w2)\n",
        "    let loss = mse(y, target)\n",
        "    when step == 0 {\n",
        "        write(loss)\n",
        "    }\n",
        "    loss.backward()\n",
        "    opt.step()\n",
        "    opt.zero_grad()\n",
        "}\n",
        "write(mse(transformer.block_causal(x, wq, wk, wv, wo, w1, w2), target))\n",
        "<end>\n",
    );
    let output = run_source("block_causal_entrena", code);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "stdout: {:?}", stdout);
    let initial_loss = first_float(lines[0]);
    let final_loss = first_float(lines[1]);
    assert!(initial_loss > 0.3, "loss inicial: {}", initial_loss);
    assert!(
        final_loss < initial_loss * 0.5 && final_loss < 0.05,
        "loss final: {} (inicial {})",
        final_loss,
        initial_loss
    );
}

#[test]
fn binary_cross_entropy_puro_y_errores() {
    let output = run_source(
        "bce_pure",
        concat!(
            "let l = binary_cross_entropy([[0.0, 0.0]], [[1.0, 0.0]])\n",
            "write(l > 0.693 && l < 0.694)\n",
            "let grande = binary_cross_entropy([[-100.0]], [[1.0]])\n",
            "write(grande > 99.999 && grande < 100.001)\n",
            "write(binary_cross_entropy([0.0], [1.0]) > 0.693)\n",
            "<end>\n",
        ),
    );
    let stdout = assert_success(&output);
    assert_eq!(stdout, "true\ntrue\ntrue\n", "stdout: {:?}", stdout);

    for (source, needle) in [
        (
            "binary_cross_entropy([[0.0, 0.0]], [[1.0]])\n<end>\n",
            "formas deben coincidir",
        ),
        (
            "binary_cross_entropy([[0.0]], [[2.0]])\n<end>\n",
            "target debe estar en [0, 1]",
        ),
        (
            "binary_cross_entropy(zeros(0), zeros(0))\n<end>\n",
            "no puede estar vacío",
        ),
        (
            "let t = var([[1.0]])\nbinary_cross_entropy([[0.0]], t)\n<end>\n",
            "targets como tensor",
        ),
        (
            "binary_cross_entropy([[0.0]])\n<end>\n",
            "espera (logits, targets)",
        ),
    ] {
        let output = run_source("bce_bad", source);
        assert_error_contains(&output, needle);
    }
}

#[test]
fn binary_cross_entropy_gradiente() {
    let output = run_source(
        "bce_grad",
        concat!(
            "let x = var([[0.0, 0.0]])\n",
            "let t = [[1.0, 0.0]]\n",
            "let loss = binary_cross_entropy(x, t)\n",
            "write(loss)\n",
            "loss.backward()\n",
            "write(x.grad)\n",
            "<end>\n",
        ),
    );
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "stdout: {:?}", stdout);
    let loss = first_float(lines[0]);
    assert!(
        (loss - std::f64::consts::LN_2).abs() < 1e-9,
        "loss: {} ({:?})",
        loss,
        stdout
    );
    assert_eq!(lines[1], "[[-0.25, 0.25]]", "stdout: {:?}", stdout);
}

#[test]
fn cross_entropy_suavizado_puro_y_gradiente() {
    // Clásica (0.0 explícito): logits [0,0], target 0 -> ln(2).
    let output = run_source(
        "ce_smooth_clasica",
        concat!(
            "let l = cross_entropy([[0.0, 0.0]], [0], 0.0)\n",
            "write(l > 0.693147 && l < 0.693148)\n",
            "let d = cross_entropy([[10.0, 0.0]], [0], 0.0)\n",
            "write(d < 0.001)\n",
            "<end>\n",
        ),
    );
    let stdout = assert_success(&output);
    assert_eq!(stdout, "true\ntrue\n", "stdout: {:?}", stdout);

    // Con suavizado 0.05 (el default de 2 argumentos): el loss
    // perfecto ya no tiende a 0; queda un piso > 0.
    let output = run_source(
        "ce_smooth_default",
        concat!(
            "let d = cross_entropy([[10.0, 0.0]], [0])\n",
            "write(d > 0.05)\n",
            "let m = cross_entropy([[10.0, 0.0]], [0], 0.05)\n",
            "write(m > 0.05)\n",
            "<end>\n",
        ),
    );
    let stdout = assert_success(&output);
    assert_eq!(stdout, "true\ntrue\n", "stdout: {:?}", stdout);

    // Gradiente suavizado: en logits [0,0] con target 0 y s=0.05,
    // grad = p - y_suave = [0.5-0.975, 0.5-0.025] = [-0.475, 0.475] / 1 fila.
    let output = run_source(
        "ce_smooth_grad",
        concat!(
            "let x = var([[0.0, 0.0]])\n",
            "let loss = cross_entropy(x, [0], 0.05)\n",
            "loss.backward()\n",
            "write(x.grad)\n",
            "<end>\n",
        ),
    );
    let stdout = assert_success(&output);
    let grad_line = stdout.lines().next().unwrap_or("");
    assert!(
        grad_line.contains("-0.475") && grad_line.contains("0.475"),
        "grad suavizado: {:?}",
        stdout
    );

    for (source, needle) in [
        (
            "cross_entropy([[0.0]], [0], 1.0)\n<end>\n",
            "suavizado debe cumplir",
        ),
        (
            "cross_entropy([[0.0]], [0], -0.1)\n<end>\n",
            "suavizado debe cumplir",
        ),
        (
            "cross_entropy([[0.0]], [0], \"x\")\n<end>\n",
            "suavizado debe ser un número",
        ),
    ] {
        let output = run_source("ce_smooth_bad", source);
        assert_error_contains(&output, needle);
    }
}

#[test]
fn grad_norm_y_num_params() {
    let output = run_source(
        "grad_norm_num_params",
        concat!(
            "let w = var([[1.0, 2.0], [3.0, 4.0]])\n",
            "let b = var(2.0)\n",
            "write(num_params([w, b]))\n",
            "write(num_params([w, w]))\n",
            "write(grad_norm([w, b]))\n",
            "let loss = (w * w).sum() + b * b\n",
            "loss.backward()\n",
            "let g = grad_norm([w, b])\n",
            "write(g > 11.66 && g < 11.67)\n",
            "write(grad_norm([w, b]))\n",
            "let gw = grad_norm([w, w])\n",
            "write(gw > 10.95 && gw < 10.96)\n",
            "<end>\n",
        ),
    );
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 6, "stdout: {:?}", stdout);
    assert_eq!(&lines[..3], &["5", "4", "0"], "stdout: {:?}", stdout);
    assert_eq!(lines[3], "true", "stdout: {:?}", stdout);
    let repeated = first_float(lines[4]);
    assert!(
        (repeated - 11.661903789690601).abs() < 1e-9,
        "norm: {}",
        repeated
    );
    assert_eq!(lines[5], "true", "stdout: {:?}", stdout);

    for (source, needle) in [
        (
            "write(grad_norm(42))\n<end>\n",
            "grad_norm espera una variable var(...) o una lista de variables",
        ),
        (
            "write(num_params(zeros(2)))\n<end>\n",
            "num_params espera una variable var(...) o una lista de variables",
        ),
        ("write(grad_norm())\n<end>\n", "grad_norm espera (params)"),
    ] {
        let output = run_source("grad_norm_bad", source);
        let stderr = stderr_of(&output);
        assert!(
            !output.status.success(),
            "se esperaba error para {:?}",
            source
        );
        assert!(
            stderr.contains(needle),
            "stderr {:?} debería contener {:?}",
            stderr,
            needle
        );
    }
}

#[test]
fn transformer_multihead_diferenciable() {
    let code = concat!(
        "collect transformer\n",
        "let q = var(zeros(2, 4))\n",
        "let k = var(zeros(2, 4))\n",
        "let v = var([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])\n",
        "let out = transformer.multihead_attention(q, k, v, 2)\n",
        "write(out)\n",
        "let loss = mse(out, zeros(2, 4))\n",
        "loss.backward()\n",
        "write(v.grad)\n",
        "write(q.grad)\n",
        "write(k.grad)\n",
        "let causal = transformer.multihead_attention(q, k, v, 2, true)\n",
        "write(causal)\n",
        "<end>\n",
    );
    let output = run_source("mha_diff", code);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 5, "stdout: {:?}", stdout);
    assert_eq!(
        lines[0], "[[3, 4, 5, 6], [3, 4, 5, 6]]",
        "out: {:?}",
        stdout
    );
    assert_eq!(
        lines[1], "[[0.75, 1, 1.25, 1.5], [0.75, 1, 1.25, 1.5]]",
        "v.grad: {:?}",
        stdout
    );
    for line in &lines[2..4] {
        let values = floats_in(line);
        assert_eq!(values.len(), 8, "línea: {:?}", line);
        assert!(
            values.iter().all(|v| v.is_finite()),
            "grad no finito: {:?}",
            line
        );
    }
    assert_eq!(
        lines[4], "[[1, 2, 3, 4], [3, 4, 5, 6]]",
        "causal: {:?}",
        stdout
    );

    let second = concat!(
        "collect transformer\n",
        "let q = var([[1.0, 0.0], [0.0, 1.0]])\n",
        "let k = var([[1.0, 0.0], [0.0, 1.0]])\n",
        "let v = var([[1.0, 2.0], [3.0, 4.0]])\n",
        "let out = transformer.multihead_attention(q, k, v, 2)\n",
        "let loss = mse(out, [[1.0, 2.0], [0.0, 0.0]])\n",
        "loss.backward()\n",
        "write(q.grad)\n",
        "write(k.grad)\n",
        "write(v.grad)\n",
        "<end>\n",
    );
    let output = run_source("mha_diff_nonzero", second);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 3, "stdout: {:?}", stdout);
    for line in &lines {
        let values = floats_in(line);
        assert_eq!(values.len(), 4, "línea: {:?}", line);
        assert!(
            values.iter().all(|v| v.is_finite()),
            "grad no finito: {:?}",
            line
        );
        assert!(
            values.iter().any(|v| v.abs() > 1e-6),
            "grad sin valores no nulos: {:?}",
            line
        );
    }
}

#[test]
fn block_multihead_entrena() {
    let code = concat!(
        "semilla(42)\n",
        "collect transformer\n",
        "let x = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]\n",
        "let target = [[1.0, -1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0]]\n",
        "let wq = linear_var(4, 4)\n",
        "let wk = linear_var(4, 4)\n",
        "let wv = linear_var(4, 4)\n",
        "let wo = linear_var(4, 4)\n",
        "let w1 = linear_var(4, 8)\n",
        "let w2 = linear_var(8, 4)\n",
        "let opt = adam([wq, wk, wv, wo, w1, w2], 0.05)\n",
        "for step in 0..800 {\n",
        "    let y = transformer.block_multihead(x, wq, wk, wv, wo, w1, w2, 2)\n",
        "    let loss = mse(y, target)\n",
        "    when step == 0 {\n",
        "        write(loss)\n",
        "    }\n",
        "    loss.backward()\n",
        "    opt.step()\n",
        "    opt.zero_grad()\n",
        "}\n",
        "write(mse(transformer.block_multihead(x, wq, wk, wv, wo, w1, w2, 2), target))\n",
        "<end>\n",
    );
    let output = run_source("block_multihead_entrena", code);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "stdout: {:?}", stdout);
    let initial_loss = first_float(lines[0]);
    let final_loss = first_float(lines[1]);
    assert!(initial_loss > 0.3, "loss inicial: {}", initial_loss);
    assert!(
        final_loss < initial_loss * 0.5 && final_loss < 0.05,
        "loss final: {} (inicial {})",
        final_loss,
        initial_loss
    );
}
