//! Tests de las mejoras de optimizadores: Lion, guardar/cargar estado
//! del optimizador (reanudar), `clip_grad_value`, cuantización por
//! canal y poda por porcentaje.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn unique_dir(label: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "tensorlang_optmej_{}_{}_{}_{}",
        label,
        std::process::id(),
        nanos,
        n
    ))
}

fn ensure_end(source: &str) -> String {
    if source.trim_end().ends_with("<end>") {
        source.to_string()
    } else {
        format!("{}\n<end>\n", source.trim_end())
    }
}

fn run_program(dir: &Path, source: &str) -> Output {
    fs::create_dir_all(dir).expect("crear carpeta temporal");
    let path = dir.join("prog.tlang");
    fs::write(&path, ensure_end(source)).expect("escribir programa temporal");
    Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg(&path)
        .current_dir(dir)
        .stdin(Stdio::null())
        .output()
        .expect("ejecutar el binario tensorlang")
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
fn lion_aprende() {
    let dir = unique_dir("lion");
    let stdout = assert_success(&run_program(
        &dir,
        r#"let X = [[1.0], [2.0], [3.0], [4.0]]
let Y = [[5.0], [8.0], [11.0], [14.0]]
let w = var([[0.0]])
let b = var(0.0)
let opt = lion([w, b], 0.1)
for step in 0..300 {
    let loss = mse(X @ w + b, Y)
    loss.backward()
    opt.step()
    opt.zero_grad()
}
assert(mse(X @ w + b, Y).item() < 0.5, "lion no aprendio la recta")
write("lion ok")
"#,
    ));
    assert!(stdout.contains("lion ok"), "stdout: {:?}", stdout);
}

#[test]
fn estado_del_optimizador_reanuda_identico() {
    let dir = unique_dir("estado");
    let stdout = assert_success(&run_program(
        &dir,
        r#"let X = [[1.0], [2.0], [3.0]]
let Y = [[2.0], [4.0], [6.0]]
let w = var([[0.5]])
let opt = adam([w], 0.05)
for step in 0..10 {
    let loss = mse(X @ w, Y)
    loss.backward()
    opt.step()
    opt.zero_grad()
}
opt.guardar_estado("estado_opt.txt")
save_params("pesos.json", [w])
for step in 0..10 {
    let loss = mse(X @ w, Y)
    loss.backward()
    opt.step()
    opt.zero_grad()
}
let w2 = var([[0.0]])
let opt2 = adam([w2], 0.05)
load_params("pesos.json", [w2])
opt2.cargar_estado("estado_opt.txt")
for step in 0..10 {
    let loss = mse(X @ w2, Y)
    loss.backward()
    opt2.step()
    opt2.zero_grad()
}
assert((w - w2).detach().abs().max() < 0.000000001, "reanudar no dio lo mismo")
write("reanuda ok")
"#,
    ));
    assert!(stdout.contains("reanuda ok"), "stdout: {:?}", stdout);
}

#[test]
fn cargar_estado_de_otro_optimizador_es_error() {
    let dir = unique_dir("estado_kind");
    let output = run_program(
        &dir,
        "let w = var([[1.0]])\nlet opt = adam([w], 0.05)\nopt.guardar_estado(\"e.txt\")\nlet opt2 = lion([w], 0.05)\nopt2.cargar_estado(\"e.txt\")\n",
    );
    assert_error_contains(&output, "cargar_estado");
}

#[test]
fn clip_grad_value_recorta_por_valor() {
    let dir = unique_dir("clipval");
    let stdout = assert_success(&run_program(
        &dir,
        r#"let w = var([[0.0]])
let loss = w * 100.0
loss.backward()
clip_grad_value([w], 1.5)
write(w.grad)
assert(w.grad.item() == 1.5, "clip por valor no recorto")
write("clip ok")
"#,
    ));
    assert!(stdout.contains("clip ok"), "stdout: {:?}", stdout);
}

#[test]
fn cuantizar_canal_error_menor_que_tensor() {
    let dir = unique_dir("canal");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect optimizers
let t = [[100.0, 99.0, 101.0], [1.0, 0.9, 1.1], [0.5, 0.4, 0.6]]
let pt = optimizers.cuantizar(t)
let pc = optimizers.cuantizar(t, "canal")
let rt = optimizers.desquantizar(pc)
assert(rt.shape == [3, 3], "la forma del canal se perdio")
let rl = optimizers.desquantizar(pt, [3, 3])
assert(rl.shape == [3, 3], "la forma clasica se perdio")
write((rl - t).abs().mean())
write((rt - t).abs().mean())
write("canal ok")
"#,
    ));
    let nums: Vec<f64> = stdout
        .split_whitespace()
        .filter_map(|w| w.parse::<f64>().ok())
        .collect();
    assert!(nums.len() >= 2, "stdout: {:?}", stdout);
    let (mean_tensor, mean_canal) = (nums[0], nums[1]);
    assert!(
        mean_canal < mean_tensor * 0.6,
        "canal no mejoro el error medio: tensor {} vs canal {}",
        mean_tensor,
        mean_canal
    );
    assert!(stdout.contains("canal ok"), "stdout: {:?}", stdout);
}

#[test]
fn poda_porcentual_poda_el_mas_chico() {
    let dir = unique_dir("podapct");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect optimizers
let t = [[0.1, 1.0], [2.0, 3.0]]
let podada = optimizers.poda_porcentual(t, 0.25)
write(podada)
let w = var([[0.1, 1.0], [2.0, 3.0]])
let r = optimizers.poda_porcentual(w, 0.5)
write(r.podados, r.total, r.fraccion_podada)
assert(r.podados == 2 && r.total == 4, "poda porcentual conto mal")
write("poda ok")
"#,
    ));
    assert!(stdout.contains("[[0, 1], [2, 3]]"), "stdout: {:?}", stdout);
    assert!(stdout.contains("poda ok"), "stdout: {:?}", stdout);
}
