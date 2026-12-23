//! Tests de integración de la librería `optimizers`: poda, EMA,
//! cuantización int8, precisión f32 y conteo de parámetros.
//!
//! Ejecutan el binario como caja negra en una carpeta temporal única.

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
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "tensorlang_optimizers_{}_{}_{}_{}",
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
fn prune_y_conteo() {
    let dir = unique_dir("prune");
    let code = r#"collect optimizers
let w = var([[0.001, 2.0], [0.0, -0.005]])
write(optimizers.count_params([w]))
let r = optimizers.prune([w], 0.01)
write(r.podados)
write(r.total)
write(w)
write(optimizers.resumen([w]).ceros)
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert!(
        stdout.contains("\n3\n4\n"),
        "stdout debería mostrar podados=3 total=4: {:?}",
        stdout
    );
    assert!(stdout.contains("3\nok\n"), "ceros tras podar: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ema_aplica_y_restaura() {
    let dir = unique_dir("ema");
    // Un paso de SGD sobre el mismo handle (como en entrenar de
    // verdad): en w = 0 el gradiente de (w-2)^2 vale -4, así que con
    // lr 1, w = 4.0. El EMA con factor 0.5 promedia 0.5*0 + 0.5*4 = 2.
    let code = r#"collect optimizers
let w = var([[0.0]])
let ema = optimizers.ema_crear([w], 0.5)
let loss = (w - 2.0) * (w - 2.0)
loss.backward()
sgd_step([w], 1.0)
zero_grad([w])
write(w)
write(optimizers.ema_update(ema).paso)
optimizers.ema_apply(ema)
write(w)
optimizers.ema_restore(ema)
write(w)
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert!(stdout.contains("[[4]]"), "SGD llevo w a 4: {:?}", stdout);
    assert!(stdout.contains("\n1\n"), "paso 1: {:?}", stdout);
    assert!(
        stdout.contains("[[2]]"),
        "EMA aplicado 0.5*0+0.5*4=2: {:?}",
        stdout
    );
    assert!(stdout.contains("[[0]]"), "restaurado a 0: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cuantizar_y_tamano() {
    let dir = unique_dir("cuantizar");
    let code = r#"collect optimizers
let t = [[0.0, 1.27], [-2.54, 0.635]]
let p = optimizers.cuantizar(t)
write(p.n)
write(p.scale > 0.019 && p.scale < 0.021)
write(p.error_max < 0.000001)
let r = optimizers.desquantizar(p, t.shape)
write(r.shape)
write(optimizers.tamano_bytes(t, "f32"))
write(optimizers.tamano_bytes(t, "int8"))
write(optimizers.resumen(t).bytes_f64)
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert!(stdout.contains("\n4\n"), "n=4: {:?}", stdout);
    assert!(stdout.contains("true\n"), "scale/error: {:?}", stdout);
    assert!(
        stdout.contains("[2, 2]"),
        "shape reconstruida: {:?}",
        stdout
    );
    assert!(stdout.contains("\n16\n"), "f32 4x4=16: {:?}", stdout);
    assert!(stdout.contains("\n4\n"), "int8 4x1=4: {:?}", stdout);
    assert!(stdout.contains("\n32\n"), "f64 4x8=32: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sin_collect_falla_y_errores_claros() {
    let dir = unique_dir("sincollect");
    let code = "write(optimizers.prune([var([[1.0]])], 0.1))\n";
    let output = run_program(&dir, code);
    assert!(!output.status.success(), "sin collect debe fallar");
    let _ = fs::remove_dir_all(&dir);

    let dir2 = unique_dir("errores");
    let code2 = r#"collect optimizers
write(optimizers.prune("x", 0.1))
"#;
    let output2 = run_program(&dir2, code2);
    assert_error_contains(&output2, "optimizers.prune");
    let _ = fs::remove_dir_all(&dir2);

    let dir3 = unique_dir("errores2");
    let code3 = r#"collect optimizers
let w = var([[1.0]])
write(optimizers.ema_crear([w], 1.0))
"#;
    let output3 = run_program(&dir3, code3);
    assert_error_contains(&output3, "ema_crear");
    let _ = fs::remove_dir_all(&dir3);
}

#[test]
fn dropout_diferenciable() {
    let dir = unique_dir("dropout");
    let code = r#"collect optimizers
let x = var([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
let y = optimizers.dropout(x, 0.5)
let loss = y.sum()
loss.backward()
write(x.grad)
write("suma:", y.sum().item() > 0.0)
let z = optimizers.dropout([[2.0]], 0.0)
write(z)
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    // p=0.5: cada gradiente es 0 o 2 (la máscara invertida); nunca
    // otro valor, y al menos el forward no es todo ceros. Con 32
    // elementos, que se descarte todo tiene probabilidad 2^-32
    // (antes con 4 elementos era 1/16 y el test era flaky).
    assert!(stdout.contains("true"), "forward no nulo: {:?}", stdout);
    assert!(stdout.contains("[[2]]"), "p=0 identidad: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);

    let dir2 = unique_dir("dropout_err");
    let code2 = "collect optimizers\nlet y = optimizers.dropout([[1.0]], 1.0)\n";
    let output2 = run_program(&dir2, code2);
    assert_error_contains(&output2, "dropout: p debe cumplir");
    let _ = fs::remove_dir_all(&dir2);
}

#[test]
fn guardia_corta_y_restaura_el_mejor() {
    let dir = unique_dir("guardia");
    // Los pesos se mueven por el camino real (opt.step sobre el mismo
    // handle, como en entrenar): loss = w.sum() empuja w hacia abajo.
    // val: 3.0 (mejora) -> 2.0 (mejora, snapshot) -> 2.5 (sin=1) ->
    // 2.6 (sin=2 = paciencia -> parar). Al restaurar, w vuelve al
    // snapshot del mejor val.
    let code = r#"collect optimizers
let w = var([[0.0]])
let g = optimizers.guardia([w], 2)
let opt = adam([w], 0.1, 0.0)
optimizers.actualizar(g, 3.0)
let l1 = w.sum()
l1.backward()
opt.step()
opt.zero_grad()
let w_bueno = w.item()
optimizers.actualizar(g, 2.0)
let l2 = w.sum()
l2.backward()
opt.step()
opt.zero_grad()
let st3 = optimizers.actualizar(g, 2.5)
write(st3.parar)
let st4 = optimizers.actualizar(g, 2.6)
write(st4.parar)
write(optimizers.parar(g))
optimizers.restaurar_mejor(g)
write(w.item() == w_bueno)
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert_eq!(
        stdout, "false\ntrue\ntrue\ntrue\nok\n",
        "stdout: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn archivo_int8_roundtrip_y_errores() {
    let dir = unique_dir("int8file");
    let code = r#"collect optimizers
collect paths
let w = var([[0.0, 1.27], [-2.54, 0.635]])
let b = var([3.0])
let ruta = relative.path(__here__) + "modelo.tli"
write(optimizers.guardar_int8(ruta, [w, b]))
let meta = paths.metadata(ruta)
write(meta.tamano > 0)
let w2 = var(zeros(2, 2))
let b2 = var(zeros(1))
write(optimizers.cargar_int8(ruta, [w2, b2]))
write(w2)
write(b2)
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert!(stdout.contains("true"), "guardar/cargar: {:?}", stdout);
    assert!(
        stdout.contains("-2.54") && stdout.contains("1.28"),
        "valor reconstruido: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&dir);

    // Cantidad equivocada de variables.
    let dir2 = unique_dir("int8file_err");
    let code2 = r#"collect optimizers
collect paths
let w = var([[1.0, 2.0], [3.0, 4.0]])
let ruta = relative.path(__here__) + "m.tli"
optimizers.guardar_int8(ruta, [w])
let w2 = var([[0.0, 0.0], [0.0, 0.0]])
let b2 = var([0.0])
optimizers.cargar_int8(ruta, [w2, b2])
"#;
    let output2 = run_program(&dir2, code2);
    assert_error_contains(&output2, "el archivo tiene 1 tensors");
    let _ = fs::remove_dir_all(&dir2);

    // Forma equivocada.
    let dir3 = unique_dir("int8file_shape");
    let code3 = r#"collect optimizers
collect paths
let w = var([[1.0, 2.0], [3.0, 4.0]])
let ruta = relative.path(__here__) + "s.tli"
optimizers.guardar_int8(ruta, [w])
let w2 = var([0.0, 0.0, 0.0, 0.0])
optimizers.cargar_int8(ruta, [w2])
"#;
    let output3 = run_program(&dir3, code3);
    assert_error_contains(&output3, "forma [2, 2] no coincide");
    let _ = fs::remove_dir_all(&dir3);
}

#[test]
fn ejemplo_entrena_y_pesa_menos() {
    let dir = unique_dir("ejemplo");
    let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/optimizers.tlang");
    let source = fs::read_to_string(&example).expect("leer examples/optimizers.tlang");
    let output = run_program(&dir, &source);
    let stdout = assert_success(&output);
    assert!(stdout.contains("ok\n"), "ejemplo completo: {:?}", stdout);
    assert!(
        stdout.contains("int8:"),
        "cuantización reportada: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&dir);
}
