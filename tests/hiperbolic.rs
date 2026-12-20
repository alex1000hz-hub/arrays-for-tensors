//! Tests de integración de la librería `hiperbolic`: disco de Poincaré,
//! semiplano, Klein, hiperboloide, geodésicas, paralelismo, defectos e
//! isometrías.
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
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "tensorlang_hiperbolic_{}_{}_{}_{}",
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
fn disco_distancia_y_geodesicas() {
    let dir = unique_dir("disco");
    let code = r#"collect hiperbolic
let d = hiperbolic.distancia_disco([0, 0], [0.5, 0])
write(d > 1.09 && d < 1.10)
let m = hiperbolic.punto_medio_disco([0, 0], [0.5, 0])
assert(m[1] > -0.001 && m[1] < 0.001)
assert(m[0] > 0.26 && m[0] < 0.28)
let g = hiperbolic.geodesica([-0.5, 0], [0.5, 0])
write(g.forma)
let ex = hiperbolic.extremos(g)
write(ex.e1, ex.e2)
let arco = hiperbolic.geodesica([0.5, 0], [0, 0.5])
write(arco.forma)
let ex2 = hiperbolic.extremos(arco)
assert(ex2.e1[0] * ex2.e1[0] + ex2.e1[1] * ex2.e1[1] > 0.999)
assert(ex2.e1[0] * ex2.e1[0] + ex2.e1[1] * ex2.e1[1] < 1.001)
assert(ex2.e2[0] * ex2.e2[0] + ex2.e2[1] * ex2.e2[1] > 0.999)
assert(ex2.e2[0] * ex2.e2[0] + ex2.e2[1] * ex2.e2[1] < 1.001)
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert_eq!(
        stdout, "true\ndiametro\n[1, 0] [-1, 0]\narco\nok\n",
        "stdout: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn triangulo_defecto_area_y_paralelismo() {
    let dir = unique_dir("triangulo");
    let code = r#"collect hiperbolic
let a = hiperbolic.angulos_triangulo([0, 0], [0.5, 0], [0, 0.5])
assert(a.suma > 145.0 && a.suma < 160.0)
assert(a.defecto > 0.0)
let area = hiperbolic.area_triangulo([0, 0], [0.5, 0], [0, 0.5])
assert(area > 0.45 && area < 0.52)
assert(area > a.defecto * 0.017 - 0.01 && area < a.defecto * 0.0175 + 0.01)
assert(hiperbolic.angulo_paralelismo(0) > 89.9 && hiperbolic.angulo_paralelismo(0) < 90.1)
assert(hiperbolic.angulo_paralelismo(1) > 40.0 && hiperbolic.angulo_paralelismo(1) < 41.0)
let poly = hiperbolic.area_poligono([0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5])
assert(poly > 0.7)
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert_eq!(stdout, "ok\n", "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn paralelas_asintoticas_y_ultraparalela() {
    let dir = unique_dir("paralelas");
    let code = r#"collect hiperbolic
let g = hiperbolic.geodesica([-0.5, 0], [0.5, 0])
let p = [0, 0.5]
let par = hiperbolic.paralelas_asintoticas(p, g)
write(par.hacia_e1.hasta)
write(par.hacia_e2.hasta)
let u = hiperbolic.ultraparalela(p, g)
let ex = hiperbolic.extremos(u)
assert(ex.e1[0] > -0.01 && ex.e1[0] < 0.01)
assert(ex.e2[0] > -0.01 && ex.e2[0] < 0.01)
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert_eq!(stdout, "[1, 0]\n[-1, 0]\nok\n", "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn conversiones_e_isometrias() {
    let dir = unique_dir("conversiones");
    let code = r#"collect hiperbolic
let p = [0.3, -0.2]
let w = hiperbolic.disco_a_semiplano(p)
assert(w[1] > 0.0)
let back = hiperbolic.semiplano_a_disco(w)
assert(back[0] > 0.29 && back[0] < 0.31)
assert(back[1] > -0.21 && back[1] < -0.19)
let q = [0.5, 0.1]
let d1 = hiperbolic.distancia_disco(p, q)
let wq = hiperbolic.disco_a_semiplano(q)
let d2 = hiperbolic.distancia_semiplano(w, wq)
assert(d1 > d2 - 0.001 && d1 < d2 + 0.001)
let hp = hiperbolic.disco_a_hiperboloide(p)
assert(hp[2] > 1.0)
let p2 = hiperbolic.hiperboloide_a_disco(hp)
assert(p2[0] > 0.29 && p2[0] < 0.31)
let hq = hiperbolic.disco_a_hiperboloide(q)
let d3 = hiperbolic.distancia_hiperboloide(hp, hq)
assert(d3 > d1 - 0.001 && d3 < d1 + 0.001)
let dk = hiperbolic.distancia_klein(hiperbolic.disco_a_klein(p), hiperbolic.disco_a_klein(q))
assert(dk > d1 - 0.001 && dk < d1 + 0.001)
let movido = hiperbolic.isometria_disco([0.4, -0.1], 30, p)
let movido_q = hiperbolic.isometria_disco([0.4, -0.1], 30, q)
let dmovida = hiperbolic.distancia_disco(movido, movido_q)
assert(dmovida > d1 - 0.001 && dmovida < d1 + 0.001)
let vuelta = hiperbolic.isometria_disco_inversa([0.4, -0.1], 30, movido)
assert(vuelta[0] > 0.29 && vuelta[0] < 0.31)
assert(vuelta[1] > -0.21 && vuelta[1] < -0.19)
write(hiperbolic.trasladar_semiplano([0, 1], 2))
write(hiperbolic.escalar_semiplano([1, 2], 3))
let t3 = hiperbolic.invertir_semiplano([0, 2])
assert(t3[1] > 0.49 && t3[1] < 0.51)
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert_eq!(stdout, "[2, 1]\n[3, 6]\nok\n", "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn trigonometria_y_triangulos() {
    let dir = unique_dir("trigonometria");
    let code = r#"collect hiperbolic
assert(hiperbolic.cosh(0) == 1.0)
assert(hiperbolic.sinh(0) == 0.0)
assert(hiperbolic.tanh(0) == 0.0)
let t = hiperbolic.triangulo_lados(1, 1, 1)
assert(t.defecto > 0.0)
assert(t.angulos[0] > 40.0 && t.angulos[0] < 55.0)
assert(t.angulos[0] == t.angulos[1])
let u = hiperbolic.triangulo_angulos(50, 50, 50)
assert(u.lados[0] > 0.5 && u.lados[0] < 1.5)
assert(u.defecto == 30.0)
assert(u.area > 0.52 && u.area < 0.53)
write(t.angulos[0] > 40.0)
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert_eq!(stdout, "true\nok\n", "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn errores_de_hiperbolic() {
    let dir = unique_dir("errores");
    let cases: &[(&str, &[&str])] = &[
        (
            "collect hiperbolic\nwrite(hiperbolic.distancia_disco([1, 0], [0, 0]))",
            &["está fuera del disco de Poincaré"],
        ),
        (
            "collect hiperbolic\nwrite(hiperbolic.distancia_semiplano([0, 0], [0, 1]))",
            &["debe ser mayor que cero"],
        ),
        (
            "collect hiperbolic\nwrite(hiperbolic.acosh(0.5))",
            &["debe ser mayor o igual que 1"],
        ),
        (
            "collect hiperbolic\nwrite(hiperbolic.atanh(1))",
            &["debe estar entre -1 y 1"],
        ),
        (
            "collect hiperbolic\nlet t = hiperbolic.triangulo_lados(1, 1, 5)",
            &["no forman un triangulo"],
        ),
        (
            "collect hiperbolic\nlet t = hiperbolic.triangulo_angulos(70, 70, 70)",
            &["debe ser menor que 180"],
        ),
        (
            "collect hiperbolic\nlet g = hiperbolic.geodesica([0, 0], [0, 0])",
            &["deben ser distintos"],
        ),
        (
            "collect hiperbolic\nlet m = hiperbolic.punto_en_geodesica([0, 0], [0.5, 0], 2)",
            &["t debe estar entre 0 y 1"],
        ),
        (
            "collect hiperbolic\nwrite(hiperbolic.distancia_hiperboloide([0, 0, 2], [0, 0, 1]))",
            &["no está en el hiperboloide"],
        ),
        (
            "collect hiperbolic\nlet e = hiperbolic.extremos(5)",
            &["espera una geodésica"],
        ),
        (
            "collect hiperbolic\nlet x = hiperbolic.noexiste()",
            &["no tiene 'noexiste'"],
        ),
    ];

    for (code, needles) in cases {
        let output = run_program(&dir, code);
        for needle in *needles {
            assert_error_contains(&output, needle);
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn geodesica_falsificada_falla_sin_crash() {
    // Una geodésica armada a mano sin ortogonalidad al borde debe dar
    // error limpio, no NaN/panic al calcular extremos.
    let dir = unique_dir("falsificada");
    let code = "collect hiperbolic\nmodel {\n    tipo := \"geodesica\"\n    forma := \"arco\"\n    centro := [0, 0]\n    radio := 0\n}\nwrite(hiperbolic.extremos(model))";
    let output = run_program(&dir, code);
    assert_error_contains(&output, "geodésica inválida");
    let _ = fs::remove_dir_all(&dir);
}
