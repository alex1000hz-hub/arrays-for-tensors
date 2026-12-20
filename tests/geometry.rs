//! Tests de integración de la librería `geometry`: vectores 1D/2D/3D,
//! figuras, transformaciones y cuaterniones.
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
        "tensorlang_geometry_{}_{}_{}_{}",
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
fn vectores_1d_2d_3d() {
    let dir = unique_dir("vectores");
    let code = r#"collect geometry
write(geometry.distancia([0, 0], [3, 4]))
write(geometry.norma([2, 3, 6]))
write(geometry.producto_punto([1, 2, 3], [4, 5, 6]))
write(geometry.suma([1, 2], [10, 20]))
write(geometry.resta([10, 20], [1, 2]))
write(geometry.escala([1, -2, 3], 2))
write(geometry.normalizar([3, 4]))
write(geometry.punto_medio([0, 0], [4, 6]))
write(geometry.angulo_entre([1, 0], [0, 1]))
write(geometry.distancia([7], [2]))
write(geometry.grados_a_radianes(180))
write(geometry.radianes_a_grados(3.141592653589793))
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    let expected = concat!(
        "5\n",
        "7\n",
        "32\n",
        "[11, 22]\n",
        "[9, 18]\n",
        "[2, -4, 6]\n",
        "[0.6, 0.8]\n",
        "[2, 3]\n",
        "90\n",
        "5\n",
        "3.141592653589793\n",
        "180\n",
    );
    assert_eq!(stdout, expected, "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn figuras_2d_y_transformaciones() {
    let dir = unique_dir("figuras2d");
    let code = r#"collect geometry
let c = geometry.circulo(0, 0, 1)
write(c.area)
write(c.perimetro)
let t = geometry.triangulo([0, 0], [3, 0], [0, 4])
write(t.area, t.perimetro)
write(t.centro)
write(geometry.dentro_triangulo([1, 1], t))
write(geometry.dentro_triangulo([3, 3], t))
let r = geometry.rectangulo(1, 1, 4, 3)
write(r.area, r.perimetro, r.centro)
write(geometry.dentro_rectangulo([2, 2], r))
write(geometry.dentro_rectangulo([9, 9], r))
write(geometry.se_cruzan(r, geometry.rectangulo(4, 3, 2, 2)))
write(geometry.se_cruzan(r, geometry.rectangulo(10, 10, 1, 1)))
write(geometry.dentro_circulo([3, 4], geometry.circulo(0, 0, 6)))
write(geometry.dentro_circulo([3, 4], geometry.circulo(0, 0, 4)))
let movido = geometry.trasladar(c, [10, 20])
write(movido.centro, movido.area)
let grande = geometry.escala(c, 2)
write(grande.radio, grande.area)
let seg = geometry.segmento([1, 2], [4, 6])
write(seg.longitud)
let g = geometry.rotar([1, 0], 90)
assert(g[0] > -0.001 && g[0] < 0.001)
assert(g[1] > 0.999 && g[1] < 1.001)
let g2 = geometry.rotar([2, 1], 90, [1, 1])
assert(g2[0] > 0.999 && g2[0] < 1.001)
assert(g2[1] > 1.999 && g2[1] < 2.001)
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    let expected = concat!(
        "3.141592653589793\n",
        "6.283185307179586\n",
        "6 12\n",
        "[1, 1.3333333333333333]\n",
        "true\n",
        "false\n",
        "12 14 [3, 2.5]\n",
        "true\n",
        "false\n",
        "true\n",
        "false\n",
        "true\n",
        "false\n",
        "[10, 20] 3.141592653589793\n",
        "2 12.566370614359172\n",
        "5\n",
        "ok\n",
    );
    assert_eq!(stdout, expected, "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn intervalo_1d() {
    let dir = unique_dir("intervalo");
    let code = r#"collect geometry
let i = geometry.intervalo(5, 1)
write(i.desde, i.hasta, i.longitud)
write(geometry.dentro_intervalo(3, i))
write(geometry.dentro_intervalo(9, i))
let s = geometry.interseccion(i, geometry.intervalo(3, 8))
write(s.desde, s.hasta, s.longitud, s.vacio)
let n = geometry.interseccion(i, geometry.intervalo(10, 12))
write(n.vacio, n.longitud)
let m = geometry.trasladar(i, [10])
write(m.desde, m.hasta)
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert_eq!(
        stdout, "1 5 4\ntrue\nfalse\n3 5 2 false\ntrue 0\n11 15\n",
        "stdout: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn figuras_3d() {
    let dir = unique_dir("figuras3d");
    let code = r#"collect geometry
let e = geometry.esfera(0, 0, 0, 3)
write(e.radio, e.diametro)
assert(e.volumen > 113.09 && e.volumen < 113.10)
assert(e.area > 113.09 && e.area < 113.10)
write(geometry.dentro_esfera([1, 2, 2], e))
write(geometry.dentro_esfera([4, 0, 0], e))
let c = geometry.caja(0, 0, 0, 2, 3, 4)
write(c.volumen, c.area, c.centro)
write(geometry.dentro_caja([1, 1, 1], c))
write(geometry.dentro_caja([3, 1, 1], c))
write(geometry.se_cruzan(c, geometry.caja(1, 1, 1, 5, 5, 5)))
write(geometry.se_cruzan(c, geometry.caja(9, 9, 9, 1, 1, 1)))
let movida = geometry.trasladar(e, [10, 0, 0])
write(movida.centro)
write(geometry.distancia([0, 0, 0], [2, 3, 6]))
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    let expected = concat!(
        "3 6\n",
        "true\n",
        "false\n",
        "24 52 [1, 1.5, 2]\n",
        "true\n",
        "false\n",
        "true\n",
        "false\n",
        "[10, 0, 0]\n",
        "7\n",
    );
    assert_eq!(stdout, expected, "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cuaterniones() {
    let dir = unique_dir("cuaterniones");
    let code = r#"collect geometry
let qz = geometry.desde_eje_angulo([0, 0, 1], 90)
assert(geometry.q_norma(qz) > 0.999 && geometry.q_norma(qz) < 1.001)
let r = geometry.girar([1, 0, 0], qz)
assert(r[0] > -0.001 && r[0] < 0.001)
assert(r[1] > 0.999 && r[1] < 1.001)
assert(r[2] > -0.001 && r[2] < 0.001)
let r2 = geometry.girar_eje([1, 0, 0], [0, 0, 5], 90)
assert(r2[1] > 0.999 && r2[1] < 1.001)
let qa = geometry.desde_eje_angulo([0, 0, 1], 45)
let qb = geometry.q_multiplicar(qa, qa)
let ea = geometry.a_eje_angulo(qb)
assert(ea.angulo > 89.9 && ea.angulo < 90.1)
assert(ea.eje[2] > 0.999)
let qe = geometry.desde_euler(10, 20, 30)
let eu = geometry.a_euler(qe)
assert(eu.x > 9.9 && eu.x < 10.1)
assert(eu.y > 19.9 && eu.y < 20.1)
assert(eu.z > 29.9 && eu.z < 30.1)
let ident = geometry.cuaternion(1, 0, 0, 0)
let m = geometry.slerp(ident, geometry.desde_eje_angulo([0, 0, 1], 180), 0.5)
let rm = geometry.girar([1, 0, 0], m)
assert(rm[1] > 0.999 && rm[1] < 1.001)
let prod = geometry.q_multiplicar(qz, geometry.q_inverso(qz))
assert(prod[0] > 0.999)
assert(prod[1] > -0.001 && prod[1] < 0.001)
write(geometry.q_norma([2, 0, 0, 0]))
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert_eq!(stdout, "2\nok\n", "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn errores_de_geometry() {
    let dir = unique_dir("errores");
    let cases: &[(&str, &[&str])] = &[
        (
            "collect geometry\nwrite(geometry.suma([1, 2], [1, 2, 3]))",
            &["deben tener la misma dimensión (2 y 3)"],
        ),
        (
            "collect geometry\nwrite(geometry.distancia(1, [1, 2]))",
            &["debe ser una lista de números"],
        ),
        (
            "collect geometry\nlet c = geometry.circulo(0, 0, 0)",
            &["el radio debe ser mayor que cero (se obtuvo 0)"],
        ),
        (
            "collect geometry\nlet v = geometry.normalizar([0, 0])",
            &["el vector cero no tiene dirección"],
        ),
        (
            "collect geometry\nwrite(geometry.angulo_entre([0, 0], [1, 1]))",
            &["no está definido"],
        ),
        (
            "collect geometry\nlet r = geometry.rectangulo(0, 0, 1, 1)\nwrite(geometry.dentro_circulo([0, 0], r))",
            &["espera una figura de tipo 'circulo'"],
        ),
        (
            "collect geometry\nlet a = geometry.circulo(0, 0, 1)\nlet b = geometry.circulo(5, 5, 1)\nwrite(geometry.se_cruzan(a, b))",
            &["espera dos rectangulos o dos cajas"],
        ),
        (
            "collect geometry\nlet c = geometry.circulo(0, 0, 1)\nlet m = geometry.trasladar(c, [1, 2, 3])",
            &["pero el desplazamiento tiene 3 componente(s)"],
        ),
        (
            "collect geometry\nlet c = geometry.circulo(0, 0, 1)\nlet g = geometry.escala(c, 0)",
            &["debe ser mayor que cero"],
        ),
        (
            "collect geometry\nlet r = geometry.girar([1, 0], [1, 0, 0, 0])",
            &["debe tener 3 componente(s)"],
        ),
        (
            "collect geometry\nlet q = geometry.desde_eje_angulo([0, 0, 0], 90)",
            &["el eje es el vector cero"],
        ),
        (
            "collect geometry\nlet m = geometry.slerp([1, 0, 0, 0], [1, 0, 0, 0], 2)",
            &["t debe estar entre 0 y 1"],
        ),
        (
            "collect geometry\nlet q = geometry.q_inverso([0, 0, 0, 0])",
            &["no tiene inverso"],
        ),
        (
            "collect geometry\nlet q = geometry.noexiste()",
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
fn figuras_falsificadas_fallan_sin_crash() {
    // Un Model armado a mano con campos de otra dimension debe dar un
    // error limpio, nunca un panic por indice fuera de rango.
    let dir = unique_dir("falsificadas");
    let cases: &[(&str, &[&str])] = &[
        (
            "collect geometry\nmodel {\n    tipo := \"rectangulo\"\n    esquina := [1]\n    ancho := 2\n    alto := 2\n}\nwrite(geometry.dentro_rectangulo([0, 0], model))",
            &["debe tener 2 componente(s)"],
        ),
        (
            "collect geometry\nmodel {\n    tipo := \"circulo\"\n    centro := [1]\n    radio := 2\n}\nlet m = geometry.trasladar(model, [1, 2])",
            &["debe tener 2 componente(s)"],
        ),
        (
            "collect geometry\nmodel {\n    tipo := \"esfera\"\n    centro := [0, 0]\n    radio := 1\n}\nlet g = geometry.escala(model, 2)",
            &["debe tener 3 componente(s)"],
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
