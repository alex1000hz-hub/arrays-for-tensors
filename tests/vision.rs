//! Tests de integración de la librería `vision`: builtin `collect vision`
//! para cargar BMP/PPM, operar píxeles y describir imágenes.
//!
//! Ejecutan el binario como caja negra en una carpeta temporal única que
//! también es el directorio de trabajo del programa.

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
        "tensorlang_vision_{}_{}_{}_{}",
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

/// PPM binario 4x2 con colores conocidos (verificado a mano en el test).
fn foto_ppm() -> Vec<u8> {
    let mut bytes = b"P6\n4 2\n255\n".to_vec();
    bytes.extend_from_slice(&[
        255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, // fila 0
        0, 0, 0, 128, 128, 128, 255, 255, 0, 0, 255, 255, // fila 1
    ]);
    bytes
}

#[test]
fn ppm_propiedades_pixeles_y_operaciones() {
    let dir = unique_dir("ppm");
    fs::create_dir_all(&dir).expect("crear carpeta temporal");
    fs::write(dir.join("foto.ppm"), foto_ppm()).expect("escribir foto.ppm");

    let code = r#"collect vision
let img = vision.load("foto.ppm")
write(img.ancho, img.alto, img.canales)
write(img)
write(img.pixel(0, 0))
write(img.pixel(3, 1))
write(img.pixel(1, 0)[0], img.pixel(1, 0)[1])
let gris = img.gray()
write(gris.canales, gris.pixel(0, 0))
write(gris.ruta == "")
write(img.describe().contains("4x2"))
let rec = img.crop(1, 0, 2, 2)
write(rec.pixel(0, 0), rec.pixel(1, 1))
let grande = img.resize(8, 4)
write(grande.pixel(7, 3))
let esp = img.flip_h()
write(esp.pixel(0, 0))
let oscura = img.brightness(0)
write(oscura.pixel(0, 0))
assert(img.mean()[1] == 143.5)
assert(img.tensor().shape.numel == 3)
assert(vision.tensor_norm(img).shape.numel == 3)
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    let expected = concat!(
        "4 2 3\n",
        "imagen(foto.ppm, 4x2, rgb)\n",
        "[255, 0, 0]\n",
        "[0, 255, 255]\n",
        "0 255\n",
        "1 76\n",
        "true\n",
        "true\n",
        "[0, 255, 0] [255, 255, 0]\n",
        "[0, 255, 255]\n",
        "[255, 255, 255]\n",
        "[0, 0, 0]\n",
        "ok\n",
    );
    assert_eq!(stdout, expected, "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bmp_crear_guardar_y_releer() {
    let dir = unique_dir("bmp");
    let code = r#"collect vision
collect paths
let img = vision.create(3, 2)
img.set_pixel(0, 0, [255, 0, 0])
img.set_pixel(2, 1, [0, 0, 255])
write(img.pixel(0, 0), img.pixel(2, 1))
assert(vision.save(img, "dibujo.bmp"))
write(img.ruta)
let otra = vision.load("dibujo.bmp")
write(otra.pixel(0, 0), otra.pixel(2, 1))
write(otra.ancho, otra.alto, otra.canales)
let copia = otra.clone()
copia.set_pixel(0, 0, [1, 2, 3])
write(otra.pixel(0, 0))
assert(otra.save("copia.ppm"))
let ppm = vision.load("copia.ppm")
write(ppm.pixel(2, 1))
write(paths.remove("dibujo.bmp"), paths.remove("copia.ppm"))
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    let expected = concat!(
        "[255, 0, 0] [0, 0, 255]\n",
        "dibujo.bmp\n",
        "[255, 0, 0] [0, 0, 255]\n",
        "3 2 3\n",
        "[255, 0, 0]\n",
        "[0, 0, 255]\n",
        "true true\n",
    );
    assert_eq!(stdout, expected, "stdout: {:?}", stdout);
    assert!(
        !dir.join("dibujo.bmp").exists(),
        "el programa debió borrar dibujo.bmp"
    );
    assert!(
        !dir.join("copia.ppm").exists(),
        "el programa debió borrar copia.ppm"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn stats_y_describe_en_colores_solidos() {
    let dir = unique_dir("stats");
    let code = r#"collect vision
let roja = vision.create(4, 4)
for y in 0..4 {
    for x in 0..4 {
        roja.set_pixel(x, y, [220, 10, 10])
    }
}
write(roja.stats().color_dominante)
write(vision.describe(roja).contains("rojo"))
write(roja.describe().contains("4x4"))
let s = vision.stats(roja)
write(s.ancho, s.alto, s.canales, s.color_dominante)
write(s.es_oscura)
write(s.brillo_texto)
let negra = vision.create(2, 2)
write(negra.stats().brillo_texto)
write(negra.stats().es_oscura)
write(negra.stats().color_dominante)
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    let expected = concat!(
        "rojo\n",
        "true\n",
        "true\n",
        "4 4 3 rojo\n",
        "false\n",
        "media\n",
        "oscura\n",
        "true\n",
        "negro\n",
    );
    assert_eq!(stdout, expected, "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn gris_bordes_difuminado_e_histograma() {
    let dir = unique_dir("bordes");
    let code = r#"collect vision
let img = vision.create(3, 3)
for y in 0..3 {
    for x in 0..3 {
        when x >= 1 {
            img.set_pixel(x, y, [255, 255, 255])
        }
    }
}
write(img.edges().canales)
write(img.edges().pixel(1, 1))
write(img.gray().pixel(2, 0))
write(img.histogram().shape.numel)
write(img.blur(1).pixel(1, 1))
write(vision.tensor(img).shape.numel)
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert_eq!(
        stdout, "1\n255\n255\n1\n[170, 170, 170]\n3\n",
        "stdout: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn errores_de_vision() {
    let dir = unique_dir("errores");
    fs::create_dir_all(&dir).expect("crear carpeta temporal");
    fs::write(dir.join("foto.ppm"), foto_ppm()).expect("escribir foto.ppm");
    fs::write(dir.join("foto.png"), b"\x89PNG\r\n\x1a\n").expect("escribir foto.png falsa");

    let cases: &[(&str, &[&str])] = &[
        (
            "collect vision\nlet img = vision.load(\"nope.bmp\")",
            &["vision.load: no se pudo leer la imagen 'nope.bmp'"],
        ),
        (
            "collect vision\nlet img = vision.load(\"foto.png\")",
            &["PNG sin IHDR"],
        ),
        (
            "collect vision\nlet img = vision.load(\"foto.ppm\")\nwrite(img.pixel(9, 9))",
            &["pixel: el píxel (9, 9) está fuera de la imagen 4x2"],
        ),
        (
            "collect vision\nlet img = vision.load(\"foto.ppm\")\nlet r = img.crop(3, 0, 2, 1)",
            &["se sale de la imagen 4x2"],
        ),
        (
            "collect vision\nlet img = vision.load(\"foto.ppm\")\nlet b = img.brightness(-1)",
            &["brightness: el factor debe ser un número mayor o igual que cero"],
        ),
        (
            "collect vision\nlet img = vision.load(\"foto.ppm\")\nimg.save(\"x.jpg\")",
            &["extensión no soportada en 'x.jpg'"],
        ),
        (
            "collect vision\nlet img = vision.load(\"foto.ppm\")\nimg.foo()",
            &["La imagen no tiene el método 'foo'"],
        ),
        (
            "collect vision\nlet img = vision.load(\"foto.ppm\")\nwrite(img.foo)",
            &["'imagen' no tiene la propiedad 'foo'"],
        ),
        (
            "collect vision\nlet img = vision.create(0, 5)",
            &["ancho y alto deben ser mayores que cero"],
        ),
        (
            "collect vision\nlet img = vision.load(123)",
            &["vision.load: la ruta debe ser un stringt"],
        ),
        (
            "collect vision\nlet img = vision.load(\"foto.ppm\")\nimg.set_pixel(0, 0, [300, 0, 0])",
            &["set_pixel: cada valor debe ser un entero entre 0 y 255"],
        ),
        (
            "collect vision\nlet x = vision.noexiste()",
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
fn png_load_y_save_roundtrip() {
    // PNG RGB 3x2 generado con zlib real (filtros None y Sub).
    const PNG_RGB_3X2: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 3, 0, 0, 0, 2, 8, 2,
        0, 0, 0, 18, 22, 241, 77, 0, 0, 0, 20, 73, 68, 65, 84, 120, 156, 99, 248, 207, 192, 192, 0,
        198, 140, 92, 34, 114, 16, 0, 0, 49, 51, 3, 239, 38, 196, 119, 32, 0, 0, 0, 0, 73, 69, 78,
        68, 174, 66, 96, 130,
    ];
    let dir = unique_dir("png");
    fs::create_dir_all(&dir).expect("crear carpeta temporal");
    fs::write(dir.join("foto.png"), PNG_RGB_3X2).expect("escribir foto.png");

    let code = r#"collect vision
let img = vision.load("foto.png")
write(img.ancho, img.alto, img.canales)
write(img.pixel(2, 0), img.pixel(1, 1))
write(vision.save(img, "copia.png"))
let otra = vision.load("copia.png")
write(otra.pixel(0, 1))
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert_eq!(
        stdout, "3 2 3\n[0, 0, 255] [40, 50, 60]\ntrue\n[10, 20, 30]\nok\n",
        "stdout: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn jpg_load_gris_y_rgb() {
    // Fixtures baseline reales (Pillow) en tests/fixtures/.
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let gray_path = base
        .join("jpg_gray_16x16.jpg")
        .to_string_lossy()
        .replace('\\', "/");
    let solid_path = base
        .join("jpg_solid_16x16.jpg")
        .to_string_lossy()
        .replace('\\', "/");
    let prog_path = base
        .join("jpg_progressive_16x16.jpg")
        .to_string_lossy()
        .replace('\\', "/");
    let dir = unique_dir("jpg");

    let code = format!(
        r#"collect vision
let g = vision.load("{gray_path}")
write(g.ancho, g.alto, g.canales)
let centro = g.pixel(8, 8)
write(centro > 185 && centro < 197)
let s = vision.load("{solid_path}")
write(s.pixel(0, 0))
write("ok")
"#
    );
    let output = run_program(&dir, &code);
    let stdout = assert_success(&output);
    assert_eq!(
        stdout, "16 16 1\ntrue\n[200, 31, 90]\nok\n",
        "stdout: {:?}",
        stdout
    );

    let code = format!("collect vision\nlet p = vision.load(\"{prog_path}\")\nwrite(p.ancho)\n");
    let output = run_program(&dir, &code);
    assert_error_contains(&output, "JPEG progresivo todavía no soportado");
    let _ = fs::remove_dir_all(&dir);
}
