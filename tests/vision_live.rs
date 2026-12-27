//! Tests de `vision.live.on(...)` / `live.on(...)`: abrir un video como
//! stream de frames (`Value::Image`), carpeta de imágenes, lista de
//! rutas, imagen suelta, AVI MJPEG (parseo RIFF propio reusando el
//! decoder JPEG), mp4 vía ffmpeg cuando está en el PATH (se saltea si
//! no), y los errores (ruta inexistente, carpeta vacía, cerrado,
//! método desconocido, mp4 sin ffmpeg).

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
        "tensorlang_vision_live_{}_{}_{}_{}",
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
    run_program_env(dir, source, None)
}

fn run_program_env(dir: &Path, source: &str, path_env: Option<&str>) -> Output {
    fs::create_dir_all(dir).expect("crear carpeta temporal");
    let path = dir.join("prog.tlang");
    fs::write(&path, ensure_end(source)).expect("escribir programa temporal");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tensorlang"));
    cmd.arg(&path)
        .current_dir(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(p) = path_env {
        cmd.env("PATH", p);
    }
    cmd.output().expect("ejecutar el binario tensorlang")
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

/// PPM binario 4x2 de un color sólido.
fn foto_ppm(r: u8, g: u8, b: u8) -> Vec<u8> {
    let mut bytes = b"P6\n4 2\n255\n".to_vec();
    for _ in 0..8 {
        bytes.extend_from_slice(&[r, g, b]);
    }
    bytes
}

/// Escribe la carpeta de frames rgb/g/b en orden f2, f0, f1 (el orden
/// de creación no debe importar: el stream ordena por nombre).
fn escribir_frames(dir: &Path) {
    let frames = dir.join("frames");
    fs::create_dir_all(&frames).expect("crear frames");
    fs::write(frames.join("f2.ppm"), foto_ppm(0, 0, 255)).expect("f2");
    fs::write(frames.join("f0.ppm"), foto_ppm(255, 0, 0)).expect("f0");
    fs::write(frames.join("f1.ppm"), foto_ppm(0, 255, 0)).expect("f1");
    fs::write(frames.join("nota.txt"), b"no soy imagen").expect("nota");
}

// --- AVI MJPEG armado a mano (mismo formato que escribe ffmpeg) ---------

fn avi_chunk(id: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(id);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
        out.push(0);
    }
    out
}

fn avi_list(list_type: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(list_type);
    payload.extend_from_slice(body);
    avi_chunk(b"LIST", &payload)
}

fn avi_mjpeg(frames: &[&[u8]]) -> Vec<u8> {
    // strh: fccType 'vids' + handler 'MJPG'.
    let mut strh = vec![0u8; 56];
    strh[0..4].copy_from_slice(b"vids");
    strh[4..8].copy_from_slice(b"MJPG");
    // strf: BITMAPINFOHEADER 32x24, 24 bpp, compresión MJPG.
    let mut strf = vec![0u8; 40];
    strf[0..4].copy_from_slice(&40u32.to_le_bytes());
    strf[4..8].copy_from_slice(&32i32.to_le_bytes());
    strf[8..12].copy_from_slice(&24i32.to_le_bytes());
    strf[12..14].copy_from_slice(&1u16.to_le_bytes());
    strf[14..16].copy_from_slice(&24u16.to_le_bytes());
    strf[16..20].copy_from_slice(b"MJPG");
    let mut strl_body = avi_chunk(b"strh", &strh);
    strl_body.extend_from_slice(&avi_chunk(b"strf", &strf));
    let hdrl = avi_list(b"hdrl", &avi_list(b"strl", &strl_body));
    let mut movi_body = Vec::new();
    for frame in frames {
        movi_body.extend_from_slice(&avi_chunk(b"00dc", frame));
    }
    let movi = avi_list(b"movi", &movi_body);
    let mut body = b"AVI ".to_vec();
    body.extend_from_slice(&hdrl);
    body.extend_from_slice(&movi);
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn fixture_jpeg() -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("jpg_ffmpeg_32x24.jpg");
    fs::read(&path).expect("leer fixture jpg de ffmpeg")
}

#[test]
fn carpeta_de_imagenes_streaming_y_fin_nil() {
    let dir = unique_dir("carpeta");
    escribir_frames(&dir);
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect vision
let video = "frames"
let entender = live.on(video)
write(entender.total, entender.posicion, entender.restan, entender.ancho)
let primero = entender.siguiente()
write(primero.pixel(0, 0), primero.ancho, primero.alto)
write(entender.posicion, entender.ancho)
let n = 0
for frame in entender {
    n = n + 1
    write(frame.pixel(0, 0))
}
write(n, entender.posicion, entender.total, entender.restan)
let fin = entender.siguiente()
write(fin == nil, entender.total())
entender.reiniciar()
write(entender.posicion, entender.siguiente().pixel(0, 0))
entender.cerrar()
write(entender.cerrado)
"#,
    ));
    // ancho arranca en -1 (aún no se decodificó ningún frame) y queda 4.
    assert!(stdout.contains("3 0 3 -1"), "stdout: {:?}", stdout);
    assert!(stdout.contains("[255, 0, 0] 4 2"), "stdout: {:?}", stdout);
    assert!(stdout.contains("1 4"), "stdout: {:?}", stdout);
    assert!(stdout.contains("[0, 255, 0]"), "stdout: {:?}", stdout);
    assert!(stdout.contains("[0, 0, 255]"), "stdout: {:?}", stdout);
    assert!(stdout.contains("2 3 3 0"), "stdout: {:?}", stdout);
    assert!(stdout.contains("true 3"), "stdout: {:?}", stdout);
    assert!(stdout.contains("0 [255, 0, 0]"), "stdout: {:?}", stdout);
    assert!(stdout.trim_end().ends_with("true"), "stdout: {:?}", stdout);
}

#[test]
fn vision_live_on_equivalente_y_comprehension_drena() {
    let dir = unique_dir("comprehension");
    escribir_frames(&dir);
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect vision
let otro = vision.live.on("frames")
let grises = [f.gray().pixel(0, 0) for f in otro]
write(grises)
write(otro.siguiente() == nil, otro.posicion)
let todos = otro.todos()
write(todos.len)
"#,
    ));
    // Luminancias de rojo/verde/azul puro, en el orden de la carpeta.
    assert!(stdout.contains("[76, 150, 29]"), "stdout: {:?}", stdout);
    assert!(stdout.contains("true 3"), "stdout: {:?}", stdout);
    assert!(stdout.contains("0"), "stdout: {:?}", stdout);
}

#[test]
fn imagen_suelta_es_un_video_de_un_frame() {
    let dir = unique_dir("suelta");
    fs::create_dir_all(&dir).expect("crear dir");
    fs::write(dir.join("foto.ppm"), foto_ppm(10, 20, 30)).expect("foto");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect vision
let v = live.on("foto.ppm")
write(v.total, v.ancho, v.alto)
write(v.siguiente().pixel(0, 0))
write(v.siguiente() == nil)
"#,
    ));
    assert!(stdout.contains("1 4 2"), "stdout: {:?}", stdout);
    assert!(stdout.contains("[10, 20, 30]"), "stdout: {:?}", stdout);
    assert!(stdout.trim_end().ends_with("true"), "stdout: {:?}", stdout);
}

#[test]
fn lista_de_rutas_respeta_el_orden_dado() {
    let dir = unique_dir("lista");
    fs::create_dir_all(&dir).expect("crear dir");
    fs::write(dir.join("a.ppm"), foto_ppm(255, 0, 0)).expect("a");
    fs::write(dir.join("b.ppm"), foto_ppm(0, 0, 255)).expect("b");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect vision
let v = live.on(["b.ppm", "a.ppm"])
write(v.total == 2)
write(v.siguiente().pixel(0, 0))
write(v.siguiente().pixel(0, 0))
"#,
    ));
    assert!(stdout.contains("true"), "stdout: {:?}", stdout);
    let blue = stdout.find("[0, 0, 255]").expect("azul primero");
    let red = stdout.find("[255, 0, 0]").expect("rojo segundo");
    assert!(blue < red, "stdout: {:?}", stdout);
}

#[test]
fn avi_mjpeg_nativo_sin_ffmpeg() {
    let dir = unique_dir("avi");
    fs::create_dir_all(&dir).expect("crear dir");
    let frame = fixture_jpeg();
    let avi = avi_mjpeg(&[&frame, &frame, &frame]);
    fs::write(dir.join("clip.avi"), &avi).expect("escribir avi");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect vision
let v = live.on("clip.avi")
write(v.total, v.ancho, v.alto)
let f = v.siguiente()
write(f.ancho, f.alto, f.canales, v.posicion)
let n = 0
for frame in v {
    n = n + 1
}
write(n, v.siguiente() == nil)
"#,
    ));
    assert!(stdout.contains("3 32 24"), "stdout: {:?}", stdout);
    assert!(stdout.contains("32 24 3 1"), "stdout: {:?}", stdout);
    assert!(stdout.contains("2 true"), "stdout: {:?}", stdout);
}

#[test]
fn avi_corrupto_es_error_claro() {
    let dir = unique_dir("avi_roto");
    fs::create_dir_all(&dir).expect("crear dir");
    fs::write(dir.join("roto.avi"), b"esto no es un avi").expect("escribir avi");
    let output = run_program(
        &dir,
        r#"collect vision
let v = live.on("roto.avi")
"#,
    );
    assert_error_contains(&output, "no es un archivo AVI");
}

fn ffmpeg_disponible() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[test]
fn mp4_por_ffmpeg_si_esta_disponible() {
    if !ffmpeg_disponible() {
        eprintln!("ffmpeg no está en el PATH: se saltea mp4 por ffmpeg");
        return;
    }
    let dir = unique_dir("mp4");
    fs::create_dir_all(&dir).expect("crear dir");
    let mp4 = dir.join("video.mp4");
    let gen = Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
        ])
        .arg("testsrc=size=32x24:rate=5:duration=1")
        .args(["-c:v", "mpeg4", "-pix_fmt", "yuv420p"])
        .arg(&mp4)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    match gen {
        Ok(status) if status.success() && mp4.is_file() => {}
        other => {
            eprintln!(
                "no se pudo generar el mp4 de prueba ({:?}): se saltea",
                other
            );
            return;
        }
    }
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect vision
let video = "video.mp4"
let entender = live.on(video)
write(entender.ancho, entender.alto)
let f = entender.siguiente()
write(f.ancho, f.alto, entender.posicion)
entender.reiniciar()
write(entender.posicion, entender.siguiente().ancho)
entender.cerrar()
write(entender.cerrado)
"#,
    ));
    assert!(stdout.contains("32 24"), "stdout: {:?}", stdout);
    assert!(stdout.contains("32 24 1"), "stdout: {:?}", stdout);
    assert!(stdout.contains("0 32"), "stdout: {:?}", stdout);
    assert!(stdout.trim_end().ends_with("true"), "stdout: {:?}", stdout);
}

#[test]
fn errores_ruta_carpeta_cerrado_metodo_y_tipo() {
    let dir = unique_dir("errores");
    escribir_frames(&dir);
    fs::create_dir_all(dir.join("vacia")).expect("crear vacia");

    let output = run_program(
        &dir,
        "collect vision\nlet v = live.on(\"no_existe_este_video.mp4\")\n",
    );
    assert_error_contains(&output, "no existe la ruta");

    let output = run_program(&dir, "collect vision\nlet v = live.on(\"vacia\")\n");
    assert_error_contains(&output, "no tiene imágenes");

    let output = run_program(
        &dir,
        "collect vision\nlet v = live.on(\"frames\")\nv.cerrar()\nlet f = v.siguiente()\n",
    );
    assert_error_contains(&output, "está cerrado");

    let output = run_program(
        &dir,
        "collect vision\nlet v = live.on(\"frames\")\nv.foobar()\n",
    );
    assert_error_contains(&output, "no tiene el método 'foobar'");

    let output = run_program(&dir, "collect vision\nlet v = live.on(42)\n");
    assert_error_contains(&output, "espera una ruta stringt");

    let output = run_program(
        &dir,
        "collect vision\nlet v = live.on(\"frames\")\nwrite(v.noexiste)\n",
    );
    assert_error_contains(&output, "no tiene la propiedad 'noexiste'");
}

#[test]
fn liberar_frames_y_memoria_viva() {
    // Cada frame/derivada queda en el registro hasta liberar(): en un
    // loop de video hay que soltarlo tras procesarlo o la RAM crece
    // frame a frame hasta explotar (720p RGB ≈ 2,6 MiB por frame).
    let dir = unique_dir("liberar");
    escribir_frames(&dir);
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect vision
write(vision.memoria())
let v = live.on("frames")
let f = v.siguiente()
write(vision.memoria())
let g = f.gray()
write(vision.memoria())
write(g.liberar(), vision.memoria())
write(f.liberar(), vision.memoria())
write(f.liberar())
let f2 = v.siguiente()
write(vision.free(f2), vision.memoria())
"#,
    ));
    // Frames PPM 4x2: RGB = 24 bytes, grises = 8 bytes.
    assert!(
        stdout.contains("0\n24\n32\ntrue 24\ntrue 0\nfalse\ntrue 0"),
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn usar_imagen_liberada_da_error_claro() {
    let dir = unique_dir("liberada");
    escribir_frames(&dir);
    let output = run_program(
        &dir,
        "collect vision\nlet v = live.on(\"frames\")\nlet f = v.siguiente()\nf.liberar()\nwrite(f.pixel(0, 0))\n",
    );
    assert_error_contains(&output, "No existe una imagen");
}

#[test]
fn burn_video_quema_los_frames_del_stream() {
    let dir = unique_dir("burn");
    escribir_frames(&dir);
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect vision
let v = live.on("frames")
let a = v.siguiente()
let b = v.siguiente()
write(vision.memoria())
write(vision.burn.video(v), vision.memoria())
write(a.liberar(), b.liberar())
let c = v.siguiente()
write(vision.memoria(), v.quemar(), vision.memoria())
write(v.siguiente() == nil)
"#,
    ));
    // 2 frames PPM 4x2 RGB = 48 bytes; quemar el stream los baja a 0 y
    // el stream sigue abierto (el tercer frame llega y se quema solo).
    assert!(
        stdout.contains("48\n2 0\nfalse false\n24 1 0\ntrue"),
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn save_frames_quema_por_stream_por_frame_y_por_ruta() {
    let dir = unique_dir("save_frames");
    escribir_frames(&dir);
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect vision
let v = live.on("frames")
let a = v.siguiente()
let b = v.siguiente()
write(save.frames(v), vision.memoria())
let c = v.siguiente()
write(save.frames("frames"), vision.memoria())
let d = live.on("frames").siguiente()
write(burn.video(d), vision.memoria())
"#,
    ));
    assert!(stdout.contains("2 0\n1 0\n1 0"), "stdout: {:?}", stdout);
}

#[test]
fn guardar_los_pesos_quema_los_frames_en_automatico() {
    let dir = unique_dir("burn_save");
    escribir_frames(&dir);
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect vision
collect optimizers
let v = live.on("frames")
let w = var([[1.0]])
let a = v.siguiente()
let b = v.siguiente()
write(vision.memoria())
save_params("pesos.json", [w])
write(vision.memoria())
write(a.liberar())
let c = v.siguiente()
write(vision.memoria())
guardar_int8("pesos.tli", [w])
write(c.liberar(), vision.memoria())
"#,
    ));
    // save_params quema a+b; guardar_int8 quema al frame siguiente.
    assert!(
        stdout.contains("48\n0\nfalse\n24\nfalse 0"),
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn mp4_sin_ffmpeg_en_el_path_es_error_claro() {
    let dir = unique_dir("sin_ffmpeg");
    fs::create_dir_all(&dir).expect("crear dir");
    fs::write(dir.join("video.mp4"), b"\x00\x00\x00\x18ftypmp42").expect("mp4 falso");
    // PATH vacío: el `ffmpeg` del sistema no se encuentra.
    let output = run_program_env(
        &dir,
        "collect vision\nlet v = live.on(\"video.mp4\")\n",
        Some(""),
    );
    assert_error_contains(&output, "ffmpeg");
}
