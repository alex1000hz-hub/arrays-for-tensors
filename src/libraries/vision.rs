//! Librería `vision`: imágenes simples para TensorLang, sin dependencias.
//!
//! `collect vision` registra proxies livianos; ninguna imagen se carga
//! hasta llamar a una función. Las imágenes viven en un registro global
//! y el lenguaje las referencia con `Value::Image(id)`.
//!
//! Formatos: BMP (24/32 bits sin comprimir), PPM/PGM (P6/P5 binario y
//! P3/P2 texto, 8 y 16 bits), PNG 8 bits con y sin entrelazar Adam7
//! (tipos de color 0/2/3/4/6, con inflate propio) y JPEG baseline
//! secuencial (SOF0/Huffman; el progresivo da error claro). Al guardar,
//! la extensión manda: `.bmp`, `.ppm`, `.pgm`, `.png` (JPEG no se escribe).
//!
//! API pública:
//!
//! | Llamada | Devuelve | Qué hace |
//! |---|---|---|
//! | `vision.load(ruta)` | imagen | Carga un BMP, PPM/PGM, PNG o JPEG baseline |
//! | `vision.live.on(ruta[, buffer])` / `live.on(ruta, buffer=60)` | video | Abre un video frame a frame: carpeta de imágenes, AVI MJPEG/DIB (decoder propio) o cualquier formato vía `ffmpeg` (mp4, mov, mkv…) si está instalado. `buffer` (entero ≥ 0, default 0) precarga esa cantidad de frames por adelantado |
//! | `vision.create(ancho, alto)` | imagen | Imagen negra RGB nueva |
//! | `vision.from_tensor(t, ancho, alto[, canales])` | imagen | Bytes 0..255 desde un tensor |
//! | `vision.save(img, ruta)` | `bool` | Guarda según la extensión (`.bmp`, `.ppm`, `.pgm`, `.png`) |
//! | `vision.describe(img)` | `stringt` | Frase simple: tamaño, brillo, color predominante y bordes |
//! | `vision.stats(img)` | `Model` | `ancho`, `alto`, `canales`, `brillo`, `brillo_texto`, `color_dominante`, `rojo`, `verde`, `azul`, `es_oscura`, `bordes`, `ruta` |
//! | `vision.tensor(img)` | tensor | Píxeles 0..255 con forma `[alto, ancho, canales]` |
//! | `vision.tensor_norm(img)` | tensor | Ídem, valores 0..1 (directo para un modelo) |
//! | `vision.histogram(img)` | tensor | Histograma de grises en 16 bins (forma `[16]`) |
//! | `vision.free(img)` / `img.liberar()` | `bool` | Libera la imagen del registro (RAM). Sin liberar, cada imagen/frame queda vivo hasta el fin del programa: en loops de video/entrenamiento, liberar cada frame y cada derivada tras usarla |
//! | `vision.memoria()` | number | Bytes de píxeles vivos en el registro de imágenes ahora |
//! | `vision.burn.video(stream)` / `burn.video(x)` / `save.frames(x)` | number quemados | Quema (libera de RAM) los frames ya entregados por un stream, un frame suelto, una lista, o por ruta (video/carpeta). Al guardar pesos con `save_params`/`guardar_int8` se queman solos todos los frames de streams `live` abiertos |
//!
//! Métodos sobre una imagen (propiedades: `ancho`, `alto`, `canales`, `ruta`):
//!
//! | Método | Qué hace |
//! |---|
//! | `tensor()` / `tensor_norm()` | A tensor 0..255 / 0..1, forma `[alto, ancho, canales]` |
//! | `gray()` | Escala de grises (1 canal, luminancia) |
//! | `rgb()` | Pasa a 3 canales replicando el gris |
//! | `resize(ancho, alto)` | Redimensiona (vecino más cercano) |
//! | `crop(x, y, ancho, alto)` | Recorta un rectángulo (x = columna, y = fila, desde 0) |
//! | `rotar([grados])` / `rotate([grados])` | Rota 90° horarios sin argumento (180/270 o negativos también valen; múltiplos de 90) |
//! | `flip_h()` / `flip_v()` | Espeja horizontal / voltea vertical |
//! | `invertir()` / `invert()` | Negativo: cada canal pasa a `255 - v` |
//! | `contraste(factor)` / `contrast(factor)` | Contraste alrededor del promedio de grises (1 = igual, 0 = todo al promedio, 2 = doble) |
//! | `brightness(factor)` | Multiplica el brillo (1 = igual, 0.5 = mitad, 0 = negro) |
//! | `blur(radio)` | Difumina con caja separable (~radio en píxeles) |
//! | `edges()` | Bordes Sobel en escala de grises |
//! | `pixel(x, y)` | `List` `[r, g, b]` o número si es gris |
//! | `set_pixel(x, y, valor)` | Pone un píxel (lista `[r, g, b]` o tensor 1D en RGB; número en grises) |
//! | `mean()` | Promedios por canal (0..255) |
//! | `describe()` / `stats()` / `histogram()` | Igual que las funciones de módulo |
//! | `clone()` | Copia independiente |
//! | `save(ruta)` | Guarda según la extensión; devuelve `true` |
//!
//! Métodos sobre un video (`live.on(...)`, tipo `video`):
//!
//! | Método | Qué hace |
//! |---|---|
//! | `siguiente()` / `next()` | Siguiente frame como `imagen`, o `nil` al terminar |
//! | `total()` | Cantidad de frames (`-1` si se desconoce, streaming ffmpeg sin metadata) |
//! | `posicion()` | Frames ya entregados |
//! | `restan()` | Frames restantes (`-1` si se desconoce el total) |
//! | `todos()` | Lista con los frames restantes (drena el video) |
//! | `reiniciar()` | Vuelve al primer frame |
//! | `quemar()` / `burn()` | Libera en RAM todos los frames que este stream ya entregó (el stream sigue abierto) |
//! | `cerrar()` | Cierra el stream (mata el proceso `ffmpeg` si lo tenía) |
//!
//! Propiedades del video: `total`, `posicion`, `restan`, `ruta`, `ancho`,
//! `alto`, `cerrado`. El video también se puede recorrer con
//! `for frame in video { ... }` (streaming, frame a frame) y en una
//! comprehension (que lo drena hasta el final).

use std::collections::{HashMap, VecDeque};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::tensor::Tensor;
use crate::value::Value;

static REGISTRY: OnceLock<Mutex<HashMap<usize, Img>>> = OnceLock::new();
static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

/// Tope de píxeles al cargar/crear (un RGB son ~3 bytes por píxel).
const MAX_PIXELS: usize = 50_000_000;
const MEMBERS: &str =
    "load, create, from_tensor, save, describe, stats, tensor, tensor_norm, histogram, live, free, memoria, burn";
const METHOD_NAMES: &str = "tensor, tensor_norm, gray, rgb, resize, crop, rotar, flip_h, flip_v, invertir, contraste, brightness, blur, edges, pixel, set_pixel, mean, describe, stats, histogram, clone, save, liberar";
const LIVE_METHOD_NAMES: &str =
    "siguiente, next, total, posicion, restan, todos, reiniciar, quemar, cerrar";
const IMAGE_EXTS: &[&str] = &["bmp", "png", "jpg", "jpeg", "ppm", "pgm", "pnm"];

#[derive(Clone, Debug)]
struct Img {
    width: usize,
    height: usize,
    channels: usize,
    /// RGB o gris, fila superior primero, sin relleno por fila.
    data: Vec<u8>,
    path: Option<String>,
}

impl Img {
    fn blank(width: usize, height: usize, channels: usize) -> Img {
        Img {
            width,
            height,
            channels,
            data: vec![0; width * height * channels],
            path: None,
        }
    }

    fn pixels(&self) -> usize {
        self.width * self.height
    }

    fn index(&self, x: usize, y: usize) -> usize {
        (y * self.width + x) * self.channels
    }
}

fn lock_registry() -> Result<MutexGuard<'static, HashMap<usize, Img>>, String> {
    REGISTRY
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .map_err(|_| "El registro de imágenes está bloqueado por un error previo".to_string())
}

fn register(img: Img) -> Value {
    let id = NEXT_ID.fetch_add(1, Ordering::SeqCst);
    match lock_registry() {
        Ok(mut registry) => {
            registry.insert(id, img);
            Value::Image(id)
        }
        // Sin registro no hay forma de devolver un handle válido; el id
        // igual queda como referencia para el mensaje de error.
        Err(_) => Value::Image(id),
    }
}

fn no_image_error(id: usize) -> String {
    format!(
        "No existe una imagen con id {} (pudo ser liberada con liberar()/vision.free, \
         quemada con vision.burn.video/save.frames, o quemada al guardar los pesos)",
        id
    )
}

fn snapshot(id: usize) -> Result<Img, String> {
    let registry = lock_registry()?;
    registry.get(&id).cloned().ok_or_else(|| no_image_error(id))
}

fn update<F: FnOnce(&mut Img)>(id: usize, f: F) -> Result<(), String> {
    let mut registry = lock_registry()?;
    match registry.get_mut(&id) {
        Some(img) => {
            f(img);
            Ok(())
        }
        None => Err(no_image_error(id)),
    }
}

/// Libera una imagen del registro (devuelve si estaba). Sin esto, cada
/// imagen creada/cargada/derivada y cada frame de `live.on` queda en
/// RAM hasta que termina el programa: en un loop de video/entrenamiento
/// hay que liberar cada frame (y cada derivada) después de usarlo.
fn free_image(id: usize) -> bool {
    match lock_registry() {
        Ok(mut registry) => registry.remove(&id).is_some(),
        Err(_) => false,
    }
}

/// Bytes de píxeles que el registro de imágenes tiene vivos ahora.
fn registry_bytes() -> usize {
    match lock_registry() {
        Ok(registry) => registry
            .values()
            .map(|img| img.width * img.height * img.channels)
            .sum(),
        Err(_) => 0,
    }
}

/// Texto para `Display` de `Value::Image(id)`.
pub fn describe_handle(id: usize) -> String {
    let registry = match REGISTRY.get() {
        Some(registry) => registry,
        None => return format!("imagen({})", id),
    };
    let guard = match registry.lock() {
        Ok(guard) => guard,
        Err(_) => return format!("imagen({})", id),
    };
    match guard.get(&id) {
        Some(img) => format_image(img),
        None => format!("imagen({})", id),
    }
}

fn format_image(img: &Img) -> String {
    let kind = if img.channels == 1 { "grises" } else { "rgb" };
    match &img.path {
        Some(path) => format!("imagen({}, {}x{}, {})", path, img.width, img.height, kind),
        None => format!("imagen({}x{}, {})", img.width, img.height, kind),
    }
}

// ---------------------------------------------------------------------------
// Bindings y resolución de miembros (proxy lazy, como el resto de librerías)
// ---------------------------------------------------------------------------

pub fn bindings() -> Vec<(String, Value)> {
    vec![
        ("vision".to_string(), Value::Library("vision".to_string())),
        // Atajo: tras `collect vision`, `live.on(ruta)` vale igual que
        // `vision.live.on(ruta)` (el ejemplo canónico de video).
        (
            "live".to_string(),
            Value::Library("vision.live".to_string()),
        ),
        // Atajo gemelo para quemar frames: `burn.video(stream)`.
        (
            "burn".to_string(),
            Value::Library("vision.burn".to_string()),
        ),
    ]
}

pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    // Sub-namespace de video: `vision.live.on(...)` y el atajo
    // `live.on(...)` (binding que deja `collect vision`).
    if path == "vision.live" {
        return match member {
            "on" | "abrir" | "open" => Ok(Value::NativeFn("vision.live.on".to_string())),
            other => Err(format!(
                "La librería 'vision.live' no tiene '{}'. Disponible en 'vision.live': on",
                other
            )),
        };
    }
    if path == "vision" && member == "live" {
        return Ok(Value::Library("vision.live".to_string()));
    }
    // Quemado de frames: `vision.burn.video(x)` y el alias global
    // `save.frames(x)` resuelven a la misma función.
    if path == "vision.burn" {
        return match member {
            "video" | "frames" | "frame" | "stream" => {
                Ok(Value::NativeFn("vision.burn.video".to_string()))
            }
            other => Err(format!(
                "La librería 'vision.burn' no tiene '{}'. Disponible en 'vision.burn': video",
                other
            )),
        };
    }
    if path == "vision" && member == "burn" {
        return Ok(Value::Library("vision.burn".to_string()));
    }
    if path == "save" {
        return match member {
            "frames" | "frame" | "video" => Ok(Value::NativeFn("vision.burn.video".to_string())),
            other => Err(format!(
                "'save' no tiene '{}'. Disponible: save.frames(video_o_carpeta)",
                other
            )),
        };
    }
    let id = match (path, member) {
        ("vision", "load") | ("vision", "cargar") => "vision.load",
        ("vision", "create") | ("vision", "new") | ("vision", "nueva") | ("vision", "crear") => {
            "vision.create"
        }
        ("vision", "save") | ("vision", "guardar") => "vision.save",
        ("vision", "describe") | ("vision", "analizar") | ("vision", "analyze") => {
            "vision.describe"
        }
        ("vision", "stats") | ("vision", "estadisticas") => "vision.stats",
        ("vision", "tensor") | ("vision", "a_tensor") => "vision.tensor",
        ("vision", "tensor_norm") | ("vision", "normalizada") | ("vision", "a_tensor_norm") => {
            "vision.tensor_norm"
        }
        ("vision", "histogram") | ("vision", "histograma") => "vision.histogram",
        ("vision", "from_tensor") | ("vision", "desde_tensor") => "vision.from_tensor",
        ("vision", "free") | ("vision", "liberar") | ("vision", "soltar") => "vision.free",
        ("vision", "memoria") | ("vision", "memory") => "vision.memoria",
        _ => {
            return Err(format!(
                "La librería '{}' no tiene '{}'. Disponibles en 'vision': {}",
                path, member, MEMBERS
            ))
        }
    };
    Ok(Value::NativeFn(id.to_string()))
}

// ---------------------------------------------------------------------------
// Helpers de argumentos
// ---------------------------------------------------------------------------

fn expect_arity(name: &str, args: &[Value], expected: usize) -> Result<(), String> {
    if args.len() != expected {
        return Err(format!(
            "'{}' espera {} argumento(s), pero recibió {}",
            name,
            expected,
            args.len()
        ));
    }
    Ok(())
}

fn expect_arity_range(name: &str, args: &[Value], min: usize, max: usize) -> Result<(), String> {
    if args.len() < min || args.len() > max {
        return Err(format!(
            "'{}' espera entre {} y {} argumentos, pero recibió {}",
            name,
            min,
            max,
            args.len()
        ));
    }
    Ok(())
}

fn expect_str(value: &Value, what: &str) -> Result<String, String> {
    match value {
        Value::Str(text) => Ok(text.clone()),
        other => Err(format!(
            "{} debe ser un stringt, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

fn expect_image(value: &Value, what: &str) -> Result<usize, String> {
    match value {
        Value::Image(id) => Ok(*id),
        other => Err(format!(
            "{} espera una imagen, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

fn value_to_i64(value: &Value, what: &str) -> Result<i64, String> {
    match value {
        Value::Number(number) => Ok(*number),
        Value::Decimal(decimal)
            if decimal.is_finite()
                && decimal.fract() == 0.0
                && *decimal >= i64::MIN as f64
                && *decimal < 9_223_372_036_854_775_808.0 =>
        {
            Ok(*decimal as i64)
        }
        other => Err(format!(
            "{} debe ser un número entero, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

fn value_to_usize(value: &Value, what: &str) -> Result<usize, String> {
    let number = value_to_i64(value, what)?;
    if number < 0 {
        return Err(format!(
            "{} no puede ser negativo (se obtuvo {})",
            what, number
        ));
    }
    Ok(number as usize)
}

fn value_to_f64(value: &Value, what: &str) -> Result<f64, String> {
    match value {
        Value::Number(number) => Ok(*number as f64),
        Value::Decimal(decimal) => Ok(*decimal),
        other => Err(format!(
            "{} debe ser un número, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

fn value_to_byte(value: &Value, what: &str) -> Result<u8, String> {
    match value {
        Value::Number(number) if (0..=255).contains(number) => Ok(*number as u8),
        Value::Decimal(decimal)
            if decimal.is_finite()
                && decimal.fract() == 0.0
                && *decimal >= 0.0
                && *decimal <= 255.0 =>
        {
            Ok(*decimal as u8)
        }
        other => Err(format!(
            "{} debe ser un entero entre 0 y 255, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

fn check_dimensions(width: usize, height: usize, what: &str) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err(format!(
            "{}: ancho y alto deben ser mayores que cero (se obtuvo {}x{})",
            what, width, height
        ));
    }
    match width.checked_mul(height) {
        Some(pixels) if pixels <= MAX_PIXELS => Ok(()),
        _ => Err(format!(
            "{}: la imagen {}x{} es demasiado grande (máximo {} píxeles)",
            what, width, height, MAX_PIXELS
        )),
    }
}

// ---------------------------------------------------------------------------
// Decodificación: PPM/PGM (P6/P5/P3/P2) y BMP sin comprimir
// ---------------------------------------------------------------------------

fn scale_sample(value: u32, maxval: u32) -> u8 {
    if maxval == 255 {
        return value.min(255) as u8;
    }
    ((value * 255 + maxval / 2) / maxval).min(255) as u8
}

struct Scanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Scanner<'a> {
    fn skip_separators(&mut self) {
        loop {
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            }
            if self.pos < self.bytes.len() && self.bytes[self.pos] == b'#' {
                while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn token(&mut self) -> Option<String> {
        self.skip_separators();
        if self.pos >= self.bytes.len() {
            return None;
        }
        let start = self.pos;
        while self.pos < self.bytes.len()
            && !self.bytes[self.pos].is_ascii_whitespace()
            && self.bytes[self.pos] != b'#'
        {
            self.pos += 1;
        }
        Some(String::from_utf8_lossy(&self.bytes[start..self.pos]).into_owned())
    }

    fn number(&mut self, what: &str) -> Result<u32, String> {
        let text = self
            .token()
            .ok_or_else(|| format!("falta {} en la cabecera", what))?;
        if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("{} inválido '{}' en la cabecera", what, text));
        }
        text.parse::<u32>()
            .map_err(|_| format!("{} fuera de rango '{}'", what, text))
    }
}

fn parse_netpbm(bytes: &[u8]) -> Result<Img, String> {
    let mut scanner = Scanner { bytes, pos: 0 };
    let magic = scanner.token().unwrap_or_default();
    let channels = match magic.as_str() {
        "P6" | "P3" => 3,
        "P5" | "P2" => 1,
        other => return Err(format!("formato '{}' no soportado", other)),
    };
    let width = scanner.number("el ancho")? as usize;
    let height = scanner.number("el alto")? as usize;
    let maxval = scanner.number("el valor máximo")?;
    check_dimensions(width, height, "visión")?;
    if maxval == 0 || maxval > 65535 {
        return Err(format!(
            "valor máximo {} no soportado (máximo 65535)",
            maxval
        ));
    }
    // Con maxval > 255 las muestras binarias ocupan 2 bytes (big-endian,
    // como manda el formato Netpbm) y se escalan a 8 bits.
    let bytes_per_sample = if maxval > 255 { 2 } else { 1 };
    let needed = width * height * channels;
    let data = if magic == "P6" || magic == "P5" {
        // Tras el valor máximo hay exactamente un espacio separador.
        if scanner.pos < bytes.len() {
            if bytes[scanner.pos] == b'\r'
                && scanner.pos + 1 < bytes.len()
                && bytes[scanner.pos + 1] == b'\n'
            {
                scanner.pos += 2;
            } else {
                scanner.pos += 1;
            }
        }
        let available = &bytes[scanner.pos.min(bytes.len())..];
        let needed_bytes = needed * bytes_per_sample;
        if available.len() < needed_bytes {
            return Err(format!(
                "datos incompletos: se esperaban {} bytes de píxeles y hay {}",
                needed_bytes,
                available.len()
            ));
        }
        if bytes_per_sample == 1 {
            available[..needed]
                .iter()
                .map(|&b| scale_sample(b as u32, maxval))
                .collect()
        } else {
            available[..needed_bytes]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| scale_sample(u16::from_be_bytes(*pair) as u32, maxval))
                .collect()
        }
    } else {
        let mut out = Vec::with_capacity(needed);
        for _ in 0..needed {
            let value = scanner.number("una muestra")?;
            if value > maxval {
                return Err(format!(
                    "muestra {} mayor que el valor máximo {}",
                    value, maxval
                ));
            }
            out.push(scale_sample(value, maxval));
        }
        out
    };
    Ok(Img {
        width,
        height,
        channels,
        data,
        path: None,
    })
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, String> {
    bytes
        .get(offset..offset + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or_else(|| "archivo BMP truncado".to_string())
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, String> {
    bytes
        .get(offset..offset + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| "archivo BMP truncado".to_string())
}

fn read_i32(bytes: &[u8], offset: usize) -> Result<i32, String> {
    Ok(read_u32(bytes, offset)? as i32)
}

fn parse_bmp(bytes: &[u8]) -> Result<Img, String> {
    if bytes.len() < 54 || &bytes[0..2] != b"BM" {
        return Err("no es un BMP válido (cabecera incompleta)".to_string());
    }
    let data_offset = read_u32(bytes, 10)? as usize;
    let dib_size = read_u32(bytes, 14)?;
    if dib_size < 40 {
        return Err(format!(
            "cabecera DIB de {} bytes no soportada (se requiere BITMAPINFOHEADER o mayor)",
            dib_size
        ));
    }
    let raw_width = read_i32(bytes, 18)?;
    let raw_height = read_i32(bytes, 22)?;
    let planes = read_u16(bytes, 26)?;
    let bpp = read_u16(bytes, 28)?;
    let compression = read_u32(bytes, 30)?;
    if planes != 1 {
        return Err(format!(
            "BMP con {} planos no soportado (se espera 1)",
            planes
        ));
    }
    if bpp != 24 && bpp != 32 {
        return Err(format!(
            "BMP de {} bits no soportado (usá 24 o 32 bits sin comprimir)",
            bpp
        ));
    }
    if compression != 0 {
        return Err("BMP comprimido no soportado (se requiere sin compresión, BI_RGB)".to_string());
    }
    let width = raw_width.unsigned_abs() as usize;
    let height = raw_height.unsigned_abs() as usize;
    check_dimensions(width, height, "visión")?;
    let top_down = raw_height < 0;
    let bytes_per_pixel = (bpp / 8) as usize;
    let stride = ((bpp as usize * width).div_ceil(32)) * 4;
    let needed = data_offset
        .checked_add(stride * height)
        .ok_or_else(|| "BMP demasiado grande".to_string())?;
    if bytes.len() < needed {
        return Err(format!(
            "datos BMP incompletos: se esperaban al menos {} bytes y hay {}",
            needed,
            bytes.len()
        ));
    }
    let mut data = vec![0u8; width * height * 3];
    for row in 0..height {
        let file_row = if top_down { row } else { height - 1 - row };
        let row_start = data_offset + file_row * stride;
        for x in 0..width {
            let src = row_start + x * bytes_per_pixel;
            let dst = (row * width + x) * 3;
            // El BMP guarda BGR(A); la imagen interna es RGB.
            data[dst] = bytes[src + 2];
            data[dst + 1] = bytes[src + 1];
            data[dst + 2] = bytes[src];
        }
    }
    Ok(Img {
        width,
        height,
        channels: 3,
        data,
        path: None,
    })
}

// ---------------------------------------------------------------------------
// PNG (8 bits, sin entrelazar) e inflate propio (zlib/DEFLATE)
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn bits(&mut self, n: u32) -> Result<u32, String> {
        let mut value: u32 = 0;
        for i in 0..n {
            let byte_idx = self.bit_pos / 8;
            if byte_idx >= self.data.len() {
                return Err("DEFLATE truncado".to_string());
            }
            let bit = (self.data[byte_idx] >> (self.bit_pos % 8)) & 1;
            value |= (bit as u32) << i;
            self.bit_pos += 1;
        }
        Ok(value)
    }

    fn align_byte(&mut self) {
        self.bit_pos = self.bit_pos.div_ceil(8) * 8;
    }

    fn byte(&mut self) -> Result<u8, String> {
        self.align_byte();
        let idx = self.bit_pos / 8;
        if idx >= self.data.len() {
            return Err("DEFLATE truncado".to_string());
        }
        self.bit_pos += 8;
        Ok(self.data[idx])
    }
}

struct Huffman {
    counts: [u16; 17],
    symbols: Vec<u16>,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Huffman, String> {
        let mut counts = [0u16; 17];
        for &len in lengths {
            if len > 16 {
                return Err("Huffman: longitud de código inválida".to_string());
            }
            counts[len as usize] += 1;
        }
        counts[0] = 0;
        // Canónico por símbolo ascendente dentro de cada longitud
        // (así se asignan los códigos en DEFLATE).
        let mut offsets = [0u16; 18];
        for len in 1..=16 {
            offsets[len + 1] = offsets[len] + counts[len];
        }
        let mut symbols = vec![0u16; lengths.iter().filter(|&&l| l > 0).count()];
        for (symbol, &len) in lengths.iter().enumerate() {
            if len > 0 {
                symbols[offsets[len as usize] as usize] = symbol as u16;
                offsets[len as usize] += 1;
            }
        }
        Self::from_counts_symbols(&counts, &symbols)
    }

    /// Tabla desde conteos por longitud (1..=16) y símbolos **en el
    /// orden del DHT**: en JPEG los códigos se asignan en ese orden
    /// dentro de cada longitud, que no siempre es símbolo ascendente
    /// (las tablas optimizadas de ffmpeg, por ejemplo). Reconstruir
    /// desde longitudes por símbolo reordena y desincroniza el scan.
    fn from_counts_symbols(counts: &[u16], symbols: &[u16]) -> Result<Huffman, String> {
        if counts.len() != 17 {
            return Err("Huffman: se esperaban 16 conteos".to_string());
        }
        let mut counts17 = [0u16; 17];
        counts17.copy_from_slice(counts);
        counts17[0] = 0;
        let total: usize = counts17.iter().map(|&c| c as usize).sum();
        if total != symbols.len() {
            return Err("Huffman: los símbolos no coinciden con los conteos".to_string());
        }
        let mut left: i32 = 1;
        for &count in counts17.iter().skip(1) {
            left <<= 1;
            left -= count as i32;
            if left < 0 {
                return Err("Huffman: tabla sobre-suscrita".to_string());
            }
        }
        Ok(Huffman {
            counts: counts17,
            symbols: symbols.to_vec(),
        })
    }

    fn decode(&self, reader: &mut BitReader) -> Result<u16, String> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..=16 {
            code |= reader.bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - first < count {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("DEFLATE: código Huffman inválido".to_string())
    }

    /// Decodifica un símbolo JPEG (bits MSB-first) de este árbol canónico.
    fn decode_jpeg(&self, reader: &mut JpegBits) -> Result<u16, String> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..=16 {
            code |= reader.bit()? as i32;
            let count = self.counts[len] as i32;
            if code - first < count {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("JPEG: código Huffman inválido en los datos".to_string())
    }
}

const LENGTH_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

fn inflate_block(
    reader: &mut BitReader,
    lit: &Huffman,
    dist: &Huffman,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    loop {
        let symbol = lit.decode(reader)?;
        match symbol {
            0..=255 => out.push(symbol as u8),
            256 => break,
            257..=285 => {
                let idx = (symbol - 257) as usize;
                let length = LENGTH_BASE[idx] + reader.bits(LENGTH_EXTRA[idx])? as usize;
                let dist_symbol = dist.decode(reader)? as usize;
                if dist_symbol > 29 {
                    return Err("DEFLATE: distancia inválida".to_string());
                }
                let distance =
                    DIST_BASE[dist_symbol] + reader.bits(DIST_EXTRA[dist_symbol])? as usize;
                if distance > out.len() {
                    return Err("DEFLATE: distancia fuera del historial".to_string());
                }
                let start = out.len() - distance;
                for i in 0..length {
                    let byte = out[start + i];
                    out.push(byte);
                }
            }
            _ => return Err("DEFLATE: símbolo de longitud inválido".to_string()),
        }
    }
    Ok(())
}

/// DEFLATE crudo (sin envoltura zlib): lo usa ZIP (`zipper`) además
/// del PNG. El stream termina en el bloque con `bfinal = 1`.
pub(crate) fn inflate_raw(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut reader = BitReader { data, bit_pos: 0 };
    let mut out: Vec<u8> = Vec::new();
    loop {
        let bfinal = reader.bits(1)?;
        let btype = reader.bits(2)?;
        match btype {
            0 => {
                reader.align_byte();
                let len_lo = reader.byte()? as usize;
                let len_hi = reader.byte()? as usize;
                let len = len_lo | (len_hi << 8);
                let nlen = (reader.byte()? as usize) | ((reader.byte()? as usize) << 8);
                if len != (!nlen & 0xFFFF) {
                    return Err("DEFLATE: bloque almacenado corrupto".to_string());
                }
                for _ in 0..len {
                    out.push(reader.byte()?);
                }
            }
            1 | 2 => {
                let (lit, dist) = if btype == 1 {
                    let mut lit_lengths = [0u8; 288];
                    for (i, len) in lit_lengths.iter_mut().enumerate() {
                        *len = match i {
                            0..=143 => 8,
                            144..=255 => 9,
                            256..=279 => 7,
                            _ => 8,
                        };
                    }
                    (Huffman::new(&lit_lengths)?, Huffman::new(&[5u8; 32])?)
                } else {
                    let hlit = reader.bits(5)? as usize + 257;
                    let hdist = reader.bits(5)? as usize + 1;
                    let hclen = reader.bits(4)? as usize + 4;
                    const ORDER: [usize; 19] = [
                        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                    ];
                    let mut clen = [0u8; 19];
                    for &idx in ORDER.iter().take(hclen) {
                        clen[idx] = reader.bits(3)? as u8;
                    }
                    let clen_code = Huffman::new(&clen)?;
                    let total = hlit + hdist;
                    let mut lengths = vec![0u8; total];
                    let mut i = 0usize;
                    while i < total {
                        let symbol = clen_code.decode(&mut reader)?;
                        match symbol {
                            0..=15 => {
                                lengths[i] = symbol as u8;
                                i += 1;
                            }
                            16 => {
                                if i == 0 {
                                    return Err("DEFLATE: repetición sin valor previo".to_string());
                                }
                                let prev = lengths[i - 1];
                                let rep = 3 + reader.bits(2)? as usize;
                                if i + rep > total {
                                    return Err("DEFLATE: repetición fuera de la tabla".to_string());
                                }
                                for _ in 0..rep {
                                    lengths[i] = prev;
                                    i += 1;
                                }
                            }
                            17 => {
                                let rep = 3 + reader.bits(3)? as usize;
                                if i + rep > total {
                                    return Err("DEFLATE: repetición fuera de la tabla".to_string());
                                }
                                i += rep;
                            }
                            18 => {
                                let rep = 11 + reader.bits(7)? as usize;
                                if i + rep > total {
                                    return Err("DEFLATE: repetición fuera de la tabla".to_string());
                                }
                                i += rep;
                            }
                            _ => return Err("DEFLATE: símbolo inválido en la cabecera".to_string()),
                        }
                    }
                    (
                        Huffman::new(&lengths[..hlit])?,
                        Huffman::new(&lengths[hlit..])?,
                    )
                };
                inflate_block(&mut reader, &lit, &dist, &mut out)?;
            }
            _ => return Err("DEFLATE: tipo de bloque reservado".to_string()),
        }
        if bfinal == 1 {
            break;
        }
    }
    Ok(out)
}

fn inflate_zlib(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() < 2 {
        return Err("zlib truncado".to_string());
    }
    if data[0] & 0x0F != 8 {
        return Err("zlib: método de compresión no soportado".to_string());
    }
    if data[1] & 0x20 != 0 {
        return Err("zlib con diccionario no soportado".to_string());
    }
    // El Adler-32 final se ignora: el stream DEFLATE ya termina solo.
    inflate_raw(&data[2..])
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (a as i32, b as i32, c as i32);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

fn be32(bytes: &[u8]) -> u32 {
    u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn parse_png(bytes: &[u8]) -> Result<Img, String> {
    if bytes.len() < 8 || &bytes[0..8] != b"\x89PNG\r\n\x1a\n" {
        return Err("no es un PNG válido (firma incorrecta)".to_string());
    }
    let mut pos = 8usize;
    let mut have_ihdr = false;
    let (mut width, mut height) = (0usize, 0usize);
    let (mut bit_depth, mut color_type, mut interlace) = (0u8, 0u8, 0u8);
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();
    while pos + 8 <= bytes.len() {
        let len = be32(&bytes[pos..pos + 4]) as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let start = pos + 8;
        let end = start + len;
        if end + 4 > bytes.len() {
            return Err("chunk PNG truncado".to_string());
        }
        let data = &bytes[start..end];
        match ctype {
            b"IHDR" => {
                if len != 13 {
                    return Err("IHDR de PNG inválido".to_string());
                }
                width = be32(&data[0..4]) as usize;
                height = be32(&data[4..8]) as usize;
                bit_depth = data[8];
                color_type = data[9];
                if data[10] != 0 || data[11] != 0 {
                    return Err("PNG con método de compresión/filtro no estándar".to_string());
                }
                interlace = data[12];
                have_ihdr = true;
            }
            b"PLTE" => {
                if !len.is_multiple_of(3) {
                    return Err("PLTE de PNG inválida".to_string());
                }
                palette = data
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|rgb| [rgb[0], rgb[1], rgb[2]])
                    .collect();
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        pos = end + 4;
    }
    if !have_ihdr {
        return Err("PNG sin IHDR".to_string());
    }
    if interlace > 1 {
        return Err(format!(
            "PNG: método de entrelazado {} inválido (0 = sin entrelazar, 1 = Adam7)",
            interlace
        ));
    }
    let file_channels: usize = match color_type {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        other => return Err(format!("PNG: tipo de color {} no soportado", other)),
    };
    check_dimensions(width, height, "visión")?;
    let packed = bit_depth < 8 && (color_type == 0 || color_type == 3);
    if bit_depth != 8 && !packed {
        return Err(format!(
            "PNG: profundidad de bits {} no soportada (usá 8 bits)",
            bit_depth
        ));
    }
    let row_bytes = if bit_depth == 8 {
        width * file_channels
    } else {
        (width * bit_depth as usize).div_ceil(8)
    };
    let bpp = if bit_depth == 8 { file_channels } else { 1 };
    let raw = inflate_zlib(&idat)?;
    // Pasadas a desfiltrar: sin entrelazar es una sola con la imagen
    // entera; con Adam7 son 7 sub-imágenes que se esparcen sobre la
    // imagen final. Cada fila se filtra dentro de su propia pasada.
    const ADAM7: [(usize, usize, usize, usize); 7] = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];
    let pass_len = |start: usize, step: usize, total: usize| -> usize {
        if total > start {
            (total - start).div_ceil(step)
        } else {
            0
        }
    };
    let pass_row_bytes = |pw: usize| -> usize {
        if bit_depth == 8 {
            pw * file_channels
        } else {
            (pw * bit_depth as usize).div_ceil(8)
        }
    };
    let mut passes: Vec<(usize, usize, usize, usize, usize, usize)> = Vec::new();
    if interlace == 0 {
        passes.push((0, 0, 1, 1, width, height));
    } else {
        for &(x0, y0, dx, dy) in &ADAM7 {
            passes.push((
                x0,
                y0,
                dx,
                dy,
                pass_len(x0, dx, width),
                pass_len(y0, dy, height),
            ));
        }
    }
    let expected: usize = passes
        .iter()
        .map(|&(_, _, _, _, pw, ph)| (pass_row_bytes(pw) + 1) * ph)
        .sum();
    if raw.len() < expected {
        return Err(format!(
            "PNG: datos de imagen incompletos (se esperaban {} bytes y hay {})",
            expected,
            raw.len()
        ));
    }
    // Desfiltrar cada pasada (None/Sub/Up/Average/Paeth) y esparcirla
    // sobre el buffer completo, que reutiliza la conversión de abajo.
    let mut unfiltered = vec![0u8; row_bytes * height];
    let mut cursor = 0usize;
    for &(x0, y0, dx, dy, pw, ph) in &passes {
        if pw == 0 || ph == 0 {
            continue;
        }
        let p_row_bytes = pass_row_bytes(pw);
        let mut pass_buf = vec![0u8; p_row_bytes * ph];
        for py in 0..ph {
            let row_start = cursor + py * (p_row_bytes + 1);
            let filter = raw[row_start];
            for i in 0..p_row_bytes {
                let left = if i >= bpp {
                    pass_buf[py * p_row_bytes + i - bpp]
                } else {
                    0
                };
                let up = if py == 0 {
                    0
                } else {
                    pass_buf[(py - 1) * p_row_bytes + i]
                };
                let up_left = if py == 0 || i < bpp {
                    0
                } else {
                    pass_buf[(py - 1) * p_row_bytes + i - bpp]
                };
                let pred = match filter {
                    0 => 0,
                    1 => left,
                    2 => up,
                    3 => ((left as u16 + up as u16) / 2) as u8,
                    4 => paeth(left, up, up_left),
                    _ => return Err(format!("PNG: filtro de fila inválido ({})", filter)),
                };
                pass_buf[py * p_row_bytes + i] = raw[row_start + 1 + i].wrapping_add(pred);
            }
        }
        cursor += (p_row_bytes + 1) * ph;
        if bit_depth == 8 {
            for py in 0..ph {
                let y = y0 + py * dy;
                for px in 0..pw {
                    let x = x0 + px * dx;
                    let src = py * p_row_bytes + px * file_channels;
                    let dst = y * row_bytes + x * file_channels;
                    unfiltered[dst..dst + file_channels]
                        .copy_from_slice(&pass_buf[src..src + file_channels]);
                }
            }
        } else {
            let mask = ((1u16 << bit_depth) - 1) as u8;
            for py in 0..ph {
                let y = y0 + py * dy;
                for px in 0..pw {
                    let x = x0 + px * dx;
                    let byte = pass_buf[py * p_row_bytes + (px * bit_depth as usize) / 8];
                    let shift = 8 - bit_depth as usize - (px * bit_depth as usize) % 8;
                    let sample = (byte >> shift) & mask;
                    let at = y * row_bytes + (x * bit_depth as usize) / 8;
                    let full_shift = 8 - bit_depth as usize - (x * bit_depth as usize) % 8;
                    unfiltered[at] =
                        (unfiltered[at] & !(mask << full_shift)) | (sample << full_shift);
                }
            }
        }
    }
    if bit_depth != 8 {
        let maxval = ((1u16 << bit_depth) - 1) as u32;
        let mask = maxval;
        let sample_at = |x: usize, y: usize| -> u32 {
            let byte = unfiltered[y * row_bytes + (x * bit_depth as usize) / 8];
            let shift = 8 - bit_depth as usize - (x * bit_depth as usize) % 8;
            ((byte >> shift) as u32) & mask
        };
        if color_type == 0 {
            let mut data = Vec::with_capacity(width * height);
            for y in 0..height {
                for x in 0..width {
                    data.push((sample_at(x, y) * 255 / maxval) as u8);
                }
            }
            return Ok(Img {
                width,
                height,
                channels: 1,
                data,
                path: None,
            });
        }
        let mut data = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            for x in 0..width {
                let index = sample_at(x, y) as usize;
                let rgb = palette
                    .get(index)
                    .ok_or_else(|| "PNG: índice de paleta fuera de rango".to_string())?;
                data.extend_from_slice(rgb);
            }
        }
        return Ok(Img {
            width,
            height,
            channels: 3,
            data,
            path: None,
        });
    }
    let (channels, data) = match color_type {
        0 => (1, unfiltered),
        2 => (3, unfiltered),
        3 => {
            let mut out = Vec::with_capacity(width * height * 3);
            for &index in &unfiltered {
                let rgb = palette
                    .get(index as usize)
                    .ok_or_else(|| "PNG: índice de paleta fuera de rango".to_string())?;
                out.extend_from_slice(rgb);
            }
            (3, out)
        }
        4 => {
            let mut out = Vec::with_capacity(width * height);
            for pixel in unfiltered.as_chunks::<2>().0 {
                out.push(pixel[0]);
            }
            (1, out)
        }
        _ => {
            let mut out = Vec::with_capacity(width * height * 3);
            for pixel in unfiltered.as_chunks::<4>().0 {
                out.extend_from_slice(&pixel[..3]);
            }
            (3, out)
        }
    };
    Ok(Img {
        width,
        height,
        channels,
        data,
        path: None,
    })
}

fn crc32_png(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b): (u32, u32) = (1, 0);
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn png_chunk(out: &mut Vec<u8>, ctype: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(ctype);
    out.extend_from_slice(data);
    let mut crc_data = Vec::with_capacity(4 + data.len());
    crc_data.extend_from_slice(ctype);
    crc_data.extend_from_slice(data);
    out.extend_from_slice(&crc32_png(&crc_data).to_be_bytes());
}

fn encode_png(img: &Img) -> Vec<u8> {
    let color_type: u8 = if img.channels == 1 { 0 } else { 2 };
    let row_bytes = img.width * img.channels;
    let mut raw: Vec<u8> = Vec::with_capacity((row_bytes + 1) * img.height);
    for row in img.data.chunks_exact(row_bytes) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    // zlib con bloques almacenados (sin comprimir): valido y simple.
    let mut zlib_stream: Vec<u8> = vec![0x78, 0x01];
    if raw.is_empty() {
        zlib_stream.extend_from_slice(&[1, 0, 0, 0xFF, 0xFF]);
    } else {
        let mut chunks = raw.chunks(65535).peekable();
        while let Some(chunk) = chunks.next() {
            let is_last = chunks.peek().is_none();
            zlib_stream.push(if is_last { 1 } else { 0 });
            let len = chunk.len() as u16;
            zlib_stream.extend_from_slice(&len.to_le_bytes());
            zlib_stream.extend_from_slice(&(!len).to_le_bytes());
            zlib_stream.extend_from_slice(chunk);
        }
    }
    zlib_stream.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut out: Vec<u8> = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr: Vec<u8> = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(img.width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(img.height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]);
    png_chunk(&mut out, b"IHDR", &ihdr);
    png_chunk(&mut out, b"IDAT", &zlib_stream);
    png_chunk(&mut out, b"IEND", &[]);
    out
}

// ---------------------------------------------------------------------------
// JPEG baseline (SOF0, Huffman, 8 bits) — decoder propio, sin dependencias.
// Soporta 1 componente (gris) o 3 (YCbCr JFIF o RGB directo), cualquier
// muestreo habitual (4:4:4, 4:2:2, 4:2:0, 4:1:1) e intervalos de reinicio
// (RST). Los JPEG progresivos (SOF2) dan error claro: todavía no.
// ---------------------------------------------------------------------------

const JPEG_ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

struct JpegBits<'a> {
    data: &'a [u8],
    pos: usize,
    cur: u8,
    left: u32,
}

impl<'a> JpegBits<'a> {
    fn next_byte(&mut self) -> Result<u8, String> {
        loop {
            if self.pos >= self.data.len() {
                return Err("JPEG truncado: faltan datos de imagen".to_string());
            }
            let byte = self.data[self.pos];
            if byte != 0xFF {
                self.pos += 1;
                return Ok(byte);
            }
            if self.pos + 1 >= self.data.len() {
                return Err("JPEG truncado: faltan datos de imagen".to_string());
            }
            match self.data[self.pos + 1] {
                0x00 => {
                    self.pos += 2;
                    return Ok(0xFF);
                }
                0xFF => {
                    self.pos += 1; // byte de relleno antes de un marcador
                }
                other => {
                    return Err(format!(
                        "JPEG: marcador inesperado FF{:02X} en medio de los datos de imagen",
                        other
                    ));
                }
            }
        }
    }

    fn bit(&mut self) -> Result<u32, String> {
        if self.left == 0 {
            self.cur = self.next_byte()?;
            self.left = 8;
        }
        self.left -= 1;
        Ok(((self.cur >> self.left) & 1) as u32)
    }

    fn bits(&mut self, count: u32) -> Result<u32, String> {
        let mut value: u32 = 0;
        for _ in 0..count {
            value = (value << 1) | self.bit()?;
        }
        Ok(value)
    }

    fn restart(&mut self, expected: u32) -> Result<(), String> {
        self.left = 0;
        if self.pos >= self.data.len() || self.data[self.pos] != 0xFF {
            return Err("JPEG: se esperaba un marcador de reinicio (RST)".to_string());
        }
        self.pos += 1;
        while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            return Err("JPEG truncado: faltan datos de imagen".to_string());
        }
        let marker = self.data[self.pos];
        self.pos += 1;
        if u32::from(marker) != 0xD0 + expected {
            return Err(format!(
                "JPEG: marcador de reinicio inesperado (se esperaba RST{})",
                expected
            ));
        }
        Ok(())
    }
}

fn jpeg_receive_extend(reader: &mut JpegBits, size: u32) -> Result<i32, String> {
    if size == 0 {
        return Ok(0);
    }
    let value = reader.bits(size)? as i32;
    if value < (1 << (size - 1)) {
        Ok(value - ((1 << size) - 1))
    } else {
        Ok(value)
    }
}

fn jpeg_idct(block: &[f64; 64]) -> [f64; 64] {
    static COSINES: OnceLock<[f64; 64]> = OnceLock::new();
    let cosines = COSINES.get_or_init(|| {
        let mut table = [0.0f64; 64];
        for freq in 0..8 {
            for out in 0..8 {
                table[freq * 8 + out] =
                    (((2 * out + 1) * freq) as f64 * std::f64::consts::PI / 16.0).cos();
            }
        }
        table
    });
    let cu = [
        std::f64::consts::FRAC_1_SQRT_2,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
    ];
    let mut temp = [0.0f64; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for freq in 0..8 {
                sum += cu[freq] * block[y * 8 + freq] * cosines[freq * 8 + x];
            }
            temp[y * 8 + x] = 0.5 * sum;
        }
    }
    let mut out = [0.0f64; 64];
    for x in 0..8 {
        for y in 0..8 {
            let mut sum = 0.0;
            for freq in 0..8 {
                sum += cu[freq] * temp[freq * 8 + x] * cosines[freq * 8 + y];
            }
            out[y * 8 + x] = 0.5 * sum;
        }
    }
    out
}

struct JpegComponent {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    td: usize,
    ta: usize,
    plane: Vec<u8>,
    plane_width: usize,
}

fn jpeg_decode_block(
    reader: &mut JpegBits,
    dc_table: &Huffman,
    ac_table: &Huffman,
    quant: &[i32; 64],
    dc_pred: &mut i32,
) -> Result<[f64; 64], String> {
    let mut block = [0.0f64; 64];
    let size = dc_table.decode_jpeg(reader)?;
    let diff = jpeg_receive_extend(reader, u32::from(size))?;
    *dc_pred = dc_pred.wrapping_add(diff);
    block[0] = *dc_pred as f64 * quant[0] as f64;
    let mut k: usize = 1;
    while k < 64 {
        let rs = ac_table.decode_jpeg(reader)?;
        let run = (rs >> 4) as usize;
        let size = (rs & 0x0F) as u32;
        if size == 0 {
            if run == 15 {
                k += 16;
                continue;
            }
            break;
        }
        k += run;
        if k >= 64 {
            return Err("JPEG: coeficiente AC fuera del bloque".to_string());
        }
        let value = jpeg_receive_extend(reader, size)?;
        block[JPEG_ZIGZAG[k]] = value as f64 * quant[k] as f64;
        k += 1;
    }
    Ok(block)
}

fn be16(bytes: &[u8], at: usize) -> usize {
    ((bytes[at] as usize) << 8) | bytes[at + 1] as usize
}

fn parse_jpeg(bytes: &[u8]) -> Result<Img, String> {
    if !bytes.starts_with(&[0xFF, 0xD8]) {
        return Err("no es un JPEG válido (falta el marcador SOI)".to_string());
    }
    let mut quant_tables: [Option<[i32; 64]>; 4] = [None; 4];
    let mut dc_tables: Vec<Option<Huffman>> = (0..4).map(|_| None).collect();
    let mut ac_tables: Vec<Option<Huffman>> = (0..4).map(|_| None).collect();
    let mut restart_interval: usize = 0;
    let mut width: usize = 0;
    let mut height: usize = 0;
    let mut components: Vec<JpegComponent> = Vec::new();
    let mut pos: usize = 2;
    loop {
        while pos < bytes.len() && bytes[pos] != 0xFF {
            pos += 1;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            return Err("JPEG truncado: falta el marcador de fin de imagen".to_string());
        }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0x00 || marker == 0xD8 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if marker == 0xD9 {
            return Err("JPEG sin imagen: falta el frame (SOF) o el scan (SOS)".to_string());
        }
        if pos + 2 > bytes.len() {
            return Err("JPEG truncado: falta el largo de un segmento".to_string());
        }
        let seg_len = be16(bytes, pos);
        if seg_len < 2 || pos + seg_len > bytes.len() {
            return Err("JPEG truncado: segmento fuera del archivo".to_string());
        }
        let seg = &bytes[pos + 2..pos + seg_len];
        match marker {
            0xDB => {
                let mut at = 0usize;
                while at < seg.len() {
                    let pq = seg[at] >> 4;
                    let tq = (seg[at] & 0x0F) as usize;
                    at += 1;
                    if tq > 3 {
                        return Err(format!("JPEG: tabla de cuantización {} inválida", tq));
                    }
                    let mut table = [0i32; 64];
                    if pq == 0 {
                        if at + 64 > seg.len() {
                            return Err("JPEG truncado: tabla de cuantización".to_string());
                        }
                        for slot in table.iter_mut() {
                            *slot = seg[at] as i32;
                            at += 1;
                        }
                    } else if pq == 1 {
                        if at + 128 > seg.len() {
                            return Err("JPEG truncado: tabla de cuantización".to_string());
                        }
                        for slot in table.iter_mut() {
                            *slot = be16(seg, at) as i32;
                            at += 2;
                        }
                    } else {
                        return Err("JPEG: precisión de cuantización inválida".to_string());
                    }
                    quant_tables[tq] = Some(table);
                }
            }
            0xC4 => {
                let mut at = 0usize;
                while at < seg.len() {
                    let class = seg[at] >> 4;
                    let th = (seg[at] & 0x0F) as usize;
                    at += 1;
                    if th > 3 || at + 16 > seg.len() {
                        return Err("JPEG: tabla Huffman inválida".to_string());
                    }
                    let counts = &seg[at..at + 16];
                    at += 16;
                    let total: usize = counts.iter().map(|&c| c as usize).sum();
                    if at + total > seg.len() {
                        return Err("JPEG truncado: tabla Huffman".to_string());
                    }
                    let symbols = &seg[at..at + total];
                    at += total;
                    // El orden de los símbolos dentro de cada longitud
                    // es el del DHT y manda en la asignación de códigos
                    // (no reconstruir desde longitudes por símbolo).
                    let mut counts17 = [0u16; 17];
                    for len in 1..=16usize {
                        counts17[len] = counts[len - 1] as u16;
                    }
                    let symbols16: Vec<u16> = symbols.iter().map(|&s| s as u16).collect();
                    let table = Huffman::from_counts_symbols(&counts17, &symbols16)
                        .map_err(|e| format!("JPEG: tabla Huffman inválida ({})", e))?;
                    match class {
                        0 => dc_tables[th] = Some(table),
                        1 => ac_tables[th] = Some(table),
                        _ => return Err("JPEG: clase de tabla Huffman inválida".to_string()),
                    }
                }
            }
            0xC0 => {
                if seg.len() < 6 {
                    return Err("JPEG truncado: frame (SOF0)".to_string());
                }
                if seg[0] != 8 {
                    return Err(format!(
                        "JPEG: precisión {} no soportada (usá 8 bits)",
                        seg[0]
                    ));
                }
                height = be16(seg, 1);
                width = be16(seg, 3);
                let count = seg[5] as usize;
                if count != 1 && count != 3 {
                    return Err(format!(
                        "JPEG: {} componentes no soportado (usá gris de 1 o YCbCr de 3)",
                        count
                    ));
                }
                if seg.len() < 6 + 3 * count {
                    return Err("JPEG truncado: componentes del frame".to_string());
                }
                check_dimensions(width, height, "visión")?;
                components.clear();
                for i in 0..count {
                    let at = 6 + 3 * i;
                    let (h, v) = ((seg[at + 1] >> 4) as usize, (seg[at + 1] & 0x0F) as usize);
                    if !(1..=4).contains(&h) || !(1..=4).contains(&v) {
                        return Err("JPEG: factor de muestreo inválido".to_string());
                    }
                    if (seg[at + 2] & 0x0F) > 3 {
                        return Err("JPEG: tabla de cuantización inválida en el frame".to_string());
                    }
                    components.push(JpegComponent {
                        id: seg[at],
                        h,
                        v,
                        tq: (seg[at + 2] & 0x0F) as usize,
                        td: 0,
                        ta: 0,
                        plane: Vec::new(),
                        plane_width: 0,
                    });
                }
            }
            0xC2 => {
                return Err(
                    "JPEG progresivo todavía no soportado (usá baseline secuencial)".to_string(),
                );
            }
            0xC1 | 0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                return Err(format!(
                    "JPEG: tipo de frame FF{:02X} no soportado (solo baseline SOF0)",
                    marker
                ));
            }
            0xDD => {
                if seg.len() >= 2 {
                    restart_interval = be16(seg, 0);
                }
            }
            0xDA => {
                return jpeg_decode_scan(
                    bytes,
                    pos + seg_len,
                    seg,
                    width,
                    height,
                    &mut components,
                    &quant_tables,
                    &dc_tables,
                    &ac_tables,
                    restart_interval,
                );
            }
            _ => {}
        }
        pos += seg_len;
    }
}

#[allow(clippy::too_many_arguments)]
fn jpeg_decode_scan(
    bytes: &[u8],
    data_start: usize,
    seg: &[u8],
    width: usize,
    height: usize,
    components: &mut [JpegComponent],
    quant_tables: &[Option<[i32; 64]>; 4],
    dc_tables: &[Option<Huffman>],
    ac_tables: &[Option<Huffman>],
    restart_interval: usize,
) -> Result<Img, String> {
    if components.is_empty() || seg.is_empty() {
        return Err("JPEG: scan (SOS) sin frame (SOF) previo".to_string());
    }
    let scan_count = seg[0] as usize;
    if scan_count != components.len() {
        return Err(format!(
            "JPEG: el scan tiene {} componentes y el frame {}",
            scan_count,
            components.len()
        ));
    }
    if seg.len() < 1 + 2 * scan_count + 3 {
        return Err("JPEG truncado: cabecera del scan".to_string());
    }
    let mut scan_order: Vec<usize> = Vec::with_capacity(scan_count);
    for i in 0..scan_count {
        let id = seg[1 + 2 * i];
        let tables = seg[2 + 2 * i];
        let index = components
            .iter()
            .position(|comp| comp.id == id)
            .ok_or_else(|| format!("JPEG: componente {} del scan no está en el frame", id))?;
        let (td, ta) = ((tables >> 4) as usize, (tables & 0x0F) as usize);
        if td > 3 || ta > 3 {
            return Err("JPEG: tabla Huffman del scan inválida".to_string());
        }
        components[index].td = td;
        components[index].ta = ta;
        scan_order.push(index);
    }
    let head = 1 + 2 * scan_count;
    if seg[head] != 0 || seg[head + 1] != 63 || seg[head + 2] != 0 {
        return Err("JPEG: scan secuencial no estándar (se esperaba Ss=0, Se=63)".to_string());
    }
    for &index in &scan_order {
        let comp = &components[index];
        if quant_tables[comp.tq].is_none() {
            return Err(format!("JPEG: falta la tabla de cuantización {}", comp.tq));
        }
        if dc_tables[comp.td].is_none() || ac_tables[comp.ta].is_none() {
            return Err("JPEG: falta una tabla Huffman usada por el scan".to_string());
        }
    }
    let hmax = components.iter().map(|c| c.h).max().unwrap_or(1);
    let vmax = components.iter().map(|c| c.v).max().unwrap_or(1);
    let mcus_x = width.div_ceil(hmax * 8);
    let mcus_y = height.div_ceil(vmax * 8);
    for comp in components.iter_mut() {
        comp.plane_width = mcus_x * comp.h * 8;
        let plane_height = mcus_y * comp.v * 8;
        let total = comp
            .plane_width
            .checked_mul(plane_height)
            .ok_or_else(|| "JPEG: imagen demasiado grande".to_string())?;
        comp.plane = vec![0u8; total];
    }
    let mut reader = JpegBits {
        data: bytes,
        pos: data_start,
        cur: 0,
        left: 0,
    };
    let mut dc_pred = [0i32; 4];
    let mut next_rst: u32 = 0;
    let total_mcus = mcus_x * mcus_y;
    for mcu in 0..total_mcus {
        if restart_interval > 0 && mcu > 0 && mcu % restart_interval == 0 {
            reader.restart(next_rst)?;
            next_rst = (next_rst + 1) % 8;
            dc_pred = [0; 4];
        }
        let mcu_x = mcu % mcus_x;
        let mcu_y = mcu / mcus_x;
        for &index in &scan_order {
            let (h, v, tq, td, ta) = {
                let comp = &components[index];
                (comp.h, comp.v, comp.tq, comp.td, comp.ta)
            };
            let quant = quant_tables[tq]
                .as_ref()
                .ok_or_else(|| format!("JPEG: falta la tabla de cuantización {}", tq))?;
            let dc_table = dc_tables[td]
                .as_ref()
                .ok_or_else(|| format!("JPEG: falta la tabla Huffman DC {}", td))?;
            let ac_table = ac_tables[ta]
                .as_ref()
                .ok_or_else(|| format!("JPEG: falta la tabla Huffman AC {}", ta))?;
            for by in 0..v {
                for bx in 0..h {
                    let coeffs = jpeg_decode_block(
                        &mut reader,
                        dc_table,
                        ac_table,
                        quant,
                        &mut dc_pred[index],
                    )?;
                    let samples = jpeg_idct(&coeffs);
                    let comp = &mut components[index];
                    let origin_x = (mcu_x * h + bx) * 8;
                    let origin_y = (mcu_y * v + by) * 8;
                    for y in 0..8 {
                        for x in 0..8 {
                            let value = (samples[y * 8 + x].round() + 128.0).clamp(0.0, 255.0);
                            comp.plane[(origin_y + y) * comp.plane_width + origin_x + x] =
                                value as u8;
                        }
                    }
                }
            }
        }
    }
    let sample_at = |index: usize, x: usize, y: usize| -> u8 {
        let comp = &components[index];
        let cx = (x * comp.h / hmax).min(comp.plane_width - 1);
        let cy = y * comp.v / vmax;
        comp.plane[cy * comp.plane_width + cx]
    };
    if components.len() == 1 {
        let mut data = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                data.push(sample_at(0, x, y));
            }
        }
        return Ok(Img {
            width,
            height,
            channels: 1,
            data,
            path: None,
        });
    }
    let rgb_direct =
        components[0].id == b'R' && components[1].id == b'G' && components[2].id == b'B';
    let mut data = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let first = sample_at(0, x, y) as f64;
            let second = sample_at(1, x, y) as f64;
            let third = sample_at(2, x, y) as f64;
            if rgb_direct {
                data.push(first as u8);
                data.push(second as u8);
                data.push(third as u8);
            } else {
                let cb = second - 128.0;
                let cr = third - 128.0;
                let r = (first + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
                let g = (first - 0.344136 * cb - 0.714136 * cr)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                let b = (first + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
                data.extend_from_slice(&[r, g, b]);
            }
        }
    }
    Ok(Img {
        width,
        height,
        channels: 3,
        data,
        path: None,
    })
}

fn decode(bytes: &[u8]) -> Result<Img, String> {
    if bytes.starts_with(&[0xFF, 0xD8]) {
        parse_jpeg(bytes)
    } else if bytes.starts_with(b"\x89PNG") {
        parse_png(bytes)
    } else if bytes.starts_with(b"BM") {
        parse_bmp(bytes)
    } else if bytes.starts_with(b"P6")
        || bytes.starts_with(b"P5")
        || bytes.starts_with(b"P3")
        || bytes.starts_with(b"P2")
    {
        parse_netpbm(bytes)
    } else {
        Err(
            "formato de imagen no soportado (soportados: BMP sin comprimir, PPM/PGM, PNG 8 bits y JPEG baseline)"
                .to_string(),
        )
    }
}

// ---------------------------------------------------------------------------
// Codificación: PPM/PGM y BMP de 24 bits
// ---------------------------------------------------------------------------

fn encode_netpbm(img: &Img) -> Vec<u8> {
    let magic = if img.channels == 1 { "P5" } else { "P6" };
    let mut out = format!("{}\n{} {}\n255\n", magic, img.width, img.height).into_bytes();
    out.extend_from_slice(&img.data);
    out
}

fn encode_bmp(img: &Img) -> Vec<u8> {
    let rgb = if img.channels == 3 {
        img.data.clone()
    } else {
        let mut out = vec![0u8; img.data.len() * 3];
        for (gray, pixel) in img.data.iter().zip(out.as_chunks_mut::<3>().0.iter_mut()) {
            pixel[0] = *gray;
            pixel[1] = *gray;
            pixel[2] = *gray;
        }
        out
    };
    let stride = ((24 * img.width).div_ceil(32)) * 4;
    let image_size = (stride * img.height) as u32;
    let file_size = 54 + image_size;
    let mut out = Vec::with_capacity(file_size as usize);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&file_size.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes()); // offset de datos
    out.extend_from_slice(&40u32.to_le_bytes()); // tamaño DIB
    out.extend_from_slice(&(img.width as i32).to_le_bytes());
    out.extend_from_slice(&(img.height as i32).to_le_bytes()); // positivo: de abajo hacia arriba
    out.extend_from_slice(&1u16.to_le_bytes()); // planos
    out.extend_from_slice(&24u16.to_le_bytes()); // bits por píxel
    out.extend_from_slice(&0u32.to_le_bytes()); // sin compresión
    out.extend_from_slice(&image_size.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes()); // ppm horizontales (~72 dpi)
    out.extend_from_slice(&2835i32.to_le_bytes()); // ppm verticales
    out.extend_from_slice(&0u32.to_le_bytes()); // colores usados
    out.extend_from_slice(&0u32.to_le_bytes()); // colores importantes
    let padding = stride - img.width * 3;
    for row in (0..img.height).rev() {
        for x in 0..img.width {
            let src = (row * img.width + x) * 3;
            out.push(rgb[src + 2]); // B
            out.push(rgb[src + 1]); // G
            out.push(rgb[src]); // R
        }
        out.extend(std::iter::repeat_n(0u8, padding));
    }
    out
}

fn encode_for_path(img: &Img, path: &str) -> Result<Vec<u8>, String> {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".bmp") {
        Ok(encode_bmp(img))
    } else if lower.ends_with(".png") {
        Ok(encode_png(img))
    } else if lower.ends_with(".ppm") || lower.ends_with(".pgm") || lower.ends_with(".pnm") {
        Ok(encode_netpbm(img))
    } else {
        Err(format!(
            "extensión no soportada en '{}' (usá .bmp, .ppm, .pgm o .png)",
            path
        ))
    }
}

fn save_to_path(img: &Img, path: &str) -> Result<(), String> {
    let bytes = encode_for_path(img, path)?;
    std::fs::write(path, bytes)
        .map_err(|e| format!("vision.save: no se pudo escribir '{}': {}", path, e))
}

// ---------------------------------------------------------------------------
// Operaciones puras sobre Img
// ---------------------------------------------------------------------------

fn luminance(img: &Img) -> Vec<u8> {
    if img.channels == 1 {
        return img.data.clone();
    }
    let mut out = Vec::with_capacity(img.pixels());
    for pixel in img.data.as_chunks::<3>().0 {
        let value = 0.299 * pixel[0] as f64 + 0.587 * pixel[1] as f64 + 0.114 * pixel[2] as f64;
        out.push(value.round().clamp(0.0, 255.0) as u8);
    }
    out
}

fn to_grayscale(img: &Img) -> Img {
    Img {
        width: img.width,
        height: img.height,
        channels: 1,
        data: luminance(img),
        path: None,
    }
}

fn to_rgb(img: &Img) -> Img {
    if img.channels == 3 {
        return Img {
            path: None,
            ..img.clone()
        };
    }
    let mut data = Vec::with_capacity(img.data.len() * 3);
    for &value in &img.data {
        data.extend_from_slice(&[value, value, value]);
    }
    Img {
        width: img.width,
        height: img.height,
        channels: 3,
        data,
        path: None,
    }
}

fn resize(img: &Img, new_width: usize, new_height: usize) -> Img {
    let channels = img.channels;
    let mut data = vec![0u8; new_width * new_height * channels];
    for y in 0..new_height {
        let src_y = y * img.height / new_height;
        for x in 0..new_width {
            let src_x = x * img.width / new_width;
            let src = img.index(src_x, src_y);
            let dst = (y * new_width + x) * channels;
            data[dst..dst + channels].copy_from_slice(&img.data[src..src + channels]);
        }
    }
    Img {
        width: new_width,
        height: new_height,
        channels,
        data,
        path: None,
    }
}

fn crop(img: &Img, x: usize, y: usize, width: usize, height: usize) -> Result<Img, String> {
    if width == 0 || height == 0 {
        return Err(format!(
            "vision.crop: ancho y alto deben ser mayores que cero (se obtuvo {}x{})",
            width, height
        ));
    }
    if x >= img.width || y >= img.height || x + width > img.width || y + height > img.height {
        return Err(format!(
            "vision.crop: el recorte (x={}, y={}, {}x{}) se sale de la imagen {}x{}",
            x, y, width, height, img.width, img.height
        ));
    }
    let channels = img.channels;
    let mut data = Vec::with_capacity(width * height * channels);
    for row in y..y + height {
        let start = img.index(x, row);
        data.extend_from_slice(&img.data[start..start + width * channels]);
    }
    Ok(Img {
        width,
        height,
        channels,
        data,
        path: None,
    })
}

fn flip_h(img: &Img) -> Img {
    let channels = img.channels;
    let mut data = vec![0u8; img.data.len()];
    for y in 0..img.height {
        for x in 0..img.width {
            let src = img.index(x, y);
            let dst = img.index(img.width - 1 - x, y);
            data[dst..dst + channels].copy_from_slice(&img.data[src..src + channels]);
        }
    }
    Img {
        path: None,
        data,
        ..img.clone()
    }
}

fn flip_v(img: &Img) -> Img {
    let channels = img.channels;
    let mut data = vec![0u8; img.data.len()];
    for y in 0..img.height {
        for x in 0..img.width {
            let src = img.index(x, y);
            let dst = img.index(x, img.height - 1 - y);
            data[dst..dst + channels].copy_from_slice(&img.data[src..src + channels]);
        }
    }
    Img {
        path: None,
        data,
        ..img.clone()
    }
}

/// Rota `quarter` vueltas de 90° en sentido horario (0..3, ya
/// normalizado por el llamador). 1 cuarto = 90° horarios.
fn rotate_quarter(img: &Img, quarter: u32) -> Img {
    let channels = img.channels;
    let quarter = quarter % 4;
    if quarter == 0 {
        return Img {
            path: None,
            ..img.clone()
        };
    }
    let (out_w, out_h) = if quarter == 2 {
        (img.width, img.height)
    } else {
        (img.height, img.width)
    };
    let mut data = vec![0u8; img.data.len()];
    for y in 0..img.height {
        for x in 0..img.width {
            let (dx, dy) = match quarter {
                1 => (img.height - 1 - y, x),
                2 => (img.width - 1 - x, img.height - 1 - y),
                _ => (y, img.width - 1 - x),
            };
            let src = img.index(x, y);
            let dst = (dy * out_w + dx) * channels;
            data[dst..dst + channels].copy_from_slice(&img.data[src..src + channels]);
        }
    }
    Img {
        width: out_w,
        height: out_h,
        channels,
        data,
        path: None,
    }
}

fn invert(img: &Img) -> Img {
    Img {
        path: None,
        data: img.data.iter().map(|v| 255 - v).collect(),
        ..img.clone()
    }
}

/// Contraste alrededor del promedio de grises de la imagen:
/// `v' = promedio + (v - promedio) * factor`, recortado a 0..255.
fn adjust_contrast(img: &Img, factor: f64) -> Img {
    if img.data.is_empty() {
        return Img {
            path: None,
            ..img.clone()
        };
    }
    let (sum, count) = if img.channels == 1 {
        (
            img.data.iter().map(|&v| v as f64).sum::<f64>(),
            img.data.len() as f64,
        )
    } else {
        let mut sum = 0.0f64;
        let mut count = 0.0f64;
        for px in img.data.chunks_exact(img.channels) {
            let gray = 0.299 * px[0] as f64 + 0.587 * px[1] as f64 + 0.114 * px[2] as f64;
            sum += gray;
            count += 1.0;
        }
        (sum, count)
    };
    let mean = sum / count.max(1.0);
    let data = img
        .data
        .iter()
        .map(|&v| {
            let adjusted = mean + (v as f64 - mean) * factor;
            adjusted.round().clamp(0.0, 255.0) as u8
        })
        .collect();
    Img {
        path: None,
        data,
        ..img.clone()
    }
}

fn adjust_brightness(img: &Img, factor: f64) -> Img {
    let data = img
        .data
        .iter()
        .map(|&v| (v as f64 * factor).round().clamp(0.0, 255.0) as u8)
        .collect();
    Img {
        path: None,
        data,
        ..img.clone()
    }
}

fn blur(img: &Img, radius: usize) -> Img {
    if radius == 0 {
        return Img {
            path: None,
            ..img.clone()
        };
    }
    let (w, h, channels) = (img.width, img.height, img.channels);
    // Pasada horizontal con sumas prefijas (la ventana se achica en los bordes).
    let mut tmp = vec![0u8; img.data.len()];
    let mut prefix = vec![0u64; w + 1];
    for y in 0..h {
        for c in 0..channels {
            prefix[0] = 0;
            for x in 0..w {
                prefix[x + 1] = prefix[x] + img.data[(y * w + x) * channels + c] as u64;
            }
            for x in 0..w {
                let x0 = x.saturating_sub(radius);
                let x1 = x.saturating_add(radius).min(w - 1);
                let sum = prefix[x1 + 1] - prefix[x0];
                let count = (x1 - x0 + 1) as u64;
                tmp[(y * w + x) * channels + c] = ((sum + count / 2) / count) as u8;
            }
        }
    }
    // Pasada vertical, igual.
    let mut data = vec![0u8; img.data.len()];
    let mut prefix = vec![0u64; h + 1];
    for x in 0..w {
        for c in 0..channels {
            prefix[0] = 0;
            for y in 0..h {
                prefix[y + 1] = prefix[y] + tmp[(y * w + x) * channels + c] as u64;
            }
            for y in 0..h {
                let y0 = y.saturating_sub(radius);
                let y1 = y.saturating_add(radius).min(h - 1);
                let sum = prefix[y1 + 1] - prefix[y0];
                let count = (y1 - y0 + 1) as u64;
                data[(y * w + x) * channels + c] = ((sum + count / 2) / count) as u8;
            }
        }
    }
    Img {
        width: w,
        height: h,
        channels,
        data,
        path: None,
    }
}

fn sobel_magnitudes(gray: &[u8], width: usize, height: usize) -> Vec<u8> {
    let at = |x: usize, y: usize| gray[y * width + x] as i32;
    let mut out = vec![0u8; width * height];
    for y in 0..height {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(height - 1);
        for x in 0..width {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(width - 1);
            let gx =
                -at(xm, ym) - 2 * at(xm, y) - at(xm, yp) + at(xp, ym) + 2 * at(xp, y) + at(xp, yp);
            let gy =
                -at(xm, ym) - 2 * at(x, ym) - at(xp, ym) + at(xm, yp) + 2 * at(x, yp) + at(xp, yp);
            let mag = ((gx * gx + gy * gy) as f64).sqrt();
            out[y * width + x] = mag.min(255.0) as u8;
        }
    }
    out
}

fn to_edges(img: &Img) -> Img {
    let gray = luminance(img);
    Img {
        width: img.width,
        height: img.height,
        channels: 1,
        data: sobel_magnitudes(&gray, img.width, img.height),
        path: None,
    }
}

fn channel_means(img: &Img) -> Vec<f64> {
    let count = img.pixels().max(1) as f64;
    let mut sums = vec![0f64; img.channels];
    for pixel in img.data.chunks_exact(img.channels) {
        for (sum, &value) in sums.iter_mut().zip(pixel.iter()) {
            *sum += value as f64;
        }
    }
    sums.iter().map(|sum| sum / count).collect()
}

fn color_name(r: f64, g: f64, b: f64) -> &'static str {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    if max - min < 20.0 {
        return if max <= 50.0 {
            "negro"
        } else if max >= 205.0 {
            "blanco"
        } else if max < 110.0 {
            "gris oscuro"
        } else if max < 180.0 {
            "gris"
        } else {
            "gris claro"
        };
    }
    // Un canal claramente arriba de los otros dos.
    if r >= g + 25.0 && r >= b + 25.0 {
        return if g >= b + 20.0 && g > 90.0 {
            "naranja"
        } else {
            "rojo"
        };
    }
    if g >= r + 25.0 && g >= b + 25.0 {
        return if b >= r + 20.0 && b > 90.0 {
            "cian"
        } else {
            "verde"
        };
    }
    if b >= r + 25.0 && b >= g + 25.0 {
        return if r >= g + 20.0 && r > 90.0 {
            "magenta"
        } else {
            "azul"
        };
    }
    // Dos canales arriba: mezcla de dos primarios.
    if g >= b && r >= b {
        "amarillo"
    } else if r >= g && b >= g {
        "magenta"
    } else {
        "cian"
    }
}

struct Stats {
    means: Vec<f64>,
    brightness: f64,
    dominant: String,
    edge_density: f64,
}

type BucketAcc = (f64, f64, f64, u64);

fn compute_stats(img: &Img) -> Stats {
    let means = channel_means(img);
    let gray = luminance(img);
    let brightness =
        gray.iter().map(|&v| v as f64).sum::<f64>() / (img.pixels().max(1) as f64 * 255.0);

    // Color predominante: cubeta más frecuente (4 niveles por canal) y su promedio.
    let mut buckets: HashMap<(u8, u8, u8), BucketAcc> = HashMap::new();
    if img.channels == 1 {
        for &value in &img.data {
            let entry = buckets
                .entry((value / 64, value / 64, value / 64))
                .or_default();
            entry.0 += value as f64;
            entry.1 += value as f64;
            entry.2 += value as f64;
            entry.3 += 1;
        }
    } else {
        for pixel in img.data.as_chunks::<3>().0 {
            let key = (pixel[0] / 64, pixel[1] / 64, pixel[2] / 64);
            let entry = buckets.entry(key).or_default();
            entry.0 += pixel[0] as f64;
            entry.1 += pixel[1] as f64;
            entry.2 += pixel[2] as f64;
            entry.3 += 1;
        }
    }
    let dominant = buckets
        .values()
        .max_by_key(|entry| entry.3)
        .map(|(r, g, b, n)| {
            let n = *n as f64;
            color_name(r / n, g / n, b / n).to_string()
        })
        .unwrap_or_else(|| "gris".to_string());

    let magnitudes = sobel_magnitudes(&gray, img.width, img.height);
    let strong = magnitudes.iter().filter(|&&m| m > 64).count();
    let edge_density = strong as f64 / img.pixels().max(1) as f64;

    Stats {
        means,
        brightness,
        dominant,
        edge_density,
    }
}

fn brightness_word(brightness: f64) -> &'static str {
    if brightness < 0.25 {
        "oscura"
    } else if brightness < 0.55 {
        "media"
    } else if brightness < 0.85 {
        "clara"
    } else {
        "muy clara"
    }
}

fn edge_word(density: f64) -> &'static str {
    if density < 0.02 {
        "pocos bordes (imagen suave)"
    } else if density < 0.12 {
        "bordes moderados"
    } else {
        "muchos bordes (imagen con detalle)"
    }
}

fn describe_text(img: &Img, stats: &Stats) -> String {
    let source = match &img.path {
        Some(path) => format!("'{}'", path),
        None => "en memoria".to_string(),
    };
    let kind = if img.channels == 1 {
        "escala de grises"
    } else {
        "color (RGB)"
    };
    let level = if stats.brightness < 0.25 {
        "bajo"
    } else if stats.brightness < 0.55 {
        "medio"
    } else {
        "alto"
    };
    format!(
        "Imagen {} de {}x{} píxeles, {}: brillo {} ({}), color predominante: {}, {}.",
        source,
        img.width,
        img.height,
        kind,
        level,
        brightness_word(stats.brightness),
        stats.dominant,
        edge_word(stats.edge_density)
    )
}

fn stats_model(img: &Img, stats: &Stats) -> Value {
    let (red, green, blue) = if img.channels == 1 {
        (stats.means[0], stats.means[0], stats.means[0])
    } else {
        (stats.means[0], stats.means[1], stats.means[2])
    };
    Value::Model(vec![
        ("ancho".to_string(), Value::Number(img.width as i64)),
        ("alto".to_string(), Value::Number(img.height as i64)),
        ("canales".to_string(), Value::Number(img.channels as i64)),
        ("brillo".to_string(), Value::Decimal(stats.brightness)),
        (
            "brillo_texto".to_string(),
            Value::Str(brightness_word(stats.brightness).to_string()),
        ),
        (
            "color_dominante".to_string(),
            Value::Str(stats.dominant.clone()),
        ),
        ("rojo".to_string(), Value::Decimal(red)),
        ("verde".to_string(), Value::Decimal(green)),
        ("azul".to_string(), Value::Decimal(blue)),
        (
            "es_oscura".to_string(),
            Value::Bool(stats.brightness < 0.25),
        ),
        ("bordes".to_string(), Value::Decimal(stats.edge_density)),
        (
            "ruta".to_string(),
            Value::Str(img.path.clone().unwrap_or_default()),
        ),
    ])
}

fn image_tensor(img: &Img, normalized: bool) -> Result<Value, String> {
    let divisor = if normalized { 255.0 } else { 1.0 };
    let data: Vec<f64> = img.data.iter().map(|&v| v as f64 / divisor).collect();
    let tensor = Tensor::new(data, vec![img.height, img.width, img.channels])
        .map_err(|e| format!("vision.tensor: {}", e))?;
    Ok(Value::Tensor(tensor))
}

fn histogram_tensor(img: &Img) -> Result<Value, String> {
    let gray = luminance(img);
    let mut bins = vec![0f64; 16];
    for &value in &gray {
        let bin = ((value as usize * 16) / 256).min(15);
        bins[bin] += 1.0;
    }
    let tensor = Tensor::new(bins, vec![16]).map_err(|e| format!("vision.histogram: {}", e))?;
    Ok(Value::Tensor(tensor))
}

// ---------------------------------------------------------------------------
// Video en vivo (`live.on`): frames como Value::Image
// ---------------------------------------------------------------------------
//
// Tres fuentes, un mismo handle (`Value::LiveVideo(id)`):
// - carpeta de imágenes (o lista de rutas, o una imagen suelta): se
//   decodifica cada archivo al pedir el frame;
// - AVI MJPEG o DIB sin comprimir: parseo RIFF propio, reutilizando el
//   decoder JPEG de esta librería;
// - cualquier otro contenedor (mp4, mov, mkv…): streaming con el
//   `ffmpeg` del PATH (`-f rawvideo -pix_fmt rgb24`), frame a frame
//   sin volcar todo a disco. Si no hay ffmpeg, error claro al abrir.

static LIVE_REGISTRY: OnceLock<Mutex<HashMap<usize, LiveVideo>>> = OnceLock::new();
static NEXT_LIVE_ID: AtomicUsize = AtomicUsize::new(1);

#[derive(Clone, Debug)]
struct AviFrame {
    offset: u64,
    len: u32,
    stream: u32,
    kind: AviFrameKind,
}

#[derive(Clone, Debug)]
enum AviFrameKind {
    Jpeg,
    Dib,
}

#[derive(Clone, Debug)]
struct DibInfo {
    width: i32,
    height: i32, // con signo: negativo = de arriba hacia abajo
    bpp: u16,
}

enum LiveSource {
    Frames {
        paths: Vec<PathBuf>,
        pos: usize,
    },
    Avi {
        file: std::fs::File,
        frames: Vec<AviFrame>,
        dib: Option<DibInfo>,
        pos: usize,
    },
    Ffmpeg {
        path: PathBuf,
        child: Option<Child>,
        reader: Option<Box<dyn Read + Send>>,
        width: usize,
        height: usize,
        total: Option<usize>,
        pos: usize,
        eof: bool,
    },
}

impl LiveSource {
    fn total(&self) -> Option<usize> {
        match self {
            LiveSource::Frames { paths, .. } => Some(paths.len()),
            LiveSource::Avi { frames, .. } => Some(frames.len()),
            LiveSource::Ffmpeg { total, .. } => *total,
        }
    }

    fn next_img(&mut self) -> Result<Option<Img>, String> {
        match self {
            LiveSource::Frames { paths, pos } => {
                if *pos >= paths.len() {
                    return Ok(None);
                }
                let path = &paths[*pos];
                let bytes = std::fs::read(path).map_err(|e| {
                    format!(
                        "live.on: no se pudo leer el frame {} ('{}'): {}",
                        *pos + 1,
                        path.display(),
                        e
                    )
                })?;
                let mut img = decode(&bytes).map_err(|e| {
                    format!("live.on: frame {} de '{}': {}", *pos + 1, path.display(), e)
                })?;
                img.path = Some(path.display().to_string());
                *pos += 1;
                Ok(Some(img))
            }
            LiveSource::Avi {
                file,
                frames,
                dib,
                pos,
            } => {
                if *pos >= frames.len() {
                    return Ok(None);
                }
                let frame = frames[*pos].clone();
                let mut bytes = vec![0u8; frame.len as usize];
                file.seek(SeekFrom::Start(frame.offset)).map_err(|e| {
                    format!(
                        "live.on: error buscando el frame {} del AVI: {}",
                        *pos + 1,
                        e
                    )
                })?;
                file.read_exact(&mut bytes)
                    .map_err(|e| format!("live.on: frame {} del AVI truncado: {}", *pos + 1, e))?;
                let img = match frame.kind {
                    AviFrameKind::Jpeg => parse_jpeg(&bytes).map_err(|e| {
                        format!("live.on: frame {} del AVI (JPEG): {}", *pos + 1, e)
                    })?,
                    AviFrameKind::Dib => {
                        let info = dib.clone().ok_or_else(|| {
                            "live.on: frame DIB sin información de formato del AVI".to_string()
                        })?;
                        decode_dib_frame(&bytes, &info).map_err(|e| {
                            format!("live.on: frame {} del AVI (DIB): {}", *pos + 1, e)
                        })?
                    }
                };
                *pos += 1;
                Ok(Some(img))
            }
            LiveSource::Ffmpeg {
                path,
                reader,
                width,
                height,
                pos,
                eof,
                ..
            } => {
                if *eof {
                    return Ok(None);
                }
                let frame_size = (*width) * (*height) * 3;
                let mut buf = vec![0u8; frame_size];
                let mut filled = 0usize;
                let reader = match reader.as_mut() {
                    Some(reader) => reader,
                    None => {
                        *eof = true;
                        return Ok(None);
                    }
                };
                while filled < frame_size {
                    match reader.read(&mut buf[filled..]) {
                        Ok(0) => break,
                        Ok(n) => filled += n,
                        Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(e) => {
                            return Err(format!(
                                "live.on: error leyendo el frame {} de '{}': {}",
                                *pos + 1,
                                path.display(),
                                e
                            ))
                        }
                    }
                }
                if filled == 0 {
                    *eof = true;
                    return Ok(None);
                }
                if filled < frame_size {
                    *eof = true;
                    return Err(format!(
                        "live.on: frame {} de '{}' truncado ({} de {} bytes)",
                        *pos + 1,
                        path.display(),
                        filled,
                        frame_size
                    ));
                }
                *pos += 1;
                Ok(Some(Img {
                    width: *width,
                    height: *height,
                    channels: 3,
                    data: buf,
                    path: Some(path.display().to_string()),
                }))
            }
        }
    }

    fn rewind(&mut self) -> Result<(), String> {
        match self {
            LiveSource::Frames { pos, .. } | LiveSource::Avi { pos, .. } => {
                *pos = 0;
                Ok(())
            }
            LiveSource::Ffmpeg {
                path,
                child,
                reader,
                pos,
                eof,
                ..
            } => {
                if let Some(mut old) = child.take() {
                    let _ = old.kill();
                    let _ = old.wait();
                }
                *reader = None;
                let (new_child, new_reader) = spawn_ffmpeg(path)?;
                *child = Some(new_child);
                *reader = Some(new_reader);
                *pos = 0;
                *eof = false;
                Ok(())
            }
        }
    }

    fn close_child(&mut self) {
        if let LiveSource::Ffmpeg {
            child, reader, eof, ..
        } = self
        {
            if let Some(mut proc) = child.take() {
                let _ = proc.kill();
                let _ = proc.wait();
            }
            *reader = None;
            *eof = true;
        }
    }
}

struct LiveVideo {
    label: String,
    source: LiveSource,
    closed: bool,
    width: Option<usize>,
    height: Option<usize>,
    /// Ids de imágenes entregados por `siguiente()` y todavía no
    /// quemados (ver `burn_stream_frames`): lo que `save_params`
    /// quema automáticamente al guardar los pesos.
    delivered: Vec<usize>,
    /// Buffer de precarga (`live.on(ruta, buffer=N)`): frames ya
    /// decodificados esperando su turno. 0 = al vuelo (default).
    queue: VecDeque<Img>,
    buffer_size: usize,
    eof: bool,
    delivered_count: usize,
}

fn lock_live_registry() -> Result<MutexGuard<'static, HashMap<usize, LiveVideo>>, String> {
    LIVE_REGISTRY
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .map_err(|_| "El registro de videos está bloqueado por un error previo".to_string())
}

fn register_live(live: LiveVideo) -> Value {
    let id = NEXT_LIVE_ID.fetch_add(1, Ordering::SeqCst);
    match lock_live_registry() {
        Ok(mut registry) => {
            registry.insert(id, live);
            Value::LiveVideo(id)
        }
        Err(_) => Value::LiveVideo(id),
    }
}

struct LiveMeta {
    label: String,
    total: Option<usize>,
    pos: usize,
    closed: bool,
    width: Option<usize>,
    height: Option<usize>,
}

fn live_meta(id: usize) -> Result<LiveMeta, String> {
    let registry = lock_live_registry()?;
    let live = registry
        .get(&id)
        .ok_or_else(|| format!("No existe un video con id {}", id))?;
    Ok(LiveMeta {
        label: live.label.clone(),
        total: live.source.total(),
        pos: live.delivered_count,
        closed: live.closed,
        width: live.width,
        height: live.height,
    })
}

/// Texto para `Display` de `Value::LiveVideo(id)`.
pub fn describe_live_handle(id: usize) -> String {
    match live_meta(id) {
        Ok(meta) => {
            let mut text = match meta.total {
                Some(total) => format!(
                    "video({}, {} frames, posición {})",
                    meta.label, total, meta.pos
                ),
                None => match (meta.width, meta.height) {
                    (Some(w), Some(h)) => {
                        format!("video({}, {}x{}, posición {})", meta.label, w, h, meta.pos)
                    }
                    _ => format!("video({}, posición {})", meta.label, meta.pos),
                },
            };
            if meta.closed {
                text = format!("{}, cerrado)", text.trim_end_matches(')'));
            }
            text
        }
        Err(_) => format!("video({})", id),
    }
}

/// Siguiente frame del video: una imagen nueva, o `nil` al terminar.
/// Lo usan `siguiente()` y el streaming de `for frame in video`.
pub fn live_next_frame(id: usize) -> Result<Value, String> {
    let mut registry = lock_live_registry()?;
    let live = registry
        .get_mut(&id)
        .ok_or_else(|| format!("No existe un video con id {}", id))?;
    if live.closed {
        return Err(format!(
            "live.on: el video '{}' está cerrado (se llamó a cerrar()); \
             usá reiniciar() para volver a abrirlo",
            live.label
        ));
    }
    // Precarga hasta `buffer_size` frames por adelantado (con 0 no
    // precarga nada: comportamiento al vuelo de siempre).
    while live.queue.len() < live.buffer_size && !live.eof {
        match live.source.next_img()? {
            Some(img) => live.queue.push_back(img),
            None => live.eof = true,
        }
    }
    let next = if !live.queue.is_empty() {
        live.queue.pop_front()
    } else if live.eof {
        None
    } else {
        live.source.next_img()?
    };
    match next {
        None => Ok(Value::Nil),
        Some(mut img) => {
            if img.path.is_none() {
                img.path = Some(live.label.clone());
            }
            live.width = Some(img.width);
            live.height = Some(img.height);
            live.delivered_count += 1;
            let value = register(img);
            if let Value::Image(image_id) = value {
                live.delivered.push(image_id);
            }
            Ok(value)
        }
    }
}

/// Drena los frames restantes como lista de imágenes (comprehension).
pub fn live_drain(id: usize) -> Result<Vec<Value>, String> {
    let mut out = Vec::new();
    loop {
        match live_next_frame(id)? {
            Value::Nil => return Ok(out),
            frame => out.push(frame),
        }
    }
}

fn free_ids(ids: Vec<usize>) -> usize {
    let mut burned = 0;
    for id in ids {
        if free_image(id) {
            burned += 1;
        }
    }
    burned
}

/// Quema (libera de RAM) todos los frames que un stream ya entregó y
/// todavía no fueron quemados/liberados. El stream sigue abierto y
/// usable: el próximo `siguiente()` entrega el frame que sigue.
pub fn burn_stream_frames(id: usize) -> Result<usize, String> {
    let ids = {
        let mut registry = lock_live_registry()?;
        let live = registry
            .get_mut(&id)
            .ok_or_else(|| format!("No existe un video con id {}", id))?;
        std::mem::take(&mut live.delivered)
    };
    Ok(free_ids(ids))
}

/// Quema los frames entregados por **todos** los streams `live`
/// abiertos. Lo llama el guardado de pesos (`save_params`,
/// `guardar_int8`): checkpoint guardado, frames a la hoguera.
pub fn burn_all_live_frames() -> usize {
    let mut ids: Vec<usize> = Vec::new();
    if let Ok(mut registry) = lock_live_registry() {
        for live in registry.values_mut() {
            ids.append(&mut live.delivered);
        }
    }
    free_ids(ids)
}

fn normalize_path_key(text: &str) -> String {
    let replaced = text.replace('\\', "/");
    let trimmed = replaced.trim_end_matches('/');
    if cfg!(windows) {
        trimmed.to_lowercase()
    } else {
        trimmed.to_string()
    }
}

/// Quema por ruta: los frames entregados por streams abiertos con esa
/// etiqueta (el video o la carpeta tal como se pasaron a `live.on`) y
/// las imágenes registradas cuya ruta es esa o vive bajo esa carpeta.
fn burn_by_path(text: &str) -> usize {
    let key = normalize_path_key(text);
    let under = format!("{}/", key);
    let mut ids: Vec<usize> = Vec::new();
    if let Ok(mut registry) = lock_live_registry() {
        for live in registry.values_mut() {
            if normalize_path_key(&live.label) == key {
                ids.extend(std::mem::take(&mut live.delivered));
            }
        }
    }
    if let Ok(registry) = lock_registry() {
        for (id, img) in registry.iter() {
            if let Some(path) = &img.path {
                let p = normalize_path_key(path);
                if p == key || (!key.is_empty() && p.starts_with(&under)) {
                    ids.push(*id);
                }
            }
        }
    }
    free_ids(ids)
}

fn burn_count(arg: &Value) -> Result<usize, String> {
    match arg {
        Value::LiveVideo(id) => burn_stream_frames(*id),
        Value::Image(id) => Ok(if free_image(*id) { 1 } else { 0 }),
        Value::List(items) => {
            let mut burned = 0;
            for item in items {
                burned += burn_count(item)?;
            }
            Ok(burned)
        }
        Value::Str(text) => Ok(burn_by_path(text)),
        other => Err(format!(
            "vision.burn.video / save.frames espera un video, un frame, una lista \
             o una ruta (video o carpeta), pero se obtuvo {}",
            other.type_name()
        )),
    }
}

/// Implementación de `vision.burn.video(x)` = `save.frames(x)`:
/// quema en RAM lo pedido y devuelve cuántas imágenes quemó.
pub fn burn_value(arg: &Value) -> Result<Value, String> {
    Ok(Value::Number(burn_count(arg)? as i64))
}

fn is_image_path(path: &Path) -> bool {
    match path.extension().and_then(|e| e.to_str()) {
        Some(ext) => {
            let ext = ext.to_ascii_lowercase();
            IMAGE_EXTS.contains(&ext.as_str())
        }
        None => false,
    }
}

fn ffmpeg_missing_message(what: &str) -> String {
    format!(
        "live.on: para leer {} se necesita ffmpeg (mp4, mov, mkv…), pero no se \
         encontró en el PATH. Instalá ffmpeg o usá un AVI MJPEG, una carpeta \
         de imágenes o una imagen suelta",
        what
    )
}

fn spawn_ffmpeg(path: &Path) -> Result<(Child, Box<dyn Read + Send>), String> {
    let mut child = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args(["-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| {
            format!(
                "live.on: no se pudo lanzar ffmpeg para '{}': {} ({})",
                path.display(),
                e,
                ffmpeg_missing_message(&format!("'{}'", path.display()))
            )
        })?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "live.on: ffmpeg no abrió su salida estándar".to_string())?;
    Ok((child, Box::new(BufReader::new(stdout))))
}

/// Busca `<ancho>x<alto>` en la salida de `ffmpeg -i` (línea Video:).
fn scan_resolution(text: &str) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'x' {
                let width: usize = text[start..i].parse().ok()?;
                let hstart = i + 1;
                let mut j = hstart;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j > hstart {
                    if let Ok(height) = text[hstart..j].parse::<usize>() {
                        if width > 0 && height > 0 && width <= 100_000 && height <= 100_000 {
                            return Some((width, height));
                        }
                    }
                }
                i = j.max(i + 1);
                continue;
            }
        } else {
            i += 1;
        }
    }
    None
}

fn parse_rate(text: &str) -> Option<f64> {
    let mut parts = text.trim().split('/');
    let num: f64 = parts.next()?.trim().parse().ok()?;
    match parts.next() {
        Some(den) => {
            let den: f64 = den.trim().parse().ok()?;
            if den == 0.0 {
                None
            } else {
                Some(num / den)
            }
        }
        None => Some(num),
    }
}

/// Sonda del video para el streaming ffmpeg: (ancho, alto, total aprox).
fn probe_video(path: &Path) -> Result<(usize, usize, Option<usize>), String> {
    // ffprobe primero: metadata exacta sin lanzar la decodificación.
    if let Ok(output) = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames,r_frame_rate,avg_frame_rate,duration",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .stdin(Stdio::null())
        .output()
    {
        if output.status.success() {
            let text = String::from_utf8_lossy(&output.stdout);
            let mut width: Option<usize> = None;
            let mut height: Option<usize> = None;
            let mut frames: Option<usize> = None;
            let mut rate: Option<f64> = None;
            let mut duration: Option<f64> = None;
            for line in text.lines() {
                if let Some((key, value)) = line.split_once('=') {
                    match key.trim() {
                        "width" => width = value.trim().parse().ok(),
                        "height" => height = value.trim().parse().ok(),
                        "nb_frames" => frames = value.trim().parse().ok(),
                        "r_frame_rate" | "avg_frame_rate" => {
                            if rate.is_none() {
                                rate = parse_rate(value);
                            }
                        }
                        "duration" => duration = value.trim().parse().ok(),
                        _ => {}
                    }
                }
            }
            if let (Some(w), Some(h)) = (width, height) {
                if w > 0 && h > 0 {
                    let total = frames.or_else(|| match (duration, rate) {
                        (Some(d), Some(r)) if d > 0.0 && r > 0.0 => Some((d * r).ceil() as usize),
                        _ => None,
                    });
                    return Ok((w, h, total));
                }
            }
        }
    }
    // Sin ffprobe (o sin datos útiles): `ffmpeg -i` deja el Video: en stderr.
    let output = Command::new("ffmpeg")
        .args(["-hide_banner", "-i"])
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| {
            format!(
                "live.on: no se pudo lanzar ffmpeg para '{}': {} ({})",
                path.display(),
                e,
                ffmpeg_missing_message(&format!("'{}'", path.display()))
            )
        })?;
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&output.stderr));
    let video_line = text
        .lines()
        .find(|line| line.contains("Video:"))
        .ok_or_else(|| {
            format!(
                "live.on: no se encontró un stream de video en '{}' (¿archivo corrupto o sin video?)",
                path.display()
            )
        })?;
    let (width, height) = scan_resolution(video_line).ok_or_else(|| {
        format!(
            "live.on: no se pudo determinar el tamaño del video '{}'",
            path.display()
        )
    })?;
    let fps: Option<f64> = video_line
        .split_whitespace()
        .find_map(|tok| tok.parse::<f64>().ok().filter(|v| *v > 0.0))
        .filter(|_| video_line.contains(" fps"));
    let duration_secs: Option<f64> = text.lines().find_map(|line| {
        let at = line.find("Duration:")?;
        let rest = &line[at + "Duration:".len()..];
        let mut parts = rest.trim().split(':');
        let h: f64 = parts.next()?.trim().parse().ok()?;
        let m: f64 = parts.next()?.trim().parse().ok()?;
        let s: f64 = parts.next()?.split_whitespace().next()?.parse().ok()?;
        Some(h * 3600.0 + m * 60.0 + s)
    });
    let total = match (duration_secs, fps) {
        (Some(d), Some(f)) if d > 0.0 && f > 0.0 => Some((d * f).ceil() as usize),
        _ => None,
    };
    Ok((width, height, total))
}

fn open_ffmpeg(path: PathBuf, label: String) -> Result<LiveVideo, String> {
    let which = Command::new("ffmpeg")
        .arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    match which {
        Ok(status) if status.success() => {}
        _ => {
            return Err(ffmpeg_missing_message(&format!("'{}'", label)));
        }
    }
    let (width, height, total) = probe_video(&path)?;
    check_dimensions(width, height, "live.on")?;
    let (child, reader) = spawn_ffmpeg(&path)?;
    Ok(LiveVideo {
        label,
        source: LiveSource::Ffmpeg {
            path,
            child: Some(child),
            reader: Some(reader),
            width,
            height,
            total,
            pos: 0,
            eof: false,
        },
        closed: false,
        delivered: Vec::new(),
        queue: VecDeque::new(),
        buffer_size: 0,
        eof: false,
        delivered_count: 0,
        width: Some(width),
        height: Some(height),
    })
}

// --- AVI (RIFF): parseo propio ---------------------------------------------

enum AviErr {
    Format(String),
    Codec(String), // códec/contenedor legible pero no MJPEG ni DIB
}

struct AviParsed {
    frames: Vec<AviFrame>,
    dib: Option<DibInfo>,
}

struct AviCtx {
    frames: Vec<AviFrame>,
    dib: Option<DibInfo>,
    compression: Option<[u8; 4]>,
    handler: Option<[u8; 4]>,
    video_stream: Option<u32>,
    streams_seen: u32,
}

fn read_exact_at(file: &mut std::fs::File, offset: u64, buf: &mut [u8]) -> Result<(), AviErr> {
    file.seek(SeekFrom::Start(offset))
        .and_then(|_| file.read_exact(buf))
        .map_err(|e| AviErr::Format(format!("error leyendo el AVI en {}: {}", offset, e)))
}

fn fourcc_text(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|b| {
            if (0x20..0x7f).contains(b) {
                *b as char
            } else {
                '?'
            }
        })
        .collect()
}

fn scan_avi_range(
    file: &mut std::fs::File,
    start: u64,
    end: u64,
    stream_ctx: Option<u32>,
    ctx: &mut AviCtx,
) -> Result<(), AviErr> {
    let mut pos = start;
    while pos + 8 <= end {
        let mut header = [0u8; 8];
        read_exact_at(file, pos, &mut header)?;
        let id = [header[0], header[1], header[2], header[3]];
        let size = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as u64;
        let data_start = pos + 8;
        let data_end = (data_start + size).min(end);
        if &id == b"LIST" {
            let mut list_type = [0u8; 4];
            if data_start + 4 <= data_end {
                read_exact_at(file, data_start, &mut list_type)?;
            }
            let inner = data_start + 4;
            if &list_type == b"movi" {
                scan_avi_range(file, inner, data_end, stream_ctx, ctx)?;
            } else if &list_type == b"strl" {
                let index = ctx.streams_seen;
                ctx.streams_seen += 1;
                scan_avi_range(file, inner, data_end, Some(index), ctx)?;
            } else {
                scan_avi_range(file, inner, data_end, stream_ctx, ctx)?;
            }
        } else if stream_ctx.is_some() {
            if &id == b"strh" && data_end >= data_start + 8 {
                let mut buf = [0u8; 8];
                read_exact_at(file, data_start, &mut buf)?;
                if &buf[0..4] == b"vids" && ctx.video_stream.is_none() {
                    ctx.video_stream = stream_ctx;
                    ctx.handler = Some([buf[4], buf[5], buf[6], buf[7]]);
                }
            } else if &id == b"strf" && data_end >= data_start + 40 {
                let mut buf = [0u8; 40];
                read_exact_at(file, data_start, &mut buf)?;
                let width = i32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
                let height = i32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
                let bpp = u16::from_le_bytes([buf[14], buf[15]]);
                if width > 0 && height != 0 && (bpp == 24 || bpp == 32) {
                    ctx.dib = Some(DibInfo { width, height, bpp });
                    ctx.compression = Some([buf[16], buf[17], buf[18], buf[19]]);
                }
            }
        } else if &id[2..4] == b"dc" || &id[2..4] == b"db" {
            // Chunk de video dentro de `movi`.
            let stream: u32 = match (id[0].is_ascii_digit(), id[1].is_ascii_digit()) {
                (true, true) => ((id[0] - b'0') as u32) * 10 + ((id[1] - b'0') as u32),
                _ => continue,
            };
            if data_end > data_start {
                ctx.frames.push(AviFrame {
                    offset: data_start,
                    len: (data_end - data_start) as u32,
                    stream,
                    kind: AviFrameKind::Jpeg,
                });
            }
        }
        let next = data_start + size + (size % 2);
        if next <= pos {
            break;
        }
        pos = next;
    }
    Ok(())
}

fn parse_avi(path: &Path) -> Result<AviParsed, AviErr> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| AviErr::Format(format!("no se pudo abrir '{}': {}", path.display(), e)))?;
    let len = file
        .metadata()
        .map_err(|e| AviErr::Format(format!("no se pudo leer '{}': {}", path.display(), e)))?
        .len();
    if len < 12 {
        return Err(AviErr::Format(
            "archivo demasiado corto para ser AVI".to_string(),
        ));
    }
    let mut riff = [0u8; 12];
    read_exact_at(&mut file, 0, &mut riff)?;
    if &riff[0..4] != b"RIFF" || &riff[8..12] != b"AVI " {
        return Err(AviErr::Format(
            "no es un archivo AVI (falta la cabecera RIFF/AVI)".to_string(),
        ));
    }
    let mut ctx = AviCtx {
        frames: Vec::new(),
        dib: None,
        compression: None,
        handler: None,
        video_stream: None,
        streams_seen: 0,
    };
    scan_avi_range(&mut file, 12, len, None, &mut ctx)?;
    if let Some(video_stream) = ctx.video_stream {
        ctx.frames.retain(|f| f.stream == video_stream);
    }
    if ctx.frames.is_empty() {
        return Err(AviErr::Format(
            "no se encontraron frames de video en la lista 'movi' del AVI".to_string(),
        ));
    }
    let codec: [u8; 4] = ctx.compression.or(ctx.handler).unwrap_or([0, 0, 0, 0]);
    let codec_name = fourcc_text(&codec);
    let codec_lower = codec_name.to_ascii_lowercase();
    let is_dib = ctx
        .compression
        .map(|c| c == [0, 0, 0, 0] || &c == b"DIB ")
        .unwrap_or(false);
    let is_mjpeg = matches!(
        codec_lower.as_str(),
        "mjpg" | "mjpeg" | "mjpe" | "jpeg" | "jpg " | "jpg" | "avc1"
    ) && codec_lower != "avc1";
    if is_dib && ctx.dib.is_some() {
        for frame in &mut ctx.frames {
            frame.kind = AviFrameKind::Dib;
        }
        return Ok(AviParsed {
            frames: ctx.frames,
            dib: ctx.dib,
        });
    }
    if is_mjpeg {
        return Ok(AviParsed {
            frames: ctx.frames,
            dib: ctx.dib,
        });
    }
    // Sin códec claro en la cabecera: si el primer frame es un JPEG
    // (FF D8) se acepta el AVI como MJPEG igual.
    let first = &ctx.frames[0];
    let mut magic = [0u8; 2];
    read_exact_at(&mut file, first.offset, &mut magic)?;
    if magic == [0xFF, 0xD8] {
        return Ok(AviParsed {
            frames: ctx.frames,
            dib: ctx.dib,
        });
    }
    Err(AviErr::Codec(format!(
        "el códec del AVI es '{}', y live.on solo lee AVI MJPEG o DIB sin comprimir sin ffmpeg",
        codec_name.trim_matches('\0').trim()
    )))
}

fn decode_dib_frame(bytes: &[u8], info: &DibInfo) -> Result<Img, String> {
    let mut start = 0usize;
    // Algunos AVI DIB incluyen el BITMAPINFOHEADER delante de los píxeles.
    if bytes.len() >= 40 && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == 40 {
        let w = i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let h = i32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if w.unsigned_abs() == info.width.unsigned_abs()
            && h.unsigned_abs() == info.height.unsigned_abs()
        {
            start = 40;
        }
    }
    let width = info.width.unsigned_abs() as usize;
    let height = info.height.unsigned_abs() as usize;
    check_dimensions(width, height, "live.on")?;
    let bpp = info.bpp as usize;
    let stride = (width * bpp).div_ceil(32) * 4;
    let needed = stride * height;
    let pixels = &bytes[start..];
    if pixels.len() < needed {
        return Err(format!(
            "frame DIB truncado ({} de {} bytes de píxeles)",
            pixels.len(),
            needed
        ));
    }
    let top_down = info.height < 0;
    let bytes_per_pixel = bpp / 8;
    let mut data = Vec::with_capacity(width * height * 3);
    for row in 0..height {
        let src_row = if top_down { row } else { height - 1 - row };
        let row_start = src_row * stride;
        for x in 0..width {
            let at = row_start + x * bytes_per_pixel;
            data.push(pixels[at + 2]); // R (el DIB guarda BGR/BGRA)
            data.push(pixels[at + 1]); // G
            data.push(pixels[at]); // B
        }
    }
    Ok(Img {
        width,
        height,
        channels: 3,
        data,
        path: None,
    })
}

fn open_live_path(text: &str) -> Result<LiveVideo, String> {
    let path = PathBuf::from(text);
    if !path.exists() {
        return Err(format!(
            "live.on: no existe la ruta '{}'. Pasá un video, un AVI, una \
             carpeta de imágenes o una imagen",
            text
        ));
    }
    if path.is_dir() {
        let mut paths: Vec<PathBuf> = Vec::new();
        let entries = std::fs::read_dir(&path)
            .map_err(|e| format!("live.on: no se pudo listar la carpeta '{}': {}", text, e))?;
        for entry in entries {
            let entry = entry
                .map_err(|e| format!("live.on: error leyendo la carpeta '{}': {}", text, e))?;
            let entry_path = entry.path();
            if entry_path.is_file() && is_image_path(&entry_path) {
                paths.push(entry_path);
            }
        }
        paths.sort_by_key(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()));
        if paths.is_empty() {
            return Err(format!(
                "live.on: la carpeta '{}' no tiene imágenes (bmp, png, jpg, jpeg, ppm, pgm)",
                text
            ));
        }
        return Ok(LiveVideo {
            label: text.to_string(),
            source: LiveSource::Frames { paths, pos: 0 },
            closed: false,
            delivered: Vec::new(),
            queue: VecDeque::new(),
            buffer_size: 0,
            eof: false,
            delivered_count: 0,
            width: None,
            height: None,
        });
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "avi" {
        return match parse_avi(&path) {
            Ok(parsed) => {
                let file = std::fs::File::open(&path)
                    .map_err(|e| format!("live.on: no se pudo reabrir '{}': {}", text, e))?;
                let (width, height) = match &parsed.dib {
                    Some(dib) => (
                        Some(dib.width.unsigned_abs() as usize),
                        Some(dib.height.unsigned_abs() as usize),
                    ),
                    None => (None, None),
                };
                Ok(LiveVideo {
                    label: text.to_string(),
                    source: LiveSource::Avi {
                        file,
                        frames: parsed.frames,
                        dib: parsed.dib,
                        pos: 0,
                    },
                    closed: false,
                    delivered: Vec::new(),
                    queue: VecDeque::new(),
                    buffer_size: 0,
                    eof: false,
                    delivered_count: 0,
                    width,
                    height,
                })
            }
            Err(AviErr::Codec(message)) => match open_ffmpeg(path, text.to_string()) {
                Ok(live) => Ok(live),
                Err(e) => Err(format!(
                    "live.on: '{}' no se pudo leer nativamente ({}) y tampoco con ffmpeg: {}",
                    text, message, e
                )),
            },
            Err(AviErr::Format(message)) => Err(format!("live.on: {} (en '{}')", message, text)),
        };
    }
    if IMAGE_EXTS.contains(&ext.as_str()) {
        // Una imagen suelta es un video de un frame; se valida al abrir.
        let bytes = std::fs::read(&path)
            .map_err(|e| format!("live.on: no se pudo leer la imagen '{}': {}", text, e))?;
        let img = decode(&bytes).map_err(|e| format!("live.on: {} (en '{}')", e, text))?;
        return Ok(LiveVideo {
            label: text.to_string(),
            source: LiveSource::Frames {
                paths: vec![path],
                pos: 0,
            },
            closed: false,
            delivered: Vec::new(),
            queue: VecDeque::new(),
            buffer_size: 0,
            eof: false,
            delivered_count: 0,
            width: Some(img.width),
            height: Some(img.height),
        });
    }
    open_ffmpeg(path, text.to_string())
}

/// Segundo argumento de `live.on`: `buffer=60` (llega como model
/// `{buffer := 60}`), un model de opciones, o un número pelado.
/// 0 (default) = decodificar al vuelo, sin precargar.
fn parse_buffer_option(arg: Option<&Value>) -> Result<usize, String> {
    fn as_buffer(value: &Value) -> Result<usize, String> {
        match value {
            Value::Number(n) if *n >= 0 => Ok((*n as usize).min(1_000_000)),
            Value::Number(n) => Err(format!(
                "live.on: buffer no puede ser negativo (se obtuvo {})",
                n
            )),
            Value::Decimal(d) if d.is_finite() && d.fract() == 0.0 && *d >= 0.0 => {
                Ok((*d as usize).min(1_000_000))
            }
            Value::Decimal(d) => Err(format!(
                "live.on: buffer debe ser un entero >= 0 (se obtuvo {})",
                d
            )),
            other => Err(format!(
                "live.on: el buffer debe ser un número entero >= 0, pero se obtuvo {}",
                other.type_name()
            )),
        }
    }
    match arg {
        None => Ok(0),
        Some(Value::Model(fields)) => match fields.iter().find(|(k, _)| k == "buffer") {
            Some((_, value)) => as_buffer(value),
            None => Ok(0),
        },
        Some(other) => as_buffer(other),
    }
}

fn open_live(arg: &Value, buffer: usize) -> Result<Value, String> {
    match arg {
        Value::Str(text) => {
            let mut live = open_live_path(text)?;
            live.buffer_size = buffer;
            Ok(register_live(live))
        }
        Value::List(items) => {
            if items.is_empty() {
                return Err("live.on: la lista de frames está vacía".to_string());
            }
            let mut paths = Vec::with_capacity(items.len());
            for item in items {
                let text = expect_str(item, "live.on: cada ruta de la lista")?;
                let path = PathBuf::from(&text);
                if !path.is_file() {
                    return Err(format!(
                        "live.on: no existe la imagen '{}' de la lista",
                        text
                    ));
                }
                paths.push(path);
            }
            let label = format!("lista({} imágenes)", paths.len());
            Ok(register_live(LiveVideo {
                label,
                source: LiveSource::Frames { paths, pos: 0 },
                closed: false,
                delivered: Vec::new(),
                queue: VecDeque::new(),
                buffer_size: buffer,
                eof: false,
                delivered_count: 0,
                width: None,
                height: None,
            }))
        }
        other => Err(format!(
            "live.on espera una ruta stringt (video, carpeta o AVI) o una lista \
             de rutas, pero se obtuvo {}",
            other.type_name()
        )),
    }
}

/// Métodos sobre un video abierto con `live.on(...)`.
pub fn live_method(id: usize, name: &str, args: &[Value]) -> Result<Value, String> {
    match name {
        "siguiente" | "next" => {
            expect_arity(name, args, 0)?;
            live_next_frame(id)
        }
        "total" | "cantidad" | "count" => {
            expect_arity(name, args, 0)?;
            let meta = live_meta(id)?;
            Ok(Value::Number(
                meta.total.map(|t| t as i64).unwrap_or(-1),
            ))
        }
        "posicion" | "position" | "pos" => {
            expect_arity(name, args, 0)?;
            Ok(Value::Number(live_meta(id)?.pos as i64))
        }
        "restan" | "remaining" => {
            expect_arity(name, args, 0)?;
            let meta = live_meta(id)?;
            Ok(Value::Number(match meta.total {
                Some(total) => (total - meta.pos.min(total)) as i64,
                None => -1,
            }))
        }
        "todos" | "all" => {
            expect_arity(name, args, 0)?;
            Ok(Value::List(live_drain(id)?))
        }
        "reiniciar" | "rewind" | "reset" => {
            expect_arity(name, args, 0)?;
            let mut registry = lock_live_registry()?;
            let live = registry
                .get_mut(&id)
                .ok_or_else(|| format!("No existe un video con id {}", id))?;
            live.source.rewind()?;
            live.queue.clear();
            live.eof = false;
            live.delivered_count = 0;
            live.closed = false;
            Ok(Value::Bool(true))
        }
        "quemar" | "burn" => {
            expect_arity(name, args, 0)?;
            Ok(Value::Number(burn_stream_frames(id)? as i64))
        }
        "cerrar" | "close" => {
            expect_arity(name, args, 0)?;
            let mut registry = lock_live_registry()?;
            let live = registry
                .get_mut(&id)
                .ok_or_else(|| format!("No existe un video con id {}", id))?;
            live.queue.clear();
            live.source.close_child();
            live.closed = true;
            Ok(Value::Bool(true))
        }
        "ancho" | "width" => {
            expect_arity(name, args, 0)?;
            Ok(Value::Number(
                live_meta(id)?.width.map(|w| w as i64).unwrap_or(-1),
            ))
        }
        "alto" | "height" => {
            expect_arity(name, args, 0)?;
            Ok(Value::Number(
                live_meta(id)?.height.map(|h| h as i64).unwrap_or(-1),
            ))
        }
        "ruta" | "path" => {
            expect_arity(name, args, 0)?;
            Ok(Value::Str(live_meta(id)?.label))
        }
        _ => Err(format!(
            "El video no tiene el método '{}'. Métodos disponibles: {} (propiedades: total, posicion, restan, ruta, ancho, alto, cerrado)",
            name, LIVE_METHOD_NAMES
        )),
    }
}

/// Propiedades de un video: `total`, `posicion`, `restan`, `ruta`,
/// `ancho`, `alto`, `cerrado`.
pub fn live_property(id: usize, member: &str) -> Result<Value, String> {
    let meta = live_meta(id)?;
    match member {
        "total" | "cantidad" | "count" => Ok(Value::Number(
            meta.total.map(|t| t as i64).unwrap_or(-1),
        )),
        "posicion" | "position" | "pos" => Ok(Value::Number(meta.pos as i64)),
        "restan" | "remaining" => Ok(Value::Number(match meta.total {
            Some(total) => (total - meta.pos.min(total)) as i64,
            None => -1,
        })),
        "ruta" | "path" | "source" | "origen" => Ok(Value::Str(meta.label)),
        "ancho" | "width" => {
            Ok(Value::Number(meta.width.map(|w| w as i64).unwrap_or(-1)))
        }
        "alto" | "height" => {
            Ok(Value::Number(meta.height.map(|h| h as i64).unwrap_or(-1)))
        }
        "cerrado" | "closed" => Ok(Value::Bool(meta.closed)),
        _ => Err(format!(
            "'video' no tiene la propiedad '{}'. Propiedades: total, posicion, restan, ruta, ancho, alto, cerrado. Métodos: {}",
            member, LIVE_METHOD_NAMES
        )),
    }
}

// ---------------------------------------------------------------------------
// Funciones de módulo
// ---------------------------------------------------------------------------

pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    match id {
        "vision.load" => {
            expect_arity("vision.load", args, 1)?;
            let path = expect_str(&args[0], "vision.load: la ruta")?;
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("vision.load: no se pudo leer la imagen '{}': {}", path, e))?;
            let mut img =
                decode(&bytes).map_err(|e| format!("vision.load: {} (en '{}')", e, path))?;
            img.path = Some(path);
            Ok(register(img))
        }
        "vision.create" => {
            expect_arity("vision.create", args, 2)?;
            let width = value_to_usize(&args[0], "vision.create: el ancho")?;
            let height = value_to_usize(&args[1], "vision.create: el alto")?;
            check_dimensions(width, height, "vision.create")?;
            Ok(register(Img::blank(width, height, 3)))
        }
        "vision.from_tensor" => {
            expect_arity_range("vision.from_tensor", args, 3, 4)?;
            let width = value_to_usize(&args[1], "vision.from_tensor: el ancho")?;
            let height = value_to_usize(&args[2], "vision.from_tensor: el alto")?;
            let channels = match args.get(3) {
                Some(value) => value_to_usize(value, "vision.from_tensor: los canales")?,
                None => 3,
            };
            if channels != 1 && channels != 3 {
                return Err(format!(
                    "vision.from_tensor: los canales deben ser 1 (grises) o 3 (RGB), pero se obtuvo {}",
                    channels
                ));
            }
            check_dimensions(width, height, "vision.from_tensor")?;
            let tensor = match &args[0] {
                Value::Tensor(tensor) => tensor.clone(),
                Value::Var(handle) => handle.borrow().data.clone(),
                other => {
                    return Err(format!(
                        "vision.from_tensor espera un tensor de bytes 0..255, pero se obtuvo {}",
                        other.type_name()
                    ))
                }
            };
            let needed = width * height * channels;
            if tensor.numel() != needed {
                return Err(format!(
                    "vision.from_tensor: el tensor tiene {} elementos, pero {}x{}x{} necesita {}",
                    tensor.numel(),
                    width,
                    height,
                    channels,
                    needed
                ));
            }
            let mut data = Vec::with_capacity(needed);
            for &item in tensor.data() {
                data.push(value_to_byte(
                    &Value::Decimal(item),
                    "vision.from_tensor: cada valor",
                )?);
            }
            Ok(register(Img {
                width,
                height,
                channels,
                data,
                path: None,
            }))
        }
        "vision.save" => {
            expect_arity("vision.save", args, 2)?;
            let id = expect_image(&args[0], "vision.save")?;
            let path = expect_str(&args[1], "vision.save: la ruta")?;
            let img = snapshot(id)?;
            save_to_path(&img, &path)?;
            update(id, |stored| stored.path = Some(path.clone()))?;
            Ok(Value::Bool(true))
        }
        "vision.describe" => {
            expect_arity("vision.describe", args, 1)?;
            let id = expect_image(&args[0], "vision.describe")?;
            let img = snapshot(id)?;
            let stats = compute_stats(&img);
            Ok(Value::Str(describe_text(&img, &stats)))
        }
        "vision.stats" => {
            expect_arity("vision.stats", args, 1)?;
            let id = expect_image(&args[0], "vision.stats")?;
            let img = snapshot(id)?;
            let stats = compute_stats(&img);
            Ok(stats_model(&img, &stats))
        }
        "vision.tensor" => {
            expect_arity("vision.tensor", args, 1)?;
            let id = expect_image(&args[0], "vision.tensor")?;
            let img = snapshot(id)?;
            image_tensor(&img, false)
        }
        "vision.tensor_norm" => {
            expect_arity("vision.tensor_norm", args, 1)?;
            let id = expect_image(&args[0], "vision.tensor_norm")?;
            let img = snapshot(id)?;
            image_tensor(&img, true)
        }
        "vision.histogram" => {
            expect_arity("vision.histogram", args, 1)?;
            let id = expect_image(&args[0], "vision.histogram")?;
            let img = snapshot(id)?;
            histogram_tensor(&img)
        }
        "vision.live.on" => {
            expect_arity_range("vision.live.on", args, 1, 2)?;
            let buffer = parse_buffer_option(args.get(1))?;
            open_live(&args[0], buffer)
        }
        "vision.free" => {
            expect_arity("vision.free", args, 1)?;
            let id = expect_image(&args[0], "vision.free")?;
            Ok(Value::Bool(free_image(id)))
        }
        "vision.memoria" => {
            expect_arity("vision.memoria", args, 0)?;
            let bytes = registry_bytes();
            Ok(Value::Number(i64::try_from(bytes).unwrap_or(i64::MAX)))
        }
        "vision.burn.video" => {
            expect_arity("vision.burn.video", args, 1)?;
            burn_value(&args[0])
        }
        _ => Err(format!("Función de librería no encontrada: '{}'", id)),
    }
}

// ---------------------------------------------------------------------------
// Métodos y propiedades sobre una imagen
// ---------------------------------------------------------------------------

fn check_pixel(img: &Img, x: usize, y: usize, what: &str) -> Result<(), String> {
    if x >= img.width || y >= img.height {
        return Err(format!(
            "{}: el píxel ({}, {}) está fuera de la imagen {}x{}",
            what, x, y, img.width, img.height
        ));
    }
    Ok(())
}

pub fn method(id: usize, name: &str, args: &[Value]) -> Result<Value, String> {
    // Liberar va antes del snapshot: tiene que funcionar (y devolver
    // false) hasta dos veces seguidas sobre la misma imagen.
    if matches!(name, "liberar" | "free" | "soltar") {
        expect_arity(name, args, 0)?;
        return Ok(Value::Bool(free_image(id)));
    }
    let img = snapshot(id)?;
    let derived = |next: Img| Ok(register(next));
    match name {
        "tensor" => {
            expect_arity("tensor", args, 0)?;
            image_tensor(&img, false)
        }
        "tensor_norm" | "normalizada" | "normalize" => {
            expect_arity(name, args, 0)?;
            image_tensor(&img, true)
        }
        "gray" | "gris" | "grayscale" => {
            expect_arity(name, args, 0)?;
            derived(to_grayscale(&img))
        }
        "rgb" | "color" => {
            expect_arity(name, args, 0)?;
            derived(to_rgb(&img))
        }
        "resize" | "redimensionar" => {
            expect_arity(name, args, 2)?;
            let width = value_to_usize(&args[0], "resize: el ancho")?;
            let height = value_to_usize(&args[1], "resize: el alto")?;
            check_dimensions(width, height, "resize")?;
            derived(resize(&img, width, height))
        }
        "crop" | "recortar" => {
            expect_arity(name, args, 4)?;
            let x = value_to_usize(&args[0], "crop: x")?;
            let y = value_to_usize(&args[1], "crop: y")?;
            let width = value_to_usize(&args[2], "crop: el ancho")?;
            let height = value_to_usize(&args[3], "crop: el alto")?;
            derived(crop(&img, x, y, width, height)?)
        }
        "rotar" | "rotate" | "girar" => {
            expect_arity_range(name, args, 0, 1)?;
            let degrees = if args.is_empty() {
                90.0
            } else {
                value_to_f64(&args[0], "rotar: los grados")?
            };
            if !degrees.is_finite() || (degrees / 90.0).fract() != 0.0 {
                return Err(format!(
                    "rotar: los grados deben ser múltiplo de 90 (se obtuvo {}); 90 = un cuarto de vuelta horario",
                    degrees
                ));
            }
            let quarter = (degrees / 90.0) as i64;
            derived(rotate_quarter(&img, quarter.rem_euclid(4) as u32))
        }
        "invertir" | "invert" | "negativo" => {
            expect_arity(name, args, 0)?;
            derived(invert(&img))
        }
        "contraste" | "contrast" => {
            expect_arity(name, args, 1)?;
            let factor = value_to_f64(&args[0], "contraste: el factor")?;
            if !factor.is_finite() || factor < 0.0 {
                return Err(format!(
                    "contraste: el factor debe ser un número mayor o igual que cero (se obtuvo {})",
                    factor
                ));
            }
            derived(adjust_contrast(&img, factor))
        }
        "flip_h" | "espejo" | "mirror" => {
            expect_arity(name, args, 0)?;
            derived(flip_h(&img))
        }
        "flip_v" | "voltear" => {
            expect_arity(name, args, 0)?;
            derived(flip_v(&img))
        }
        "brightness" | "brillo" => {
            expect_arity(name, args, 1)?;
            let factor = value_to_f64(&args[0], "brightness: el factor")?;
            if !factor.is_finite() || factor < 0.0 {
                return Err(format!(
                    "brightness: el factor debe ser un número mayor o igual que cero (se obtuvo {})",
                    factor
                ));
            }
            derived(adjust_brightness(&img, factor))
        }
        "blur" | "difuminar" => {
            expect_arity(name, args, 1)?;
            let radius = value_to_usize(&args[0], "blur: el radio")?;
            derived(blur(&img, radius))
        }
        "edges" | "bordes" => {
            expect_arity(name, args, 0)?;
            derived(to_edges(&img))
        }
        "pixel" => {
            expect_arity(name, args, 2)?;
            let x = value_to_usize(&args[0], "pixel: x")?;
            let y = value_to_usize(&args[1], "pixel: y")?;
            check_pixel(&img, x, y, "pixel")?;
            let at = img.index(x, y);
            if img.channels == 1 {
                Ok(Value::Number(img.data[at] as i64))
            } else {
                Ok(Value::List(vec![
                    Value::Number(img.data[at] as i64),
                    Value::Number(img.data[at + 1] as i64),
                    Value::Number(img.data[at + 2] as i64),
                ]))
            }
        }
        "set_pixel" | "poner" => {
            expect_arity(name, args, 3)?;
            let x = value_to_usize(&args[0], "set_pixel: x")?;
            let y = value_to_usize(&args[1], "set_pixel: y")?;
            check_pixel(&img, x, y, "set_pixel")?;
            let values: Vec<u8> = if img.channels == 1 {
                match &args[2] {
                    Value::List(items) if items.len() == 1 => {
                        vec![value_to_byte(&items[0], "set_pixel: el valor")?]
                    }
                    Value::Tensor(tensor) if tensor.ndim() == 1 && tensor.numel() == 1 => {
                        vec![value_to_byte(
                            &Value::Decimal(tensor.data()[0]),
                            "set_pixel: el valor",
                        )?]
                    }
                    Value::Number(_) | Value::Decimal(_) => {
                        vec![value_to_byte(&args[2], "set_pixel: el valor")?]
                    }
                    other => {
                        return Err(format!(
                            "set_pixel: en escala de grises el valor debe ser un número, pero se obtuvo {}",
                            other.type_name()
                        ))
                    }
                }
            } else {
                match &args[2] {
                    Value::List(items) if items.len() == 3 => items
                        .iter()
                        .map(|item| value_to_byte(item, "set_pixel: cada valor"))
                        .collect::<Result<Vec<u8>, String>>()?,
                    // Ojo: `[255, 0, 0]` en AFT es un tensor 1D, no una lista.
                    Value::Tensor(tensor) if tensor.ndim() == 1 && tensor.numel() == 3 => tensor
                        .data()
                        .iter()
                        .map(|&item| {
                            value_to_byte(&Value::Decimal(item), "set_pixel: cada valor")
                        })
                        .collect::<Result<Vec<u8>, String>>()?,
                    other => {
                        return Err(format!(
                            "set_pixel: en RGB el valor debe ser una lista [r, g, b] o un tensor 1D de 3 bytes, pero se obtuvo {}",
                            other.type_name()
                        ))
                    }
                }
            };
            let channels = img.channels;
            update(id, |stored| {
                let at = stored.index(x, y);
                stored.data[at..at + channels].copy_from_slice(&values);
            })?;
            Ok(Value::Nil)
        }
        "mean" | "promedio" => {
            expect_arity(name, args, 0)?;
            Ok(Value::List(
                channel_means(&img)
                    .into_iter()
                    .map(Value::Decimal)
                    .collect(),
            ))
        }
        "describe" | "analizar" => {
            expect_arity(name, args, 0)?;
            let stats = compute_stats(&img);
            Ok(Value::Str(describe_text(&img, &stats)))
        }
        "stats" | "estadisticas" => {
            expect_arity(name, args, 0)?;
            let stats = compute_stats(&img);
            Ok(stats_model(&img, &stats))
        }
        "histogram" | "histograma" => {
            expect_arity(name, args, 0)?;
            histogram_tensor(&img)
        }
        "clone" | "copia" => {
            expect_arity(name, args, 0)?;
            derived(img.clone())
        }
        "save" | "guardar" => {
            expect_arity(name, args, 1)?;
            let path = expect_str(&args[0], "save: la ruta")?;
            save_to_path(&img, &path)?;
            update(id, |stored| stored.path = Some(path.clone()))?;
            Ok(Value::Bool(true))
        }
        "ancho" | "width" => {
            expect_arity(name, args, 0)?;
            Ok(Value::Number(img.width as i64))
        }
        "alto" | "height" => {
            expect_arity(name, args, 0)?;
            Ok(Value::Number(img.height as i64))
        }
        "canales" | "channels" => {
            expect_arity(name, args, 0)?;
            Ok(Value::Number(img.channels as i64))
        }
        "ruta" | "path" => {
            expect_arity(name, args, 0)?;
            Ok(Value::Str(img.path.clone().unwrap_or_default()))
        }
        _ => Err(format!(
            "La imagen no tiene el método '{}'. Métodos disponibles: {} (propiedades: ancho, alto, canales, ruta)",
            name, METHOD_NAMES
        )),
    }
}

/// Propiedades de una imagen: `ancho`, `alto`, `canales`, `ruta`.
pub fn property(id: usize, member: &str) -> Result<Value, String> {
    let img = snapshot(id)?;
    match member {
        "ancho" | "width" => Ok(Value::Number(img.width as i64)),
        "alto" | "height" => Ok(Value::Number(img.height as i64)),
        "canales" | "channels" => Ok(Value::Number(img.channels as i64)),
        "ruta" | "path" => Ok(Value::Str(img.path.clone().unwrap_or_default())),
        _ => Err(format!(
            "'imagen' no tiene la propiedad '{}'. Propiedades: ancho, alto, canales, ruta. Métodos: {}",
            member, METHOD_NAMES
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(width: usize, height: usize, channels: usize, pixel: &[u8]) -> Img {
        let mut data = Vec::with_capacity(width * height * channels);
        for _ in 0..width * height {
            data.extend_from_slice(&pixel[..channels]);
        }
        Img {
            width,
            height,
            channels,
            data,
            path: None,
        }
    }

    #[test]
    fn ppm_binario_y_texto() {
        let bytes: Vec<u8> = [
            b"P6\n# comentario\n2 1\n255\n".as_slice(),
            &[255, 0, 0, 0, 255, 0],
        ]
        .concat();
        let img = parse_netpbm(&bytes).unwrap();
        assert_eq!((img.width, img.height, img.channels), (2, 1, 3));
        assert_eq!(img.data, [255, 0, 0, 0, 255, 0]);

        let gray = parse_netpbm(b"P5\n1 2\n255\n\x0a\xc8").unwrap();
        assert_eq!(gray.channels, 1);
        assert_eq!(gray.data, [10, 200]);

        let text = parse_netpbm(b"P3\n1 1\n100\n100 50 0\n").unwrap();
        assert_eq!(text.data, [255, 128, 0]); // escalado desde maxval 100

        assert!(parse_netpbm(b"P6\n2 1\n255\n\x01").is_err()); // truncado
        assert!(parse_netpbm(b"P9\n1 1\n255\n\x00").is_err()); // magia inválida

        // PGM binario de 16 bits: muestras big-endian escaladas a 8 bits
        // (0 -> 0, 32768 -> 128 aprox., 65535 -> 255 con maxval 65535).
        let gray16: Vec<u8> = [
            b"P5\n3 1\n65535\n".as_slice(),
            &[0x00, 0x00, 0x80, 0x00, 0xFF, 0xFF],
        ]
        .concat();
        let img16 = parse_netpbm(&gray16).unwrap();
        assert_eq!(img16.data, [0, 128, 255]);
        // PPM de texto de 16 bits: 65535 -> 255, 32768 -> 128, 0 -> 0.
        let text16 = parse_netpbm(b"P3\n1 1\n65535\n65535 32768 0\n").unwrap();
        assert_eq!(text16.data, [255, 128, 0]);
        // Binario 16 bits truncado (falta la segunda mitad de una muestra).
        let trunc16: Vec<u8> = [b"P5\n2 1\n65535\n".as_slice(), &[0x00, 0x00, 0x00]].concat();
        assert!(parse_netpbm(&trunc16).is_err());
        // maxval por encima de 65535: error claro.
        assert!(parse_netpbm(b"P5\n1 1\n70000\n\x00\x00").is_err());

        // Roundtrip PPM.
        let img = solid(2, 1, 3, &[1, 2, 3]);
        let encoded = encode_netpbm(&img);
        let back = parse_netpbm(&encoded).unwrap();
        assert_eq!(back.data, [1, 2, 3, 1, 2, 3]);
    }

    #[test]
    fn bmp_roundtrip_y_padding() {
        // Ancho 3: la fila de 24 bits mide 9 bytes y se rellena a 12.
        let mut img = solid(3, 2, 3, &[10, 20, 30]);
        img.data[6] = 99; // corazón del cambio en el segundo píxel de arriba
        let encoded = encode_bmp(&img);
        assert_eq!(encoded.len(), 54 + 12 * 2);
        let back = parse_bmp(&encoded).unwrap();
        assert_eq!((back.width, back.height, back.channels), (3, 2, 3));
        assert_eq!(back.data, img.data);

        let gray = solid(2, 1, 1, &[77]);
        let back = parse_bmp(&encode_bmp(&gray)).unwrap();
        assert_eq!(back.data, [77, 77, 77, 77, 77, 77]);

        assert!(parse_bmp(b"BM corto").is_err());
        assert!(decode(b"\x89PNG\r\n").is_err()); // PNG truncado
    }

    #[test]
    fn operaciones_basicas() {
        let img = Img {
            width: 2,
            height: 2,
            channels: 1,
            data: vec![0, 100, 200, 255],
            path: None,
        };
        assert_eq!(flip_h(&img).data, [100, 0, 255, 200]);
        assert_eq!(flip_v(&img).data, [200, 255, 0, 100]);

        let resized = resize(&img, 4, 1);
        assert_eq!((resized.width, resized.height), (4, 1));
        assert_eq!(resized.data, [0, 0, 100, 100]);

        let cropped = crop(&img, 1, 0, 1, 2).unwrap();
        assert_eq!(cropped.data, [100, 255]);
        assert!(crop(&img, 1, 0, 2, 1).is_err());

        assert_eq!(adjust_brightness(&img, 0.5).data, [0, 50, 100, 128]);
        assert_eq!(adjust_brightness(&img, 2.0).data, [0, 200, 255, 255]);

        let uniform = solid(4, 4, 1, &[128]);
        assert_eq!(blur(&uniform, 2).data, uniform.data);
        assert!(to_edges(&uniform).data.iter().all(|&v| v == 0));

        let mut step = solid(4, 1, 1, &[0]);
        step.data[2] = 255;
        step.data[3] = 255;
        assert!(to_edges(&step).data.iter().any(|&v| v > 64));
    }

    #[test]
    fn colores_y_descripcion() {
        assert_eq!(color_name(255.0, 0.0, 0.0), "rojo");
        assert_eq!(color_name(0.0, 200.0, 0.0), "verde");
        assert_eq!(color_name(0.0, 0.0, 240.0), "azul");
        assert_eq!(color_name(0.0, 0.0, 0.0), "negro");
        assert_eq!(color_name(255.0, 255.0, 255.0), "blanco");
        assert_eq!(color_name(128.0, 128.0, 128.0), "gris");

        let red = solid(4, 4, 3, &[220, 10, 10]);
        let stats = compute_stats(&red);
        assert_eq!(stats.dominant, "rojo");
        assert!(stats.brightness < 0.55);
        let text = describe_text(&red, &stats);
        assert!(text.contains("color predominante: rojo"), "texto: {}", text);
        assert!(text.contains("4x4"), "texto: {}", text);

        let dark = solid(2, 2, 3, &[5, 5, 8]);
        assert_eq!(brightness_word(compute_stats(&dark).brightness), "oscura");
    }

    #[test]
    fn histograma_en_bins() {
        // 3 píxeles negros (bin 0) y 6 blancos (bin 15) en gris.
        let mut img = solid(3, 3, 1, &[255]);
        for value in img.data.iter_mut().take(3) {
            *value = 0;
        }
        match histogram_tensor(&img).unwrap() {
            Value::Tensor(tensor) => {
                assert_eq!(tensor.shape(), [16]);
                assert_eq!(tensor.data()[0], 3.0);
                assert_eq!(tensor.data()[15], 6.0);
                assert_eq!(tensor.data()[1..15].iter().sum::<f64>(), 0.0);
            }
            other => panic!("se esperaba tensor, se obtuvo {}", other.type_name()),
        }
    }

    const PNG_RGB_3X2: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 3, 0, 0, 0, 2, 8, 2,
        0, 0, 0, 18, 22, 241, 77, 0, 0, 0, 20, 73, 68, 65, 84, 120, 156, 99, 248, 207, 192, 192, 0,
        198, 140, 92, 34, 114, 16, 0, 0, 49, 51, 3, 239, 38, 196, 119, 32, 0, 0, 0, 0, 73, 69, 78,
        68, 174, 66, 96, 130,
    ];
    const PNG_PAL_2X2: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0, 0, 2, 8, 3,
        0, 0, 0, 69, 104, 253, 22, 0, 0, 0, 6, 80, 76, 84, 69, 200, 10, 20, 30, 40, 220, 9, 151,
        67, 80, 0, 0, 0, 14, 73, 68, 65, 84, 120, 156, 99, 96, 96, 100, 98, 252, 15, 0, 1, 17, 1,
        4, 124, 209, 118, 88, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ];

    // RGB 8x8 Adam7 generado con Python (zlib real, filtros rotando por
    // fila de pasada) y verificado contra Pillow.
    const PNG_ADAM7_RGB_8X8: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 8, 0, 0, 0, 8, 8, 2,
        0, 0, 1, 60, 106, 25, 74, 0, 0, 0, 133, 73, 68, 65, 84, 120, 156, 99, 96, 96, 56, 193, 216,
        32, 50, 135, 73, 160, 96, 202, 132, 150, 12, 102, 7, 174, 77, 11, 36, 117, 89, 4, 10, 206,
        8, 136, 92, 97, 224, 176, 88, 231, 225, 52, 163, 195, 167, 233, 68, 88, 14, 163, 196, 138,
        42, 7, 174, 87, 16, 196, 164, 192, 186, 55, 129, 127, 249, 2, 201, 137, 15, 148, 171, 153,
        37, 172, 93, 85, 20, 95, 64, 16, 11, 135, 197, 51, 14, 174, 87, 16, 196, 96, 177, 54, 191,
        98, 123, 228, 142, 131, 206, 63, 78, 235, 50, 178, 200, 236, 86, 96, 253, 138, 137, 152,
        64, 90, 176, 33, 102, 190, 36, 115, 17, 249, 119, 152, 8, 108, 9, 235, 87, 76, 4, 0, 243,
        155, 72, 151, 237, 125, 7, 194, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ];
    // Gris 2 bits 7x5 Adam7 (muestras empaquetadas dentro de cada pasada).
    const PNG_ADAM7_GRAY2_7X5: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 7, 0, 0, 0, 5, 2, 0,
        0, 0, 1, 145, 70, 129, 51, 0, 0, 0, 32, 73, 68, 65, 84, 120, 156, 99, 96, 96, 100, 96, 98,
        96, 88, 192, 184, 128, 73, 137, 161, 132, 177, 132, 137, 129, 97, 227, 6, 198, 141, 255, 1,
        39, 255, 5, 102, 103, 3, 104, 43, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ];

    #[test]
    fn png_rgb_y_paleta() {
        let img = parse_png(PNG_RGB_3X2).unwrap();
        assert_eq!((img.width, img.height, img.channels), (3, 2, 3));
        assert_eq!(
            img.data,
            [255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30, 40, 50, 60, 70, 80, 90]
        );
        let pal = parse_png(PNG_PAL_2X2).unwrap();
        assert_eq!((pal.width, pal.height, pal.channels), (2, 2, 3));
        assert_eq!(
            pal.data,
            [200, 10, 20, 30, 40, 220, 30, 40, 220, 200, 10, 20]
        );
        // Roundtrip por nuestro encoder (bloques almacenados).
        let encoded = encode_png(&img);
        let back = parse_png(&encoded).unwrap();
        assert_eq!((back.width, back.height, back.channels), (3, 2, 3));
        assert_eq!(back.data, img.data);
    }

    #[test]
    fn png_adam7_rgb_y_gris2() {
        let img = parse_png(PNG_ADAM7_RGB_8X8).unwrap();
        assert_eq!((img.width, img.height, img.channels), (8, 8, 3));
        let mut expected = Vec::new();
        for y in 0..8u32 {
            for x in 0..8u32 {
                expected.push(((x * 32 + y * 4) % 256) as u8);
                expected.push(((x * 5 + y * 28) % 256) as u8);
                expected.push(((200u32).wrapping_sub(x * 11 + y * 13) % 256) as u8);
            }
        }
        assert_eq!(img.data, expected);

        let gray = parse_png(PNG_ADAM7_GRAY2_7X5).unwrap();
        assert_eq!((gray.width, gray.height, gray.channels), (7, 5, 1));
        let mut expected = Vec::new();
        for y in 0..5u32 {
            for x in 0..7u32 {
                expected.push((((x + 2 * y) % 4) * 85) as u8);
            }
        }
        assert_eq!(gray.data, expected);
    }

    #[test]
    fn jpeg_baseline_gris_rgb_rst_y_errores() {
        // Fixtures reales generados con Pillow (ver tests/fixtures/);
        // los valores esperados salen de decodificarlos con Pillow.
        fn close(value: u8, expected: i32, tol: i32) -> bool {
            (value as i32 - expected).abs() <= tol
        }
        fn pixel(img: &Img, x: usize, y: usize) -> &[u8] {
            let at = (y * img.width + x) * img.channels;
            &img.data[at..at + img.channels]
        }

        let gray = parse_jpeg(include_bytes!("../../tests/fixtures/jpg_gray_16x16.jpg")).unwrap();
        assert_eq!((gray.width, gray.height, gray.channels), (16, 16, 1));
        assert!(close(pixel(&gray, 0, 0)[0], 0, 3));
        assert!(close(pixel(&gray, 8, 8)[0], 191, 3));
        assert!(close(pixel(&gray, 15, 15)[0], 103, 3));

        let rgb = parse_jpeg(include_bytes!("../../tests/fixtures/jpg_rgb_24x16.jpg")).unwrap();
        assert_eq!((rgb.width, rgb.height, rgb.channels), (24, 16, 3));
        let corner = pixel(&rgb, 23, 15);
        assert!(close(corner[0], 231, 6), "{:?}", corner);
        assert!(close(corner[1], 237, 6), "{:?}", corner);
        assert!(close(corner[2], 137, 6), "{:?}", corner);

        let solid = parse_jpeg(include_bytes!("../../tests/fixtures/jpg_solid_16x16.jpg")).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                let p = pixel(&solid, x, y);
                assert!(
                    close(p[0], 200, 3) && close(p[1], 30, 3) && close(p[2], 90, 3),
                    "pixel ({},{}): {:?}",
                    x,
                    y,
                    p
                );
            }
        }

        // Intervalos de reinicio (RST): centros de bloque exactos.
        let rst = parse_jpeg(include_bytes!("../../tests/fixtures/jpg_rst_32x16.jpg")).unwrap();
        assert_eq!((rst.width, rst.height, rst.channels), (32, 16, 1));
        let centers = [0u8, 100, 255, 200, 200, 255, 100, 0];
        for (i, expected) in centers.iter().enumerate() {
            let (x, y) = ((i % 4) * 8 + 4, (i / 4) * 8 + 4);
            assert_eq!(pixel(&rst, x, y)[0], *expected, "bloque {}", i);
        }

        // Frame MJPEG de ffmpeg (testsrc 32x24): su tabla Huffman viene
        // optimizada y con los símbolos fuera de orden ascendente
        // dentro de cada longitud; reconstruir la tabla por longitudes
        // desincroniza el scan ("coeficiente AC fuera del bloque").
        let ffmpeg_frame =
            parse_jpeg(include_bytes!("../../tests/fixtures/jpg_ffmpeg_32x24.jpg")).unwrap();
        assert_eq!(
            (
                ffmpeg_frame.width,
                ffmpeg_frame.height,
                ffmpeg_frame.channels
            ),
            (32, 24, 3)
        );
        let center = pixel(&ffmpeg_frame, 16, 12);
        assert!(close(center[0], 255, 4), "{:?}", center);
        assert!(close(center[1], 255, 4), "{:?}", center);
        assert!(close(center[2], 1, 4), "{:?}", center);

        // Progresivo: error claro, nunca un panic ni basura.
        let err = parse_jpeg(include_bytes!(
            "../../tests/fixtures/jpg_progressive_16x16.jpg"
        ))
        .unwrap_err();
        assert!(err.contains("progresivo"), "{}", err);
        // Truncado y basura.
        let gray_bytes = include_bytes!("../../tests/fixtures/jpg_gray_16x16.jpg");
        assert!(parse_jpeg(&gray_bytes[..120]).is_err());
        assert!(parse_jpeg(b"esto no es un jpeg").is_err());
        // Id de tabla de cuantización fuera de rango en el SOF: error, no panic.
        let mut bad_tq = gray_bytes.to_vec();
        let sof = bad_tq.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
        bad_tq[sof + 12] = 15;
        let err = parse_jpeg(&bad_tq).unwrap_err();
        assert!(err.contains("cuantización inválida"), "{}", err);
        // Barrido de truncados y mutaciones: nunca debe paniquear
        // (el resultado puede ser Ok o Err, pero sin panic).
        for cut in (0..gray_bytes.len()).step_by(37) {
            let _ = parse_jpeg(&gray_bytes[..cut]);
        }
        for at in (0..gray_bytes.len()).step_by(29) {
            let mut mutated = gray_bytes.to_vec();
            mutated[at] ^= 0x55;
            let _ = parse_jpeg(&mutated);
        }
    }

    #[test]
    fn png_errores() {
        // Método de entrelazado inválido (2): error claro.
        let mut interlaced = PNG_RGB_3X2.to_vec();
        let pos = interlaced.windows(4).position(|w| w == b"IHDR").unwrap();
        interlaced[pos + 16] = 2;
        let err = parse_png(&interlaced).unwrap_err();
        assert!(err.contains("método de entrelazado 2 inválido"), "{}", err);
        // Truncado a la mitad.
        assert!(parse_png(&PNG_RGB_3X2[..40]).is_err());
    }

    #[test]
    fn huffman_jpeg_respeta_orden_dht() {
        // Dos símbolos de longitud 1 en orden no ascendente, como los
        // trae una tabla optimizada: código 0 -> 200, código 1 -> 10.
        let mut counts = [0u16; 17];
        counts[1] = 2;
        let table = Huffman::from_counts_symbols(&counts, &[200, 10]).unwrap();
        let mut reader = JpegBits {
            data: &[0b0100_0000],
            pos: 0,
            cur: 0,
            left: 0,
        };
        assert_eq!(table.decode_jpeg(&mut reader).unwrap(), 200);
        assert_eq!(table.decode_jpeg(&mut reader).unwrap(), 10);
        // Conteos que no coinciden con los símbolos: error, no panic.
        assert!(Huffman::from_counts_symbols(&counts, &[1]).is_err());
    }

    #[test]
    fn resolve_y_errores() {
        assert!(matches!(
            resolve_member("vision", "load").unwrap(),
            Value::NativeFn(_)
        ));
        assert!(matches!(
            resolve_member("vision", "analizar").unwrap(),
            Value::NativeFn(_)
        ));
        let error = resolve_member("vision", "noexiste").unwrap_err();
        assert!(error.contains("no tiene 'noexiste'"), "{}", error);
        // Sub-namespace de video: `vision.live` es librería y `.on` función.
        assert!(matches!(
            resolve_member("vision", "live").unwrap(),
            Value::Library(_)
        ));
        assert!(matches!(
            resolve_member("vision.live", "on").unwrap(),
            Value::NativeFn(id) if id == "vision.live.on"
        ));
        let error = resolve_member("vision.live", "noexiste").unwrap_err();
        assert!(error.contains("vision.live"), "{}", error);
    }
}
