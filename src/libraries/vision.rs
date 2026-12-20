//! Librería `vision`: imágenes simples para TensorLang, sin dependencias.
//!
//! `collect vision` registra proxies livianos; ninguna imagen se carga
//! hasta llamar a una función. Las imágenes viven en un registro global
//! y el lenguaje las referencia con `Value::Image(id)`.
//!
//! Formatos: BMP (24/32 bits sin comprimir), PPM/PGM (P6/P5 binario y
//! P3/P2 texto) y PNG 8 bits sin entrelazar (tipos de color 0/2/3/4/6,
//! con inflate propio). JPG todavía no está soportado. Al guardar, la
//! extensión manda: `.bmp`, `.ppm`, `.pgm`, `.png`.
//!
//! API pública:
//!
//! | Llamada | Devuelve | Qué hace |
//! |---|---|---|
//! | `vision.load(ruta)` | imagen | Carga un BMP o PPM/PGM |
//! | `vision.create(ancho, alto)` | imagen | Imagen negra RGB nueva |
//! | `vision.from_tensor(t, ancho, alto[, canales])` | imagen | Bytes 0..255 desde un tensor |
//! | `vision.save(img, ruta)` | `bool` | Guarda según la extensión (`.bmp`, `.ppm`, `.pgm`) |
//! | `vision.describe(img)` | `stringt` | Frase simple: tamaño, brillo, color predominante y bordes |
//! | `vision.stats(img)` | `Model` | `ancho`, `alto`, `canales`, `brillo`, `brillo_texto`, `color_dominante`, `rojo`, `verde`, `azul`, `es_oscura`, `bordes`, `ruta` |
//! | `vision.tensor(img)` | tensor | Píxeles 0..255 con forma `[alto, ancho, canales]` |
//! | `vision.tensor_norm(img)` | tensor | Ídem, valores 0..1 (directo para un modelo) |
//! | `vision.histogram(img)` | tensor | Histograma de grises en 16 bins (forma `[16]`) |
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
//! | `flip_h()` / `flip_v()` | Espeja horizontal / voltea vertical |
//! | `brightness(factor)` | Multiplica el brillo (1 = igual, 0.5 = mitad, 0 = negro) |
//! | `blur(radio)` | Difumina con caja separable (~radio en píxeles) |
//! | `edges()` | Bordes Sobel en escala de grises |
//! | `pixel(x, y)` | `List` `[r, g, b]` o número si es gris |
//! | `set_pixel(x, y, valor)` | Pone un píxel (lista `[r, g, b]` o tensor 1D en RGB; número en grises) |
//! | `mean()` | Promedios por canal (0..255) |
//! | `describe()` / `stats()` / `histogram()` | Igual que las funciones de módulo |
//! | `clone()` | Copia independiente |
//! | `save(ruta)` | Guarda según la extensión; devuelve `true` |

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::tensor::Tensor;
use crate::value::Value;

static REGISTRY: OnceLock<Mutex<HashMap<usize, Img>>> = OnceLock::new();
static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

/// Tope de píxeles al cargar/crear (un RGB son ~3 bytes por píxel).
const MAX_PIXELS: usize = 50_000_000;
const MEMBERS: &str =
    "load, create, from_tensor, save, describe, stats, tensor, tensor_norm, histogram";
const METHOD_NAMES: &str = "tensor, tensor_norm, gray, rgb, resize, crop, flip_h, flip_v, brightness, blur, edges, pixel, set_pixel, mean, describe, stats, histogram, clone, save";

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

fn snapshot(id: usize) -> Result<Img, String> {
    let registry = lock_registry()?;
    registry
        .get(&id)
        .cloned()
        .ok_or_else(|| format!("No existe una imagen con id {}", id))
}

fn update<F: FnOnce(&mut Img)>(id: usize, f: F) -> Result<(), String> {
    let mut registry = lock_registry()?;
    match registry.get_mut(&id) {
        Some(img) => {
            f(img);
            Ok(())
        }
        None => Err(format!("No existe una imagen con id {}", id)),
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
    vec![("vision".to_string(), Value::Library("vision".to_string()))]
}

pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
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
    if maxval == 0 || maxval > 255 {
        return Err(format!(
            "valor máximo {} no soportado (máximo 255; el muestreo de 16 bits no está soportado)",
            maxval
        ));
    }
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
        if available.len() < needed {
            return Err(format!(
                "datos incompletos: se esperaban {} bytes de píxeles y hay {}",
                needed,
                available.len()
            ));
        }
        available[..needed]
            .iter()
            .map(|&b| scale_sample(b as u32, maxval))
            .collect()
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
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Huffman, String> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len > 15 {
                return Err("DEFLATE: longitud de código Huffman inválida".to_string());
            }
            counts[len as usize] += 1;
        }
        counts[0] = 0;
        let mut left: i32 = 1;
        for &count in counts.iter().skip(1) {
            left <<= 1;
            left -= count as i32;
            if left < 0 {
                return Err("DEFLATE: tabla de Huffman sobre-suscrita".to_string());
            }
        }
        let mut offsets = [0u16; 17];
        for len in 1..=15 {
            offsets[len + 1] = offsets[len] + counts[len];
        }
        let mut symbols = vec![0u16; lengths.iter().filter(|&&l| l > 0).count()];
        for (symbol, &len) in lengths.iter().enumerate() {
            if len > 0 {
                symbols[offsets[len as usize] as usize] = symbol as u16;
                offsets[len as usize] += 1;
            }
        }
        Ok(Huffman { counts, symbols })
    }

    fn decode(&self, reader: &mut BitReader) -> Result<u16, String> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..=15 {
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
    let mut reader = BitReader { data, bit_pos: 16 };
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
    if interlace != 0 {
        return Err("PNG entrelazado (Adam7) todavía no soportado".to_string());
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
    let expected = (row_bytes + 1) * height;
    if raw.len() < expected {
        return Err(format!(
            "PNG: datos de imagen incompletos (se esperaban {} bytes y hay {})",
            expected,
            raw.len()
        ));
    }
    // Desfiltrar cada fila (None/Sub/Up/Average/Paeth).
    let mut unfiltered = vec![0u8; row_bytes * height];
    for y in 0..height {
        let row_start = y * (row_bytes + 1);
        let filter = raw[row_start];
        for i in 0..row_bytes {
            let left = if i >= bpp {
                unfiltered[y * row_bytes + i - bpp]
            } else {
                0
            };
            let up = if y == 0 {
                0
            } else {
                unfiltered[(y - 1) * row_bytes + i]
            };
            let up_left = if y == 0 || i < bpp {
                0
            } else {
                unfiltered[(y - 1) * row_bytes + i - bpp]
            };
            let pred = match filter {
                0 => 0,
                1 => left,
                2 => up,
                3 => ((left as u16 + up as u16) / 2) as u8,
                4 => paeth(left, up, up_left),
                _ => return Err(format!("PNG: filtro de fila inválido ({})", filter)),
            };
            unfiltered[y * row_bytes + i] = raw[row_start + 1 + i].wrapping_add(pred);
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

fn decode(bytes: &[u8]) -> Result<Img, String> {
    if bytes.starts_with(b"\x89PNG") {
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
            "formato de imagen no soportado (soportados: BMP sin comprimir, PPM/PGM y PNG 8 bits; JPG todavía no)"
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
    fn png_errores() {
        // Entrelazado (Adam7): byte de interlace en IHDR a 1 => error claro.
        let mut interlaced = PNG_RGB_3X2.to_vec();
        let pos = interlaced.windows(4).position(|w| w == b"IHDR").unwrap();
        interlaced[pos + 16] = 1;
        let err = parse_png(&interlaced).unwrap_err();
        assert!(err.contains("entrelazado"), "{}", err);
        // Truncado a la mitad.
        assert!(parse_png(&PNG_RGB_3X2[..40]).is_err());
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
    }
}
