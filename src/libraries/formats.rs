//! Librería `formats`: formatos de pesos definidos por el usuario.
//!
//! En vez de los formatos fijos (`save_params` JSON, `guardar_int8`
//! `.tli`), el usuario crea **su** formato —un nombre que hace de
//! magic más una extensión— y guarda/carga los pesos con ese layout.
//! El formato no es solo la extensión: define cómo están construidos
//! los bytes (magic, versión y entradas por tensor).
//!
//! `collect formats` registra proxies livianos; ningún formato se
//! crea hasta llamar a `formats.formats(nombre[, ext])` (atajo:
//! `formato(nombre[, ext])`). Los formatos creados viven en un
//! registro global y el lenguaje los referencia con
//! `Value::Format(id)`.
//!
//! API pública:
//!
//! | Llamada | Devuelve | Qué hace |
//! |---|---|---|
//! | `formats.formats(nombre[, ext])` | formato | Crea un formato (magic = nombre, 1–8 bytes). La extensión se deriva del nombre en minúsculas salvo que se pase explícita |
//! | `formato(nombre[, ext])` | formato | Atajo de `formats.formats(...)` |
//! | `formats.reservadas()` | lista | Extensiones que ningún formato puede usar (SO, lenguajes, internos) |
//! | `formats.es_reservada(ext)` | bool | `true` si la extensión está reservada |
//! | `f.guardar(ruta, params)` | bool | Guarda los tensores exactos (f64) en `ruta` con el layout del formato |
//! | `f.guardar_f32(ruta, params)` | bool | Igual pero en f32 (mitad de bytes por valor; pierde precisión) |
//! | `f.guardar_int8(ruta, params)` | bool | Igual pero cuantizando cada tensor a int8 (con escala) |
//! | `f.guardar_f16(ruta, params)` | bool | Igual pero en f16 (2 bytes por valor; v3) |
//! | `f.guardar_int8_canal(ruta, params)` | bool | Int8 con escala por fila en matrices 2D (v3); mucho menor error si las filas difieren en magnitud |
//! | `f.guardar_sparse(ruta, params)` | bool | Guardado disperso: huecos de ceros + valores (v3); ideal para pesos podados |
//! | `f.cargar(ruta)` | lista | Lee `ruta` y devuelve los tensores (f64 reconstruidos); falla si la magic no es la del formato |
//! | `f.cargar_modelo(ruta)` | model | Igual que `cargar` pero devuelve un `model` con los nombres guardados (`t0`, `t1`… si no tenían) |
//! | `f.cargar_en(ruta, vars)` | bool | Carga los pesos **en** las variables dadas (valida cantidad y formas), sin crear tensores nuevos |
//! | `f.inspeccionar(ruta)` | model | `formato`, `version`, `bytes_archivo`, `con_crc`, `crc_ok`, `tensors` [{nombre, forma, dtype, numel}] sin cargar los datos |
//! | `f.es_valido(ruta)` | bool | `true` si el archivo existe y empieza con la magic del formato |
//! | `f.extension()` / `f.extension` | stringt | Extensión del formato (sin punto) |
//! | `f.nombre()` / `f.nombre` | stringt | Nombre/magic del formato |
//!
//! `params` puede ser una lista de tensores/variables `var(...)`, un
//! `model` (los nombres de campo se guardan como nombre de cada
//! tensor) o un solo tensor/variable.
//!
//! **Layout** (todo little-endian; la v1 sin checksum también se lee):
//!
//! ```text
//! [0..8]  magic (nombre, padding con \0)
//! u32     versión (2, o 3 si algún tensor usa los dtype nuevos)
//! u32     cantidad de tensores
//! por tensor:
//!   u16 + bytes   nombre (vacío si vino de una lista)
//!   u32           ndim
//!   u64 × ndim    dimensiones
//!   u8            dtype: 0 = f64, 1 = f32, 2 = f16, 3 = int8,
//!                 4 = int8 por canal, 5 = sparse
//!   u64           numel
//!   datos: f64 × numel                       (dtype 0)
//!        | f32 × numel                       (dtype 1)
//!        | u16 × numel (bits f16)            (dtype 2)
//!        | f64 escala + i8×numel             (dtype 3, simétrico, zp = 0)
//!        | u64 filas + f64×filas + i8×numel  (dtype 4, escala por fila)
//!        | u64 nnz + (u32 hueco + f64)×nnz   (dtype 5, sparse)
//! u32     CRC32 de todo lo anterior (v2 y v3): `cargar` lo verifica y
//!         un archivo corrupto falla con «checksum inválido»
//! ```

use std::collections::HashMap;
use std::io::Read;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::tensor::{Tensor, MAX_TENSOR_ELEMENTS};
use crate::value::{Value, VarHandle};

static REGISTRY: OnceLock<Mutex<HashMap<usize, FormatDef>>> = OnceLock::new();
static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

const MEMBERS: &str = "formats, formato, nuevo, reservadas, es_reservada";
const METHOD_NAMES: &str = "guardar, guardar_f32, guardar_int8, guardar_f16, guardar_int8_canal, guardar_sparse, cargar, cargar_modelo, cargar_en, inspeccionar, es_valido, extension, nombre";
const WIRE_VERSION: u32 = 2;
const WIRE_VERSION_NEW: u32 = 3;
const DTYPE_F64: u8 = 0;
const DTYPE_F32: u8 = 1;
const DTYPE_F16: u8 = 2;
const DTYPE_INT8: u8 = 3;
const DTYPE_INT8_CANAL: u8 = 4;
const DTYPE_SPARSE: u8 = 5;
const MAX_NAME_BYTES: usize = 8;
const MAX_EXTENSION_CHARS: usize = 16;
const MAX_TENSORS: u32 = 1_000_000;
const MAX_DIM: u64 = 10_000_000;

/// Extensiones que un formato de usuario no puede usar: ejecutables y
/// scripts del SO, código fuente de lenguajes (incluido `.tlang`) y
/// formatos internos de TensorLang. La comparación ignora mayúsculas
/// y un punto inicial opcional.
pub const RESERVED_EXTENSIONS: &[&str] = &[
    // SO / ejecutables y paquetes
    "exe", "dll", "bat", "cmd", "ps1", "sh", "com", "msi", "so", "dylib", "app", "jar", "deb",
    "rpm", // Lenguajes
    "tlang", "py", "rs", "c", "h", "cpp", "cc", "cxx", "hpp", "js", "mjs", "ts", "java", "class",
    "rb", "go", "lua", "pl", "php", "swift", "kt", "scala", "r", "jl", "cs", "fs",
    // Internos de TensorLang
    "tli",
];

/// Un formato definido por el usuario, ya validado.
#[derive(Clone, Debug, PartialEq)]
pub struct FormatDef {
    nombre: String,
    magic: [u8; 8],
    extension: String,
}

impl FormatDef {
    /// Crea y valida un formato. `extension` puede ser `None` (se
    /// deriva del nombre) o una extensión explícita (con o sin punto).
    pub fn new(nombre: &str, extension: Option<&str>) -> Result<FormatDef, String> {
        let magic = build_magic(nombre)?;
        let extension = match extension {
            Some(ext) => normalize_extension(ext)?,
            None => derive_extension(nombre)?,
        };
        if is_reserved(&extension) {
            return Err(format!(
                "formats.formats: la extensión '.{}' está reservada (es del SO, de un lenguaje o interna) y no puede usarse como formato; elegí otra (ver formats.reservadas())",
                extension
            ));
        }
        Ok(FormatDef {
            nombre: nombre.to_string(),
            magic,
            extension,
        })
    }

    pub fn nombre(&self) -> &str {
        &self.nombre
    }

    pub fn extension(&self) -> &str {
        &self.extension
    }
}

/// Normaliza una extensión para comparar/guardar: sin punto inicial,
/// en minúsculas.
fn normalize_extension_text(ext: &str) -> String {
    ext.trim().trim_start_matches('.').to_lowercase()
}

/// `true` si la extensión está reservada (ignora punto y mayúsculas).
pub fn is_reserved(ext: &str) -> bool {
    let normalized = normalize_extension_text(ext);
    !normalized.is_empty() && RESERVED_EXTENSIONS.contains(&normalized.as_str())
}

fn build_magic(nombre: &str) -> Result<[u8; 8], String> {
    let bytes = nombre.as_bytes();
    if bytes.is_empty() {
        return Err("formats.formats: el nombre del formato no puede estar vacío".to_string());
    }
    if bytes.len() > MAX_NAME_BYTES {
        return Err(format!(
            "formats.formats: el nombre '{}' tiene {} bytes y la magic admite hasta {}",
            nombre,
            bytes.len(),
            MAX_NAME_BYTES
        ));
    }
    if bytes.iter().any(|&b| b < 0x20 || b == 0x7f) {
        return Err(format!(
            "formats.formats: el nombre '{}' tiene caracteres de control; la magic tiene que ser texto imprimible",
            nombre
        ));
    }
    let mut magic = [0u8; 8];
    magic[..bytes.len()].copy_from_slice(bytes);
    Ok(magic)
}

fn derive_extension(nombre: &str) -> Result<String, String> {
    let ext: String = nombre
        .to_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    if ext.is_empty() {
        return Err(format!(
            "formats.formats: no se puede derivar una extensión de '{}' (debe contener letras o dígitos); pasala como segundo argumento",
            nombre
        ));
    }
    Ok(ext)
}

fn normalize_extension(ext: &str) -> Result<String, String> {
    let normalized = normalize_extension_text(ext);
    if normalized.is_empty() || normalized.len() > MAX_EXTENSION_CHARS {
        return Err(format!(
            "formats.formats: extensión inválida '{}' (1 a {} caracteres)",
            ext, MAX_EXTENSION_CHARS
        ));
    }
    if !normalized.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return Err(format!(
            "formats.formats: extensión inválida '{}' (solo letras y dígitos)",
            ext
        ));
    }
    Ok(normalized)
}

fn magic_text(magic: &[u8; 8]) -> String {
    let end = magic
        .iter()
        .rposition(|&b| b != 0)
        .map(|i| i + 1)
        .unwrap_or(0);
    String::from_utf8_lossy(&magic[..end]).into_owned()
}

/// Bindings que registra `collect formats`.
pub fn bindings() -> Vec<(String, Value)> {
    vec![
        ("formats".to_string(), Value::Library("formats".to_string())),
        (
            "formato".to_string(),
            Value::NativeFn("formats.formats".to_string()),
        ),
    ]
}

/// Resuelve un miembro de la librería `formats` (perezoso: no crea
/// ningún formato, solo valida contra los miembros conocidos).
pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    match (path, member) {
        ("formats", "formats")
        | ("formats", "formato")
        | ("formats", "nuevo")
        | ("formats", "new") => Ok(Value::NativeFn("formats.formats".to_string())),
        ("formats", "reservadas") => Ok(Value::NativeFn("formats.reservadas".to_string())),
        ("formats", "es_reservada") => Ok(Value::NativeFn("formats.es_reservada".to_string())),
        _ => Err(format!(
            "La librería '{}' no tiene '{}'. Disponibles en '{}': {}",
            path, member, path, MEMBERS
        )),
    }
}

/// Ejecuta una función nativa de esta librería. Recién acá se crea (y
/// valida) un formato y se lo registra.
pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    match id {
        "formats.formats" => {
            if args.is_empty() || args.len() > 2 {
                return Err(format!(
                    "'formats.formats' espera 1 o 2 argumentos (nombre[, extensión]), pero recibió {}",
                    args.len()
                ));
            }
            let nombre = expect_str(&args[0], "formats.formats: el nombre")?;
            let extension = if args.len() == 2 {
                Some(expect_str(&args[1], "formats.formats: la extensión")?)
            } else {
                None
            };
            let def = FormatDef::new(&nombre, extension.as_deref())?;
            register(def)
        }
        "formats.reservadas" => {
            expect_arity(id, args, 0)?;
            Ok(Value::List(
                RESERVED_EXTENSIONS
                    .iter()
                    .map(|e| Value::Str(e.to_string()))
                    .collect(),
            ))
        }
        "formats.es_reservada" => {
            expect_arity(id, args, 1)?;
            let ext = expect_str(&args[0], "formats.es_reservada: la extensión")?;
            Ok(Value::Bool(is_reserved(&ext)))
        }
        _ => Err(format!(
            "Función de librería no encontrada: '{}'. Disponibles: formats.formats, formats.reservadas, formats.es_reservada",
            id
        )),
    }
}

/// Ejecuta un método sobre un formato ya registrado (lo invoca el
/// intérprete cuando el receptor es `Value::Format(id)`).
pub fn method(id: usize, name: &str, args: &[Value]) -> Result<Value, String> {
    let def = with_format(id)?;
    match name {
        "guardar" | "save" => guardar_modo(&def, args, Mode::F64, "guardar"),
        "guardar_f32" => guardar_modo(&def, args, Mode::F32, "guardar_f32"),
        "guardar_int8" => guardar_modo(&def, args, Mode::Int8, "guardar_int8"),
        "guardar_f16" => guardar_modo(&def, args, Mode::F16, "guardar_f16"),
        "guardar_int8_canal" => guardar_modo(&def, args, Mode::Int8Canal, "guardar_int8_canal"),
        "guardar_sparse" => guardar_modo(&def, args, Mode::Sparse, "guardar_sparse"),
        "cargar" | "load" => {
            expect_arity(name, args, 1)?;
            let path = expect_str(&args[0], "cargar: la ruta")?;
            let bytes = std::fs::read(&path).map_err(|e| {
                format!("cargar: No se pudieron leer los pesos de '{}': {}", path, e)
            })?;
            let tensors = decode(&def, &bytes)?;
            Ok(Value::List(
                tensors.into_iter().map(Value::Tensor).collect(),
            ))
        }
        "cargar_modelo" | "load_model" => {
            expect_arity(name, args, 1)?;
            let path = expect_str(&args[0], "cargar_modelo: la ruta")?;
            let bytes = std::fs::read(&path).map_err(|e| {
                format!(
                    "cargar_modelo: No se pudieron leer los pesos de '{}': {}",
                    path, e
                )
            })?;
            let named = decode_named(&def, &bytes)?;
            let mut fields: Vec<(String, Value)> = Vec::with_capacity(named.len());
            for (i, (entry_name, tensor)) in named.into_iter().enumerate() {
                let field = if entry_name.is_empty() {
                    format!("t{}", i)
                } else {
                    entry_name
                };
                fields.push((field, Value::Tensor(tensor)));
            }
            Ok(Value::Model(fields))
        }
        "cargar_en" | "load_into" => {
            expect_arity(name, args, 2)?;
            let path = expect_str(&args[0], "cargar_en: la ruta")?;
            let handles = extract_handles(&args[1], "cargar_en")?;
            let bytes = std::fs::read(&path).map_err(|e| {
                format!(
                    "cargar_en: No se pudieron leer los pesos de '{}': {}",
                    path, e
                )
            })?;
            let named = decode_named(&def, &bytes)?;
            if named.len() != handles.len() {
                return Err(format!(
                    "cargar_en: el archivo tiene {} tensores y se pasaron {} variables",
                    named.len(),
                    handles.len()
                ));
            }
            for ((entry_name, tensor), handle) in named.iter().zip(handles.iter()) {
                let current = handle.borrow().data.shape().to_vec();
                if tensor.shape() != current.as_slice() {
                    return Err(format!(
                        "cargar_en: la forma {} de '{}' no coincide con la variable {}",
                        crate::tensor::format_shape(tensor.shape()),
                        entry_name,
                        crate::tensor::format_shape(&current)
                    ));
                }
            }
            for (handle, (_, tensor)) in handles.iter().zip(named) {
                handle.borrow_mut().data = tensor;
            }
            Ok(Value::Bool(true))
        }
        "inspeccionar" | "inspect" => {
            expect_arity(name, args, 1)?;
            let path = expect_str(&args[0], "inspeccionar: la ruta")?;
            inspeccionar(&def, &path)
        }
        "es_valido" => {
            expect_arity(name, args, 1)?;
            let path = expect_str(&args[0], "es_valido: la ruta")?;
            Ok(Value::Bool(has_magic(&path, &def.magic)))
        }
        "extension" => {
            expect_arity(name, args, 0)?;
            Ok(Value::Str(def.extension().to_string()))
        }
        "nombre" => {
            expect_arity(name, args, 0)?;
            Ok(Value::Str(def.nombre().to_string()))
        }
        _ => Err(format!(
            "'formato' no tiene el método '{}'. Métodos: {}",
            name, METHOD_NAMES
        )),
    }
}

/// Guarda los params con el modo pedido (f64 exacto, f32 o int8).
fn guardar_modo(def: &FormatDef, args: &[Value], mode: Mode, ctx: &str) -> Result<Value, String> {
    expect_arity(ctx, args, 2)?;
    let path = expect_str(&args[0], &format!("{}: la ruta", ctx))?;
    let items = extract_params(&args[1], ctx)?;
    let bytes = encode(def, &items, mode, ctx)?;
    std::fs::write(&path, bytes).map_err(|e| {
        format!(
            "{}: No se pudieron guardar los pesos en '{}': {}",
            ctx, path, e
        )
    })?;
    Ok(Value::Bool(true))
}

fn has_magic(path: &str, magic: &[u8; 8]) -> bool {
    let mut file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return false,
    };
    let mut head = [0u8; 8];
    file.read_exact(&mut head).is_ok() && &head == magic
}

fn lock_registry() -> Result<MutexGuard<'static, HashMap<usize, FormatDef>>, String> {
    REGISTRY
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .map_err(|_| "El registro de formatos está bloqueado por un error previo".to_string())
}

fn register(def: FormatDef) -> Result<Value, String> {
    let id = NEXT_ID.fetch_add(1, Ordering::SeqCst);
    let mut guard = lock_registry()?;
    guard.insert(id, def);
    Ok(Value::Format(id))
}

fn with_format(id: usize) -> Result<FormatDef, String> {
    let guard = lock_registry()?;
    guard
        .get(&id)
        .cloned()
        .ok_or_else(|| format!("No existe un formato con id {}", id))
}

/// Extrae `(nombre, tensor)` de los params aceptados por guardar:
/// lista de tensores/vars (nombre vacío), un `model` (nombre = campo)
/// o un solo tensor/var.
fn extract_params(value: &Value, ctx: &str) -> Result<Vec<(String, Tensor)>, String> {
    fn as_tensor(value: &Value, ctx: &str) -> Result<Tensor, String> {
        match value {
            Value::Tensor(tensor) => Ok(tensor.clone()),
            Value::Var(handle) => Ok(handle.borrow().data.clone()),
            other => Err(format!(
                "{} espera tensores o variables var(...), pero se obtuvo {}",
                ctx,
                other.type_name()
            )),
        }
    }
    let mut items = Vec::new();
    match value {
        Value::List(elements) => {
            for element in elements {
                items.push((String::new(), as_tensor(element, ctx)?));
            }
        }
        Value::Model(fields) => {
            for (name, field_value) in fields {
                items.push((name.clone(), as_tensor(field_value, ctx)?));
            }
        }
        Value::Tensor(_) | Value::Var(_) => {
            items.push((String::new(), as_tensor(value, ctx)?));
        }
        other => {
            return Err(format!(
                "{} espera una lista de tensores, un model o un tensor, pero se obtuvo {}",
                ctx,
                other.type_name()
            ));
        }
    }
    if items.is_empty() {
        return Err(format!("{} espera al menos un tensor", ctx));
    }
    Ok(items)
}

/// Rejilla int8 simétrica de un tensor: (escala, códigos i8). Misma
/// convención que `guardar_int8` de `optimizers` (zp = 0).
fn quantize(tensor: &Tensor, ctx: &str) -> Result<(f64, Vec<i8>), String> {
    let data = tensor.data();
    if data.is_empty() {
        return Err(format!("{}: tensor vacío", ctx));
    }
    if data.iter().any(|v| !v.is_finite()) {
        return Err(format!("{}: tensor con valores no finitos", ctx));
    }
    let max_abs = data.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
    let codes = data
        .iter()
        .map(|&v| (v / scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    Ok((scale, codes))
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_f64(out: &mut Vec<u8>, v: f64) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Tabla CRC32 (IEEE 802.3, la del ZIP/PNG), generada en const.
const CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = CRC_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

/// Cómo se escriben los datos de cada tensor al guardar.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    F64,
    F32,
    Int8,
    F16,
    Int8Canal,
    Sparse,
}

impl Mode {
    fn needs_v3(self) -> bool {
        matches!(self, Mode::F16 | Mode::Int8Canal | Mode::Sparse)
    }
}

fn dtype_name(dtype: u8) -> &'static str {
    match dtype {
        DTYPE_F64 => "f64",
        DTYPE_F32 => "f32",
        DTYPE_F16 => "f16",
        DTYPE_INT8 => "int8",
        DTYPE_INT8_CANAL => "int8_canal",
        DTYPE_SPARSE => "sparse",
        _ => "desconocido",
    }
}

/// Rejilla int8 por fila (canal) para matrices 2D: (escalas, códigos).
fn quantize_canal(tensor: &Tensor, ctx: &str) -> Result<(Vec<f64>, Vec<i8>), String> {
    if tensor.ndim() != 2 {
        return Err(format!(
            "{}: el modo canal requiere tensores 2D (matrices)",
            ctx
        ));
    }
    let data = tensor.data();
    if data.is_empty() {
        return Err(format!("{}: tensor vacío", ctx));
    }
    if data.iter().any(|v| !v.is_finite()) {
        return Err(format!("{}: tensor con valores no finitos", ctx));
    }
    let rows = tensor.shape()[0];
    let cols = tensor.shape()[1];
    let mut scales = Vec::with_capacity(rows);
    let mut codes: Vec<i8> = Vec::with_capacity(data.len());
    for r in 0..rows {
        let row = &data[r * cols..(r + 1) * cols];
        let max_abs = row.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        scales.push(scale);
        for &v in row {
            codes.push((v / scale).round().clamp(-127.0, 127.0) as i8);
        }
    }
    Ok((scales, codes))
}

/// f64 -> bits f16 (IEEE 754 media precisión), redondeo al más cercano par.
fn f64_to_f16_bits(v: f64) -> u16 {
    let f = v as f32;
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp_raw = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp_raw == 0xff {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let exp = exp_raw - 112;
    if exp >= 31 {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - exp) as u32;
        let rounded = m + (1u32 << (shift - 1));
        return sign | (rounded >> shift) as u16;
    }
    let mut exp_u = exp as u32;
    let mut mant = frac >> 13;
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && mant % 2 == 1) {
        mant += 1;
        if mant >= 0x400 {
            mant = 0;
            exp_u += 1;
            if exp_u >= 31 {
                return sign | 0x7c00;
            }
        }
    }
    sign | ((exp_u as u16) << 10) | mant as u16
}

fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x03ff) as f64;
    if exp == 0 {
        return sign * frac * 2f64.powi(-24);
    }
    if exp == 31 {
        return if frac == 0.0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        };
    }
    sign * (1.0 + frac / 1024.0) * 2f64.powi(exp - 15)
}

/// Serializa los items con el layout v2 del formato (versión 2 +
/// CRC32 de todo lo anterior al final; `decode` también lee la v1).
fn encode(
    def: &FormatDef,
    items: &[(String, Tensor)],
    mode: Mode,
    ctx: &str,
) -> Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(&def.magic);
    // La v3 solo aparece cuando se usan los dtype nuevos; los guardados
    // clásicos siguen siendo v2 byte a byte.
    let version = if mode.needs_v3() {
        WIRE_VERSION_NEW
    } else {
        WIRE_VERSION
    };
    push_u32(&mut out, version);
    push_u32(&mut out, items.len() as u32);
    for (name, tensor) in items {
        let name_bytes = name.as_bytes();
        if name_bytes.len() > u16::MAX as usize {
            return Err(format!("{}: nombre de tensor demasiado largo", ctx));
        }
        push_u16(&mut out, name_bytes.len() as u16);
        out.extend_from_slice(name_bytes);
        push_u32(&mut out, tensor.ndim() as u32);
        for &dim in tensor.shape() {
            push_u64(&mut out, dim as u64);
        }
        match mode {
            Mode::Int8 => {
                let (scale, codes) = quantize(tensor, ctx)?;
                out.push(DTYPE_INT8);
                push_u64(&mut out, tensor.numel() as u64);
                push_f64(&mut out, scale);
                out.extend(codes.iter().map(|&c| c as u8));
            }
            Mode::F32 => {
                out.push(DTYPE_F32);
                push_u64(&mut out, tensor.numel() as u64);
                for &v in tensor.data() {
                    out.extend_from_slice(&(v as f32).to_le_bytes());
                }
            }
            Mode::F64 => {
                out.push(DTYPE_F64);
                push_u64(&mut out, tensor.numel() as u64);
                for &v in tensor.data() {
                    push_f64(&mut out, v);
                }
            }
            Mode::F16 => {
                out.push(DTYPE_F16);
                push_u64(&mut out, tensor.numel() as u64);
                for &v in tensor.data() {
                    out.extend_from_slice(&f64_to_f16_bits(v).to_le_bytes());
                }
            }
            Mode::Int8Canal => {
                let (scales, codes) = quantize_canal(tensor, ctx)?;
                out.push(DTYPE_INT8_CANAL);
                push_u64(&mut out, tensor.numel() as u64);
                push_u64(&mut out, scales.len() as u64);
                for &s in &scales {
                    push_f64(&mut out, s);
                }
                out.extend(codes.iter().map(|&c| c as u8));
            }
            Mode::Sparse => {
                let data = tensor.data();
                let nnz = data.iter().filter(|&&v| v != 0.0).count();
                out.push(DTYPE_SPARSE);
                push_u64(&mut out, tensor.numel() as u64);
                push_u64(&mut out, nnz as u64);
                let mut gap: u32 = 0;
                for &v in data {
                    if v == 0.0 {
                        gap += 1;
                    } else {
                        push_u32(&mut out, gap);
                        push_f64(&mut out, v);
                        gap = 0;
                    }
                }
            }
        }
    }
    let crc = crc32(&out);
    push_u32(&mut out, crc);
    Ok(out)
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "archivo corrupto (desborde)".to_string())?;
        if end > self.bytes.len() {
            return Err(format!(
                "archivo corrupto (faltan bytes: offset {}, se pidieron {})",
                self.pos, n
            ));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn f64(&mut self) -> Result<f64, String> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

/// Parsea los bytes de un archivo del formato a tensores (f64).
pub fn decode(def: &FormatDef, bytes: &[u8]) -> Result<Vec<Tensor>, String> {
    Ok(decode_named(def, bytes)?
        .into_iter()
        .map(|(_, tensor)| tensor)
        .collect())
}

/// Como `decode` pero conserva el nombre guardado de cada tensor.
fn decode_named(def: &FormatDef, bytes: &[u8]) -> Result<Vec<(String, Tensor)>, String> {
    let mut probe = Cursor { bytes, pos: 0 };
    let magic = probe.take(8).map_err(|e| format!("cargar: {}", e))?;
    if magic != def.magic {
        return Err(format!(
            "cargar: no es un archivo '{}' (magic inválida: se esperaba '{}')",
            def.nombre,
            magic_text(&def.magic)
        ));
    }
    let version = probe.u32().map_err(|e| format!("cargar: {}", e))?;
    // La v2 trae CRC32 al final (sobre todo el archivo anterior); la
    // v1 es el cuerpo pelado y también se lee, sin chequeo.
    let body: &[u8] = match version {
        1 => bytes,
        2 | 3 => {
            if bytes.len() < 4 {
                return Err(
                    "cargar: archivo corrupto (demasiado corto para el checksum)".to_string(),
                );
            }
            let (body, crc_bytes) = bytes.split_at(bytes.len() - 4);
            let stored =
                u32::from_le_bytes([crc_bytes[0], crc_bytes[1], crc_bytes[2], crc_bytes[3]]);
            if crc32(body) != stored {
                return Err("cargar: checksum inválido (el archivo está corrupto)".to_string());
            }
            body
        }
        other => {
            return Err(format!(
                "cargar: versión de formato no soportada ({}, este binario lee la 1, la 2 y la {})",
                other, WIRE_VERSION_NEW
            ));
        }
    };
    let mut cur = Cursor {
        bytes: body,
        pos: 8 + 4,
    };
    let count = cur.u32().map_err(|e| format!("cargar: {}", e))?;
    if count > MAX_TENSORS {
        return Err(format!(
            "cargar: cantidad de tensores imposible ({})",
            count
        ));
    }
    let mut tensors: Vec<(String, Tensor)> = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let name_len = cur.u16().map_err(|e| format!("cargar: {}", e))? as usize;
        let name_bytes = cur.take(name_len).map_err(|e| format!("cargar: {}", e))?;
        let entry_name = String::from_utf8_lossy(name_bytes).into_owned();
        let ndim = cur.u32().map_err(|e| format!("cargar: {}", e))?;
        if ndim > 16 {
            return Err(format!(
                "cargar: tensor con demasiadas dimensiones ({})",
                ndim
            ));
        }
        let mut shape: Vec<usize> = Vec::with_capacity(ndim as usize);
        let mut product: u128 = 1;
        for _ in 0..ndim {
            let dim = cur.u64().map_err(|e| format!("cargar: {}", e))?;
            if dim > MAX_DIM {
                return Err(format!("cargar: dimensión imposible ({})", dim));
            }
            product = product.saturating_mul(dim as u128);
            shape.push(dim as usize);
        }
        let dtype = cur.u8().map_err(|e| format!("cargar: {}", e))?;
        let numel = cur.u64().map_err(|e| format!("cargar: {}", e))?;
        if product != numel as u128 {
            return Err(format!(
                "cargar: la forma {} no da {} valores",
                crate::tensor::format_shape(&shape),
                numel
            ));
        }
        if numel as usize > MAX_TENSOR_ELEMENTS {
            return Err(format!(
                "cargar: tensor demasiado grande ({} elementos, máximo {})",
                numel, MAX_TENSOR_ELEMENTS
            ));
        }
        let data: Vec<f64> = match dtype {
            DTYPE_F64 => {
                let mut values = Vec::with_capacity(numel as usize);
                for _ in 0..numel {
                    values.push(cur.f64().map_err(|e| format!("cargar: {}", e))?);
                }
                values
            }
            DTYPE_F32 => {
                let mut values = Vec::with_capacity(numel as usize);
                for _ in 0..numel {
                    let b = cur.take(4).map_err(|e| format!("cargar: {}", e))?;
                    values.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64);
                }
                values
            }
            DTYPE_INT8 => {
                let scale = cur.f64().map_err(|e| format!("cargar: {}", e))?;
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(format!("cargar: escala inválida ({})", scale));
                }
                let raw = cur
                    .take(numel as usize)
                    .map_err(|e| format!("cargar: {}", e))?;
                raw.iter().map(|&b| (b as i8 as f64) * scale).collect()
            }
            DTYPE_F16 => {
                let mut values = Vec::with_capacity(numel as usize);
                for _ in 0..numel {
                    let b = cur.take(2).map_err(|e| format!("cargar: {}", e))?;
                    values.push(f16_bits_to_f64(u16::from_le_bytes([b[0], b[1]])));
                }
                values
            }
            DTYPE_INT8_CANAL => {
                let rows = cur.u64().map_err(|e| format!("cargar: {}", e))? as usize;
                if rows == 0 || !(numel as usize).is_multiple_of(rows) {
                    return Err(format!(
                        "cargar: archivo corrupto (filas de canal inválidas: {})",
                        rows
                    ));
                }
                let cols = numel as usize / rows;
                let mut scales = Vec::with_capacity(rows);
                for _ in 0..rows {
                    let scale = cur.f64().map_err(|e| format!("cargar: {}", e))?;
                    if !scale.is_finite() || scale <= 0.0 {
                        return Err(format!("cargar: escala inválida ({})", scale));
                    }
                    scales.push(scale);
                }
                let raw = cur
                    .take(numel as usize)
                    .map_err(|e| format!("cargar: {}", e))?;
                raw.iter()
                    .enumerate()
                    .map(|(i, &b)| (b as i8 as f64) * scales[i / cols])
                    .collect()
            }
            DTYPE_SPARSE => {
                let nnz = cur.u64().map_err(|e| format!("cargar: {}", e))?;
                if nnz > numel {
                    return Err(
                        "cargar: archivo corrupto (sparse con más valores que elementos)"
                            .to_string(),
                    );
                }
                let mut values = vec![0.0f64; numel as usize];
                let mut pos_v: usize = 0;
                for _ in 0..nnz {
                    let gap = cur.u32().map_err(|e| format!("cargar: {}", e))? as usize;
                    let value = cur.f64().map_err(|e| format!("cargar: {}", e))?;
                    pos_v += gap;
                    if pos_v >= numel as usize {
                        return Err("cargar: archivo corrupto (sparse fuera de rango)".to_string());
                    }
                    values[pos_v] = value;
                    pos_v += 1;
                }
                values
            }
            other => {
                return Err(format!(
                    "cargar: dtype desconocido ({}); soportados: 0=f64, 1=f32, 2=f16, 3=int8, 4=int8_canal, 5=sparse",
                    other
                ));
            }
        };
        let tensor = Tensor::new(data, shape).map_err(|e| format!("cargar: {}", e))?;
        tensors.push((entry_name, tensor));
    }
    if cur.pos != body.len() {
        return Err(format!(
            "cargar: sobran {} bytes al final del archivo",
            body.len() - cur.pos
        ));
    }
    Ok(tensors)
}

/// Inspecciona un archivo sin materializar los tensores: recorre la
/// cabecera y salta los datos de cada entrada. Un CRC que no coincide
/// se reporta como `crc_ok=false` (no es error).
fn inspeccionar(def: &FormatDef, path: &str) -> Result<Value, String> {
    let bytes = std::fs::read(path).map_err(|e| {
        format!(
            "inspeccionar: No se pudieron leer los pesos de '{}': {}",
            path, e
        )
    })?;
    let mut probe = Cursor {
        bytes: &bytes,
        pos: 0,
    };
    let magic = probe.take(8).map_err(|e| format!("inspeccionar: {}", e))?;
    if magic != def.magic {
        return Err(format!(
            "inspeccionar: no es un archivo '{}' (magic inválida: se esperaba '{}')",
            def.nombre,
            magic_text(&def.magic)
        ));
    }
    let version = probe.u32().map_err(|e| format!("inspeccionar: {}", e))?;
    let (body, con_crc, crc_ok): (&[u8], bool, bool) = match version {
        1 => (&bytes, false, false),
        2 | 3 => {
            if bytes.len() < 4 {
                return Err("inspeccionar: archivo corrupto (demasiado corto)".to_string());
            }
            let (body, crc_bytes) = bytes.split_at(bytes.len() - 4);
            let stored =
                u32::from_le_bytes([crc_bytes[0], crc_bytes[1], crc_bytes[2], crc_bytes[3]]);
            (body, true, crc32(body) == stored)
        }
        other => {
            return Err(format!(
                "inspeccionar: versión de formato no soportada ({})",
                other
            ))
        }
    };
    let mut cur = Cursor {
        bytes: body,
        pos: 8 + 4,
    };
    let count = cur.u32().map_err(|e| format!("inspeccionar: {}", e))?;
    if count > MAX_TENSORS {
        return Err(format!(
            "inspeccionar: cantidad de tensores imposible ({})",
            count
        ));
    }
    let mut entries: Vec<Value> = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let name_len = cur.u16().map_err(|e| format!("inspeccionar: {}", e))? as usize;
        let name_bytes = cur
            .take(name_len)
            .map_err(|e| format!("inspeccionar: {}", e))?;
        let entry_name = String::from_utf8_lossy(name_bytes).into_owned();
        let ndim = cur.u32().map_err(|e| format!("inspeccionar: {}", e))?;
        if ndim > 16 {
            return Err(format!(
                "inspeccionar: tensor con demasiadas dimensiones ({})",
                ndim
            ));
        }
        let mut shape: Vec<usize> = Vec::with_capacity(ndim as usize);
        let mut product: u128 = 1;
        for _ in 0..ndim {
            let dim = cur.u64().map_err(|e| format!("inspeccionar: {}", e))?;
            if dim > MAX_DIM {
                return Err(format!("inspeccionar: dimensión imposible ({})", dim));
            }
            product = product.saturating_mul(dim as u128);
            shape.push(dim as usize);
        }
        let dtype = cur.u8().map_err(|e| format!("inspeccionar: {}", e))?;
        let numel = cur.u64().map_err(|e| format!("inspeccionar: {}", e))?;
        if product != numel as u128 || numel as usize > MAX_TENSOR_ELEMENTS {
            return Err("inspeccionar: archivo corrupto (forma/numel inválidos)".to_string());
        }
        let skip: u128 = match dtype {
            DTYPE_F64 => numel as u128 * 8,
            DTYPE_F32 => numel as u128 * 4,
            DTYPE_F16 => numel as u128 * 2,
            DTYPE_INT8 => 8 + numel as u128,
            DTYPE_INT8_CANAL => {
                let rows = cur.u64().map_err(|e| format!("inspeccionar: {}", e))?;
                if rows == 0 || !numel.is_multiple_of(rows) {
                    return Err("inspeccionar: archivo corrupto (filas de canal inválidas)".to_string());
                }
                rows as u128 * 8 + numel as u128
            }
            DTYPE_SPARSE => {
                let nnz = cur.u64().map_err(|e| format!("inspeccionar: {}", e))?;
                if nnz > numel {
                    return Err(
                        "inspeccionar: archivo corrupto (sparse con más valores que elementos)"
                            .to_string(),
                    );
                }
                nnz as u128 * 12
            }
            other => {
                return Err(format!(
                    "inspeccionar: dtype desconocido ({}); soportados: 0=f64, 1=f32, 2=f16, 3=int8, 4=int8_canal, 5=sparse",
                    other
                ))
            }
        };
        if skip > (body.len() - cur.pos) as u128 {
            return Err("inspeccionar: archivo corrupto (faltan bytes de datos)".to_string());
        }
        cur.take(skip as usize)
            .map_err(|e| format!("inspeccionar: {}", e))?;
        entries.push(Value::Model(vec![
            ("nombre".to_string(), Value::Str(entry_name)),
            (
                "forma".to_string(),
                Value::List(shape.iter().map(|&d| Value::Number(d as i64)).collect()),
            ),
            (
                "dtype".to_string(),
                Value::Str(dtype_name(dtype).to_string()),
            ),
            ("numel".to_string(), Value::Number(numel as i64)),
        ]));
    }
    if cur.pos != body.len() {
        return Err(format!(
            "inspeccionar: sobran {} bytes al final del archivo",
            body.len() - cur.pos
        ));
    }
    Ok(Value::Model(vec![
        ("formato".to_string(), Value::Str(def.nombre().to_string())),
        ("version".to_string(), Value::Number(version as i64)),
        (
            "bytes_archivo".to_string(),
            Value::Number(bytes.len() as i64),
        ),
        ("con_crc".to_string(), Value::Bool(con_crc)),
        ("crc_ok".to_string(), Value::Bool(crc_ok)),
        ("tensors".to_string(), Value::List(entries)),
    ]))
}

fn extract_handles(value: &Value, ctx: &str) -> Result<Vec<VarHandle>, String> {
    let mut out: Vec<VarHandle> = Vec::new();
    match value {
        Value::Var(handle) => out.push(handle.clone()),
        Value::List(items) => {
            for item in items {
                match item {
                    Value::Var(handle) => out.push(handle.clone()),
                    other => {
                        return Err(format!(
                            "{} espera variables var(...), pero se obtuvo {} en la lista",
                            ctx,
                            other.type_name()
                        ))
                    }
                }
            }
        }
        Value::Model(fields) => {
            for (_, field_value) in fields {
                match field_value {
                    Value::Var(handle) => out.push(handle.clone()),
                    other => {
                        return Err(format!(
                            "{} espera variables var(...) en el model, pero se obtuvo {}",
                            ctx,
                            other.type_name()
                        ))
                    }
                }
            }
        }
        other => {
            return Err(format!(
                "{} espera una lista de variables, un model o una variable, pero se obtuvo {}",
                ctx,
                other.type_name()
            ))
        }
    }
    if out.is_empty() {
        return Err(format!("{} espera al menos una variable", ctx));
    }
    Ok(out)
}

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

fn expect_str(value: &Value, context: &str) -> Result<String, String> {
    match value {
        Value::Str(text) => Ok(text.clone()),
        other => Err(format!(
            "{} espera un stringt, pero recibió {}",
            context,
            other.type_name()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn def() -> FormatDef {
        FormatDef::new("soy_gaY", None).expect("definición válida")
    }

    #[test]
    fn reservadas_detecta() {
        assert!(is_reserved("exe"));
        assert!(is_reserved(".DLL"));
        assert!(is_reserved("Py"));
        assert!(is_reserved("tlang"));
        assert!(is_reserved("tli"));
        assert!(!is_reserved("soygay"));
        assert!(!is_reserved(""));
    }

    #[test]
    fn constructor_deriva_extension_y_magic() {
        let d = def();
        assert_eq!(d.extension(), "soygay");
        assert_eq!(d.magic, *b"soy_gaY\0");
        assert_eq!(d.nombre(), "soy_gaY");
    }

    #[test]
    fn constructor_rechaza_reservadas() {
        let e = FormatDef::new("exe", None).unwrap_err();
        assert!(e.contains("reservada"), "error: {}", e);
        let e = FormatDef::new("cosa", Some("bat")).unwrap_err();
        assert!(e.contains("reservada"), "error: {}", e);
        let e = FormatDef::new("cosa", Some(".PS1")).unwrap_err();
        assert!(e.contains("reservada"), "error: {}", e);
    }

    #[test]
    fn constructor_validaciones() {
        assert!(FormatDef::new("", None).is_err());
        assert!(FormatDef::new("nuevechars", None).is_err());
        assert!(FormatDef::new("ok", Some("con-guion")).is_err());
        assert!(FormatDef::new("ok", Some("")).is_err());
        let d = FormatDef::new("ok", Some("SupExt")).expect("ext explícita válida");
        assert_eq!(d.extension(), "supext");
        let d = FormatDef::new("ok", Some(".mia")).expect("ext con punto válida");
        assert_eq!(d.extension(), "mia");
    }

    #[test]
    fn roundtrip_f64_exacto() {
        let d = def();
        let items = vec![
            (
                "w".to_string(),
                Tensor::new(vec![1.5, -2.25, 3.0, 0.125], vec![2, 2]).unwrap(),
            ),
            (
                "b".to_string(),
                Tensor::new(vec![0.5, -0.5], vec![2]).unwrap(),
            ),
        ];
        let bytes = encode(&d, &items, Mode::F64, "guardar").unwrap();
        let back = decode(&d, &bytes).unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].data(), items[0].1.data());
        assert_eq!(back[0].shape(), items[0].1.shape());
        assert_eq!(back[1].data(), items[1].1.data());
    }

    #[test]
    fn roundtrip_int8_aproximado() {
        let d = def();
        let original = Tensor::new(vec![0.0, 1.0, -1.0, 0.5], vec![2, 2]).unwrap();
        let items = vec![("w".to_string(), original.clone())];
        let bytes = encode(&d, &items, Mode::Int8, "guardar_int8").unwrap();
        let back = decode(&d, &bytes).unwrap();
        assert_eq!(back[0].shape(), original.shape());
        for (got, want) in back[0].data().iter().zip(original.data()) {
            assert!(
                (got - want).abs() <= 0.004,
                "got {} want {} (más lejos que la rejilla int8)",
                got,
                want
            );
        }
    }

    #[test]
    fn decode_magic_invalida() {
        let d = def();
        let items = vec![(String::new(), Tensor::new(vec![1.0], vec![1]).unwrap())];
        let bytes = encode(&d, &items, Mode::F64, "guardar").unwrap();
        let otro = FormatDef::new("otra", None).unwrap();
        let e = decode(&otro, &bytes).unwrap_err();
        assert!(e.contains("no es un archivo"), "error: {}", e);
        assert!(e.contains("otra"), "error: {}", e);
    }

    #[test]
    fn decode_checksum_detecta_cambios() {
        // En v2, cortar o estirar el archivo rompe el CRC: el error es
        // de checksum, no de parseo.
        let d = def();
        let items = vec![(String::new(), Tensor::new(vec![1.0, 2.0], vec![2]).unwrap())];
        let bytes = encode(&d, &items, Mode::F64, "guardar").unwrap();
        let cortado = &bytes[..bytes.len() - 3];
        let e = decode(&d, cortado).unwrap_err();
        assert!(e.contains("checksum inválido"), "error: {}", e);
        let mut largo = bytes.clone();
        largo.push(0);
        let e = decode(&d, &largo).unwrap_err();
        assert!(e.contains("checksum inválido"), "error: {}", e);
        // Y un bit dado vuelta en el medio también.
        let mut corrupto = bytes.clone();
        corrupto[20] ^= 0xFF;
        let e = decode(&d, &corrupto).unwrap_err();
        assert!(e.contains("checksum inválido"), "error: {}", e);
    }

    #[test]
    fn crc32_vector_conocido() {
        // Vector estándar de verificación CRC-32 (el del ZIP/PNG).
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn decode_dimension_imposible_no_aloca() {
        // Header v2 válido pero con una dimensión imposible: debe
        // dar error antes de intentar leer/alojar los datos.
        let d = def();
        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend_from_slice(&d.magic);
        push_u32(&mut bytes, 2);
        push_u32(&mut bytes, 1); // un tensor
        push_u16(&mut bytes, 0); // nombre vacío
        push_u32(&mut bytes, 1); // ndim
        push_u64(&mut bytes, 30_000_000); // dim > MAX_DIM
        bytes.push(DTYPE_F64);
        push_u64(&mut bytes, 30_000_000); // numel
        let crc = crc32(&bytes);
        push_u32(&mut bytes, crc);
        let e = decode(&d, &bytes).unwrap_err();
        assert!(e.contains("dimensión imposible"), "error: {}", e);
    }

    #[test]
    fn roundtrip_f32() {
        let d = def();
        let items = vec![(
            "w".to_string(),
            Tensor::new(vec![0.1, 2.5, -3.25], vec![3]).unwrap(),
        )];
        let bytes = encode(&d, &items, Mode::F32, "guardar_f32").unwrap();
        let back = decode(&d, &bytes).unwrap();
        // f32 → f64 exacto por conversión; 2.5 y -3.25 son exactos en f32.
        assert_eq!(back[0].data()[0], 0.1f32 as f64);
        assert_eq!(back[0].data()[1], 2.5);
        assert_eq!(back[0].data()[2], -3.25);
    }

    #[test]
    fn decode_acepta_v1_sin_checksum() {
        // Compatibilidad: un archivo v1 (versión=1, sin footer CRC)
        // se lee igual; en v1 el sobrante se detecta como tal.
        let d = def();
        let items = vec![(String::new(), Tensor::new(vec![1.0, 2.0], vec![2]).unwrap())];
        let mut bytes = encode(&d, &items, Mode::F64, "guardar").unwrap();
        bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        bytes.truncate(bytes.len() - 4);
        let back = decode(&d, &bytes).unwrap();
        assert_eq!(back[0].data(), items[0].1.data());
        let mut largo = bytes.clone();
        largo.push(0);
        let e = decode(&d, &largo).unwrap_err();
        assert!(e.contains("sobran"), "error: {}", e);
    }

    #[test]
    fn decode_dtype_desconocido() {
        let d = def();
        let items = vec![(String::new(), Tensor::new(vec![1.0], vec![1]).unwrap())];
        let mut bytes = encode(&d, &items, Mode::F64, "guardar").unwrap();
        // Offset del byte dtype: magic(8) + versión(4) + conteo(4) +
        // nombre_len(2) + nombre(0) + ndim(4) + dim(8) = 30.
        assert_eq!(bytes[30], DTYPE_F64);
        bytes[30] = 9;
        // Recalcular el CRC para que el error sea el dtype, no el checksum.
        let crc = crc32(&bytes[..bytes.len() - 4]);
        let n = bytes.len();
        bytes[n - 4..].copy_from_slice(&crc.to_le_bytes());
        let e = decode(&d, &bytes).unwrap_err();
        assert!(e.contains("dtype desconocido"), "error: {}", e);
    }
}
