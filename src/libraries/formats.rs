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
//! | `f.guardar_int8(ruta, params)` | bool | Igual pero cuantizando cada tensor a int8 (con escala) |
//! | `f.cargar(ruta)` | lista | Lee `ruta` y devuelve los tensores (f64 reconstruidos); falla si la magic no es la del formato |
//! | `f.es_valido(ruta)` | bool | `true` si el archivo existe y empieza con la magic del formato |
//! | `f.extension()` / `f.extension` | stringt | Extensión del formato (sin punto) |
//! | `f.nombre()` / `f.nombre` | stringt | Nombre/magic del formato |
//!
//! `params` puede ser una lista de tensores/variables `var(...)`, un
//! `model` (los nombres de campo se guardan como nombre de cada
//! tensor) o un solo tensor/variable.
//!
//! **Layout v1** (todo little-endian):
//!
//! ```text
//! [0..8]  magic (nombre, padding con \0)
//! u32     versión = 1
//! u32     cantidad de tensores
//! por tensor:
//!   u16 + bytes   nombre (vacío si vino de una lista)
//!   u32           ndim
//!   u64 × ndim    dimensiones
//!   u8            dtype: 0 = f64, 3 = int8 cuantizado
//!   u64           numel
//!   datos: f64 × numel            (dtype 0)
//!        | f64 escala + i8×numel  (dtype 3, simétrico, zp = 0)
//! ```

use std::collections::HashMap;
use std::io::Read;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::tensor::{Tensor, MAX_TENSOR_ELEMENTS};
use crate::value::Value;

static REGISTRY: OnceLock<Mutex<HashMap<usize, FormatDef>>> = OnceLock::new();
static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

const MEMBERS: &str = "formats, formato, nuevo, reservadas, es_reservada";
const METHOD_NAMES: &str = "guardar, guardar_int8, cargar, es_valido, extension, nombre";
const VERSION: u32 = 1;
const DTYPE_F64: u8 = 0;
const DTYPE_INT8: u8 = 3;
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
        "guardar" | "save" => {
            expect_arity(name, args, 2)?;
            let path = expect_str(&args[0], "guardar: la ruta")?;
            let items = extract_params(&args[1], "guardar")?;
            let bytes = encode(&def, &items, false, "guardar")?;
            std::fs::write(&path, bytes).map_err(|e| {
                format!(
                    "guardar: No se pudieron guardar los pesos en '{}': {}",
                    path, e
                )
            })?;
            Ok(Value::Bool(true))
        }
        "guardar_int8" => {
            expect_arity(name, args, 2)?;
            let path = expect_str(&args[0], "guardar_int8: la ruta")?;
            let items = extract_params(&args[1], "guardar_int8")?;
            let bytes = encode(&def, &items, true, "guardar_int8")?;
            std::fs::write(&path, bytes).map_err(|e| {
                format!(
                    "guardar_int8: No se pudieron guardar los pesos en '{}': {}",
                    path, e
                )
            })?;
            Ok(Value::Bool(true))
        }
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

/// Serializa los items con el layout v1 del formato.
fn encode(
    def: &FormatDef,
    items: &[(String, Tensor)],
    int8: bool,
    ctx: &str,
) -> Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(&def.magic);
    push_u32(&mut out, VERSION);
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
        if int8 {
            let (scale, codes) = quantize(tensor, ctx)?;
            out.push(DTYPE_INT8);
            push_u64(&mut out, tensor.numel() as u64);
            push_f64(&mut out, scale);
            out.extend(codes.iter().map(|&c| c as u8));
        } else {
            out.push(DTYPE_F64);
            push_u64(&mut out, tensor.numel() as u64);
            for &v in tensor.data() {
                push_f64(&mut out, v);
            }
        }
    }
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
    let mut cur = Cursor { bytes, pos: 0 };
    let magic = cur.take(8).map_err(|e| format!("cargar: {}", e))?;
    if magic != def.magic {
        return Err(format!(
            "cargar: no es un archivo '{}' (magic inválida: se esperaba '{}')",
            def.nombre,
            magic_text(&def.magic)
        ));
    }
    let version = cur.u32().map_err(|e| format!("cargar: {}", e))?;
    if version != VERSION {
        return Err(format!(
            "cargar: versión de formato no soportada ({}, este binario lee la {})",
            version, VERSION
        ));
    }
    let count = cur.u32().map_err(|e| format!("cargar: {}", e))?;
    if count > MAX_TENSORS {
        return Err(format!(
            "cargar: cantidad de tensores imposible ({})",
            count
        ));
    }
    let mut tensors: Vec<Tensor> = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let name_len = cur.u16().map_err(|e| format!("cargar: {}", e))? as usize;
        let _name = cur.take(name_len).map_err(|e| format!("cargar: {}", e))?;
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
            other => {
                return Err(format!(
                    "cargar: dtype desconocido ({}); soportados: 0=f64, 3=int8",
                    other
                ));
            }
        };
        let tensor = Tensor::new(data, shape).map_err(|e| format!("cargar: {}", e))?;
        tensors.push(tensor);
    }
    if cur.pos != bytes.len() {
        return Err(format!(
            "cargar: sobran {} bytes al final del archivo",
            bytes.len() - cur.pos
        ));
    }
    Ok(tensors)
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
        let bytes = encode(&d, &items, false, "guardar").unwrap();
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
        let bytes = encode(&d, &items, true, "guardar_int8").unwrap();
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
        let bytes = encode(&d, &items, false, "guardar").unwrap();
        let otro = FormatDef::new("otra", None).unwrap();
        let e = decode(&otro, &bytes).unwrap_err();
        assert!(e.contains("no es un archivo"), "error: {}", e);
        assert!(e.contains("otra"), "error: {}", e);
    }

    #[test]
    fn decode_truncado_y_sobrante() {
        let d = def();
        let items = vec![(String::new(), Tensor::new(vec![1.0, 2.0], vec![2]).unwrap())];
        let bytes = encode(&d, &items, false, "guardar").unwrap();
        let cortado = &bytes[..bytes.len() - 3];
        let e = decode(&d, cortado).unwrap_err();
        assert!(e.contains("faltan bytes"), "error: {}", e);
        let mut largo = bytes.clone();
        largo.push(0);
        let e = decode(&d, &largo).unwrap_err();
        assert!(e.contains("sobran"), "error: {}", e);
    }

    #[test]
    fn decode_dtype_desconocido() {
        let d = def();
        let items = vec![(String::new(), Tensor::new(vec![1.0], vec![1]).unwrap())];
        let mut bytes = encode(&d, &items, false, "guardar").unwrap();
        // Offset del byte dtype: magic(8) + versión(4) + conteo(4) +
        // nombre_len(2) + nombre(0) + ndim(4) + dim(8) = 30.
        assert_eq!(bytes[30], DTYPE_F64);
        bytes[30] = 9;
        let e = decode(&d, &bytes).unwrap_err();
        assert!(e.contains("dtype desconocido"), "error: {}", e);
    }
}
