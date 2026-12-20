//! Archivos de TensorLang: builtin global `open(ruta[, modo])`.
//!
//! `open` no necesita `collect` y sigue el estilo de Python: devuelve un
//! archivo (handle) sobre el que se llaman métodos como `read`, `write` o
//! `close`. Los handles viven en un registro global y el lenguaje los
//! referencia con `Value::File(id)`.
//!
//! Modos (se pueden escribir como stringt o, si son simples, sin comillas):
//! `r`, `w`, `a`, `x`, con los modificadores `t` (texto, por defecto),
//! `b` (binario) y `+` (lectura y escritura). Ejemplos: `r+`, `w+`, `a+`,
//! `rb`, `wb`, `ab`, `rb+`, `wb+`, `ab+`. `x+` también es válido.
//!
//! En modo texto se lee y escribe `stringt` UTF-8 (sin traducción de saltos
//! de línea). En modo binario se lee una `List` de bytes (0..255) y se
//! escribe un `stringt` (como UTF-8), una `List` de bytes o un tensor 1D.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::value::Value;

static REGISTRY: OnceLock<Mutex<HashMap<usize, FileState>>> = OnceLock::new();
static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

const MAX_LIST_ITEMS: usize = 1_000_000;
const METHOD_NAMES: &str = "read, readline, readlines, write, writelines, flush, close, seek, tell, readable, writable, seekable";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Base {
    Read,
    Write,
    Append,
    Create,
}

#[derive(Clone, Copy, Debug)]
struct Mode {
    base: Base,
    binary: bool,
    plus: bool,
}

impl Mode {
    fn canonical(self) -> String {
        let base = match self.base {
            Base::Read => 'r',
            Base::Write => 'w',
            Base::Append => 'a',
            Base::Create => 'x',
        };
        let mut out = String::with_capacity(3);
        out.push(base);
        if self.binary {
            out.push('b');
        }
        if self.plus {
            out.push('+');
        }
        out
    }

    fn readable(self) -> bool {
        self.base == Base::Read || self.plus
    }

    fn writable(self) -> bool {
        self.base != Base::Read || self.plus
    }
}

struct FileState {
    file: Option<File>,
    path: String,
    mode: Mode,
}

fn invalid_mode(raw: &str) -> String {
    format!(
        "open: modo inválido '{}'. Modos válidos: r, w, a, x, r+, w+, a+, x+, rb, wb, ab, xb, rb+, wb+, ab+, xb+ (t es el modo texto por defecto; rt, wt, at y xt equivalen a r, w, a y x)",
        raw
    )
}

fn parse_mode(raw: &str) -> Result<Mode, String> {
    let mut base: Option<Base> = None;
    let mut binary: Option<bool> = None;
    let mut plus = false;
    for ch in raw.chars() {
        match ch {
            'r' | 'w' | 'a' | 'x' => {
                if base.is_some() {
                    return Err(invalid_mode(raw));
                }
                base = Some(match ch {
                    'r' => Base::Read,
                    'w' => Base::Write,
                    'a' => Base::Append,
                    _ => Base::Create,
                });
            }
            'b' | 't' => {
                // Un solo modificador de tipo: ni "bt"/"tb" ni repetidos.
                if binary.is_some() {
                    return Err(invalid_mode(raw));
                }
                binary = Some(ch == 'b');
            }
            '+' => {
                if plus {
                    return Err(invalid_mode(raw));
                }
                plus = true;
            }
            _ => return Err(invalid_mode(raw)),
        }
    }
    match base {
        Some(base) => Ok(Mode {
            base,
            binary: binary.unwrap_or(false),
            plus,
        }),
        None => Err(invalid_mode(raw)),
    }
}

fn open_error(path: &str, mode: Mode, error: std::io::Error) -> String {
    let canonical = mode.canonical();
    match (mode.base, error.kind()) {
        (Base::Create, ErrorKind::AlreadyExists) => format!(
            "open: el archivo '{}' ya existe y el modo '{}' no permite sobrescribir",
            path, canonical
        ),
        (Base::Read, ErrorKind::NotFound) => format!(
            "open: el archivo '{}' no existe (modo '{}')",
            path, canonical
        ),
        _ => format!(
            "open: no se pudo abrir '{}' en modo '{}': {}",
            path, canonical, error
        ),
    }
}

/// Abre un archivo y devuelve `Value::File(id)`. Builtin global: no hace
/// falta `collect`.
pub fn open(path: &str, mode_text: &str) -> Result<Value, String> {
    let mode = parse_mode(mode_text)?;
    let mut options = OpenOptions::new();
    match mode.base {
        Base::Read => {
            options.read(true);
            if mode.plus {
                options.write(true);
            }
        }
        Base::Write => {
            options.write(true).create(true).truncate(true);
            if mode.plus {
                options.read(true);
            }
        }
        Base::Append => {
            options.append(true).create(true);
            if mode.plus {
                options.read(true);
            }
        }
        Base::Create => {
            options.write(true).create_new(true);
            if mode.plus {
                options.read(true);
            }
        }
    }
    let mut file = options
        .open(path)
        .map_err(|error| open_error(path, mode, error))?;
    // Al igual que Python, "a" y "a+" arrancan con el cursor al final.
    if mode.base == Base::Append {
        file.seek(SeekFrom::End(0)).map_err(|error| {
            format!(
                "open: no se pudo posicionar al final de '{}': {}",
                path, error
            )
        })?;
    }
    let id = NEXT_ID.fetch_add(1, Ordering::SeqCst);
    let mut registry = lock_registry()?;
    registry.insert(
        id,
        FileState {
            file: Some(file),
            path: path.to_string(),
            mode,
        },
    );
    Ok(Value::File(id))
}

fn lock_registry() -> Result<MutexGuard<'static, HashMap<usize, FileState>>, String> {
    REGISTRY
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .map_err(|_| "El registro de archivos está bloqueado por un error previo".to_string())
}

fn state_mut(
    registry: &mut HashMap<usize, FileState>,
    id: usize,
) -> Result<&mut FileState, String> {
    registry
        .get_mut(&id)
        .ok_or_else(|| format!("No existe un archivo abierto con id {}", id))
}

fn file_mut<'a>(state: &'a mut FileState, method: &str) -> Result<&'a mut File, String> {
    match state.file.as_mut() {
        Some(file) => Ok(file),
        None => Err(format!(
            "{}: el archivo '{}' está cerrado",
            method, state.path
        )),
    }
}

/// Falla con "está cerrado" antes de mirar el modo (un archivo cerrado
/// no está abierto para nada).
fn ensure_open(state: &FileState, method: &str) -> Result<(), String> {
    if state.file.is_none() {
        Err(format!(
            "{}: el archivo '{}' está cerrado",
            method, state.path
        ))
    } else {
        Ok(())
    }
}

fn decode_text(data: &[u8], path: &str) -> Result<String, String> {
    String::from_utf8(data.to_vec()).map_err(|_| {
        format!(
            "El archivo '{}' no es UTF-8 válido en modo texto (usá modo binario, por ejemplo 'rb')",
            path
        )
    })
}

fn bytes_value(data: Vec<u8>) -> Value {
    Value::List(
        data.into_iter()
            .map(|byte| Value::Number(byte as i64))
            .collect(),
    )
}

fn empty_value(binary: bool) -> Value {
    if binary {
        Value::List(Vec::new())
    } else {
        Value::Str(String::new())
    }
}

fn check_arity(method: &str, args: &[Value], expected: usize) -> Result<(), String> {
    if args.len() != expected {
        return Err(format!(
            "'{}' espera {} argumento(s), pero recibió {}",
            method,
            expected,
            args.len()
        ));
    }
    Ok(())
}

fn check_arity_range(method: &str, args: &[Value], min: usize, max: usize) -> Result<(), String> {
    if args.len() < min || args.len() > max {
        return Err(format!(
            "'{}' espera entre {} y {} argumentos, pero recibió {}",
            method,
            min,
            max,
            args.len()
        ));
    }
    Ok(())
}

/// Representación de un argumento para mensajes de error sin volver a
/// tomar el registro de archivos (evita bloquear el mutex al formatear
/// un `Value::File` mientras el método ya lo tiene tomado).
fn show_arg(value: &Value) -> String {
    match value {
        Value::File(id) => format!("archivo({})", id),
        other => other.to_string(),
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
            show_arg(other)
        )),
    }
}

fn optional_limit(args: &[Value], what: &str) -> Result<Option<usize>, String> {
    match args.first() {
        None => Ok(None),
        Some(value) => {
            let size = value_to_i64(value, what)?;
            if size < 0 {
                return Err(format!(
                    "{} no puede ser negativo (se obtuvo {})",
                    what, size
                ));
            }
            Ok(Some(size as usize))
        }
    }
}

fn read_remaining(
    state: &mut FileState,
    limit: Option<usize>,
    method: &str,
) -> Result<Value, String> {
    let path = state.path.clone();
    let mode = state.mode;
    ensure_open(state, method)?;
    if !mode.readable() {
        return Err(format!(
            "{}: el archivo '{}' no está abierto para lectura (modo '{}')",
            method,
            path,
            mode.canonical()
        ));
    }
    if limit == Some(0) {
        return Ok(empty_value(mode.binary));
    }
    let file = file_mut(state, method)?;
    if mode.binary {
        let mut data = Vec::new();
        match limit {
            Some(max) => {
                let mut limited = file.take(max as u64);
                limited.read_to_end(&mut data).map_err(|error| {
                    format!("{}: no se pudo leer '{}': {}", method, path, error)
                })?;
            }
            None => {
                file.read_to_end(&mut data).map_err(|error| {
                    format!("{}: no se pudo leer '{}': {}", method, path, error)
                })?;
            }
        }
        return Ok(bytes_value(data));
    }

    let start = file
        .stream_position()
        .map_err(|error| format!("{}: no se pudo consultar '{}': {}", method, path, error))?;
    let mut data = Vec::new();
    file.read_to_end(&mut data)
        .map_err(|error| format!("{}: no se pudo leer '{}': {}", method, path, error))?;
    let text = decode_text(&data, &path)?;
    match limit {
        None => Ok(Value::Str(text)),
        Some(max) => {
            let taken: String = text.chars().take(max).collect();
            if taken.len() < text.len() {
                file.seek(SeekFrom::Start(start + taken.len() as u64))
                    .map_err(|error| {
                        format!("{}: no se pudo reposicionar '{}': {}", method, path, error)
                    })?;
            }
            Ok(Value::Str(taken))
        }
    }
}

fn read_line(state: &mut FileState, limit: Option<usize>, method: &str) -> Result<Value, String> {
    let path = state.path.clone();
    let mode = state.mode;
    ensure_open(state, method)?;
    if !mode.readable() {
        return Err(format!(
            "{}: el archivo '{}' no está abierto para lectura (modo '{}')",
            method,
            path,
            mode.canonical()
        ));
    }
    if limit == Some(0) {
        return Ok(empty_value(mode.binary));
    }
    let file = file_mut(state, method)?;
    let start = file
        .stream_position()
        .map_err(|error| format!("{}: no se pudo consultar '{}': {}", method, path, error))?;
    let mut data = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        match file.read(&mut byte) {
            Ok(0) => break,
            Ok(_) => {
                data.push(byte[0]);
                if byte[0] == b'\n' {
                    break;
                }
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(format!("{}: no se pudo leer '{}': {}", method, path, error)),
        }
    }

    if mode.binary {
        if let Some(max) = limit {
            if data.len() > max {
                data.truncate(max);
                file.seek(SeekFrom::Start(start + max as u64))
                    .map_err(|error| {
                        format!("{}: no se pudo reposicionar '{}': {}", method, path, error)
                    })?;
            }
        }
        return Ok(bytes_value(data));
    }

    let mut text = decode_text(&data, &path)?;
    if let Some(max) = limit {
        if text.chars().count() > max {
            let taken: String = text.chars().take(max).collect();
            let consumed = taken.len() as u64;
            file.seek(SeekFrom::Start(start + consumed))
                .map_err(|error| {
                    format!("{}: no se pudo reposicionar '{}': {}", method, path, error)
                })?;
            text = taken;
        }
    }
    Ok(Value::Str(text))
}

fn value_to_byte(value: &Value, method: &str) -> Result<u8, String> {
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
            "{}: cada byte debe ser un entero entre 0 y 255, pero se obtuvo {}",
            method,
            show_arg(other)
        )),
    }
}

fn binary_bytes(value: &Value, method: &str) -> Result<Vec<u8>, String> {
    match value {
        Value::Str(text) => Ok(text.as_bytes().to_vec()),
        Value::List(items) => {
            let mut bytes = Vec::with_capacity(items.len());
            for item in items {
                bytes.push(value_to_byte(item, method)?);
            }
            Ok(bytes)
        }
        Value::Tensor(tensor) => {
            if tensor.ndim() != 1 {
                return Err(format!(
                    "{}: en modo binario el tensor debe ser 1D de bytes, pero su forma es {}",
                    method,
                    crate::tensor::format_shape(tensor.shape())
                ));
            }
            let mut bytes = Vec::with_capacity(tensor.numel());
            for item in tensor.data() {
                let value = Value::Decimal(*item);
                bytes.push(value_to_byte(&value, method)?);
            }
            Ok(bytes)
        }
        other => Err(format!(
            "{}: en modo binario el contenido debe ser stringt, una lista de bytes o un tensor 1D de bytes, pero se obtuvo {}",
            method,
            other.type_name()
        )),
    }
}

fn write_data(state: &mut FileState, value: &Value, method: &str) -> Result<i64, String> {
    let path = state.path.clone();
    let mode = state.mode;
    ensure_open(state, method)?;
    if !mode.writable() {
        return Err(format!(
            "{}: el archivo '{}' no está abierto para escritura (modo '{}')",
            method,
            path,
            mode.canonical()
        ));
    }
    let (bytes, count) = if mode.binary {
        let bytes = binary_bytes(value, method)?;
        let count = bytes.len();
        (bytes, count)
    } else {
        match value {
            Value::Str(text) => (text.as_bytes().to_vec(), text.chars().count()),
            other => {
                return Err(format!(
                    "{}: en modo texto el contenido debe ser stringt, pero se obtuvo {} (para bytes usá modo binario, por ejemplo 'wb')",
                    method,
                    other.type_name()
                ))
            }
        }
    };
    let file = file_mut(state, method)?;
    file.write_all(&bytes)
        .map_err(|error| format!("{}: no se pudo escribir en '{}': {}", method, path, error))?;
    Ok(count as i64)
}

fn parse_whence(value: &Value, method: &str) -> Result<i64, String> {
    match value {
        Value::Number(0) => Ok(0),
        Value::Number(1) => Ok(1),
        Value::Number(2) => Ok(2),
        Value::Str(text) => match text.as_str() {
            "start" | "inicio" | "set" | "principio" => Ok(0),
            "cur" | "current" | "actual" => Ok(1),
            "end" | "fin" | "final" => Ok(2),
            _ => Err(format!(
                "{}: 'desde' inválido '{}'; usá 0/1/2 o 'start', 'current', 'end'",
                method, text
            )),
        },
        other => Err(format!(
            "{}: 'desde' debe ser 0, 1, 2 o un stringt ('start', 'current', 'end'), pero se obtuvo {}",
            method,
            show_arg(other)
        )),
    }
}

fn seek_file(state: &mut FileState, offset: i64, whence: i64, method: &str) -> Result<i64, String> {
    let path = state.path.clone();
    let target = match whence {
        0 => {
            if offset < 0 {
                return Err(format!(
                    "{}: el desplazamiento desde el inicio no puede ser negativo (se obtuvo {})",
                    method, offset
                ));
            }
            SeekFrom::Start(offset as u64)
        }
        1 => SeekFrom::Current(offset),
        2 => SeekFrom::End(offset),
        _ => {
            return Err(format!(
                "{}: 'desde' debe ser 0 (inicio), 1 (actual) o 2 (final)",
                method
            ))
        }
    };
    let file = file_mut(state, method)?;
    let position = file.seek(target).map_err(|error| {
        format!(
            "{}: no se pudo mover el cursor de '{}': {}",
            method, path, error
        )
    })?;
    Ok(position as i64)
}

/// Método sobre un archivo abierto (lo invoca el intérprete cuando el
/// receptor es `Value::File(id)`).
pub fn method(id: usize, name: &str, args: &[Value]) -> Result<Value, String> {
    let mut registry = lock_registry()?;
    let state = state_mut(&mut registry, id)?;
    match name {
        "read" => {
            check_arity_range(name, args, 0, 1)?;
            let limit = optional_limit(args, "read: el tamaño")?;
            read_remaining(state, limit, "read")
        }
        "readline" => {
            check_arity_range(name, args, 0, 1)?;
            let limit = optional_limit(args, "readline: el tamaño")?;
            read_line(state, limit, "readline")
        }
        "readlines" => {
            check_arity(name, args, 0)?;
            let path = state.path.clone();
            let mode = state.mode;
            ensure_open(state, "readlines")?;
            if !mode.readable() {
                return Err(format!(
                    "readlines: el archivo '{}' no está abierto para lectura (modo '{}')",
                    path,
                    mode.canonical()
                ));
            }
            let mut lines: Vec<Value> = Vec::new();
            loop {
                let line = read_line(state, None, "readlines")?;
                let at_end = match &line {
                    Value::Str(text) => text.is_empty(),
                    Value::List(items) => items.is_empty(),
                    _ => false,
                };
                if at_end {
                    break;
                }
                if lines.len() >= MAX_LIST_ITEMS {
                    return Err(format!(
                        "readlines: el archivo tiene demasiadas líneas (máximo {})",
                        MAX_LIST_ITEMS
                    ));
                }
                lines.push(line);
            }
            Ok(Value::List(lines))
        }
        "write" => {
            check_arity(name, args, 1)?;
            let written = write_data(state, &args[0], "write")?;
            Ok(Value::Number(written))
        }
        "writelines" => {
            check_arity(name, args, 1)?;
            let path = state.path.clone();
            let mode = state.mode;
            ensure_open(state, "writelines")?;
            if !mode.writable() {
                return Err(format!(
                    "writelines: el archivo '{}' no está abierto para escritura (modo '{}')",
                    path,
                    mode.canonical()
                ));
            }
            let items = match &args[0] {
                Value::List(items) => items,
                other => {
                    return Err(format!(
                        "writelines espera una lista, pero se obtuvo {}",
                        other.type_name()
                    ))
                }
            };
            let mut chunks: Vec<Vec<u8>> = Vec::with_capacity(items.len());
            for item in items {
                if mode.binary {
                    chunks.push(binary_bytes(item, "writelines")?);
                } else {
                    match item {
                        Value::Str(text) => chunks.push(text.as_bytes().to_vec()),
                        other => {
                            return Err(format!(
                                "writelines: en modo texto cada elemento debe ser stringt, pero se obtuvo {}",
                                other.type_name()
                            ))
                        }
                    }
                }
            }
            let file = file_mut(state, "writelines")?;
            for chunk in chunks {
                file.write_all(&chunk).map_err(|error| {
                    format!(
                        "writelines: no se pudo escribir en '{}': {}",
                        path, error
                    )
                })?;
            }
            Ok(Value::Nil)
        }
        "flush" => {
            check_arity(name, args, 0)?;
            let path = state.path.clone();
            let file = file_mut(state, "flush")?;
            file.flush()
                .map_err(|error| format!("flush: no se pudo vaciar '{}': {}", path, error))?;
            Ok(Value::Nil)
        }
        "close" => {
            check_arity(name, args, 0)?;
            if let Some(mut file) = state.file.take() {
                let path = state.path.clone();
                file.flush()
                    .map_err(|error| format!("close: no se pudo cerrar '{}': {}", path, error))?;
            }
            Ok(Value::Nil)
        }
        "seek" => {
            check_arity_range(name, args, 1, 2)?;
            let offset = value_to_i64(&args[0], "seek: el desplazamiento")?;
            let whence = match args.get(1) {
                Some(value) => parse_whence(value, "seek")?,
                None => 0,
            };
            let position = seek_file(state, offset, whence, "seek")?;
            Ok(Value::Number(position))
        }
        "tell" => {
            check_arity(name, args, 0)?;
            let path = state.path.clone();
            let file = file_mut(state, "tell")?;
            let position = file
                .stream_position()
                .map_err(|error| format!("tell: no se pudo consultar '{}': {}", path, error))?;
            Ok(Value::Number(position as i64))
        }
        "readable" => {
            check_arity(name, args, 0)?;
            file_mut(state, "readable")?;
            Ok(Value::Bool(state.mode.readable()))
        }
        "writable" => {
            check_arity(name, args, 0)?;
            file_mut(state, "writable")?;
            Ok(Value::Bool(state.mode.writable()))
        }
        "seekable" => {
            check_arity(name, args, 0)?;
            file_mut(state, "seekable")?;
            Ok(Value::Bool(true))
        }
        "name" | "nombre" | "ruta" => {
            check_arity(name, args, 0)?;
            Ok(Value::Str(state.path.clone()))
        }
        "mode" | "modo" => {
            check_arity(name, args, 0)?;
            Ok(Value::Str(state.mode.canonical()))
        }
        "closed" | "cerrado" => {
            check_arity(name, args, 0)?;
            Ok(Value::Bool(state.file.is_none()))
        }
        _ => Err(format!(
            "El archivo no tiene el método '{}'. Métodos disponibles: {} (propiedades: name, mode, closed)",
            name, METHOD_NAMES
        )),
    }
}

/// Propiedades de un archivo: `name`, `mode` y `closed`.
pub fn property(id: usize, member: &str) -> Result<Value, String> {
    let registry = lock_registry()?;
    let state = registry
        .get(&id)
        .ok_or_else(|| format!("No existe un archivo abierto con id {}", id))?;
    match member {
        "name" | "nombre" | "ruta" => Ok(Value::Str(state.path.clone())),
        "mode" | "modo" => Ok(Value::Str(state.mode.canonical())),
        "closed" | "cerrado" => Ok(Value::Bool(state.file.is_none())),
        _ => Err(format!(
            "'archivo' no tiene la propiedad '{}'. Propiedades: name, mode, closed. Métodos: {}",
            member, METHOD_NAMES
        )),
    }
}

/// Texto para `Display` de `Value::File(id)`.
pub fn describe(id: usize) -> String {
    let registry = match REGISTRY.get() {
        Some(registry) => registry,
        None => return format!("archivo({})", id),
    };
    let guard = match registry.lock() {
        Ok(guard) => guard,
        Err(_) => return format!("archivo({})", id),
    };
    match guard.get(&id) {
        Some(state) => {
            let closed = if state.file.is_none() {
                ", cerrado"
            } else {
                ""
            };
            format!(
                "archivo({}, {}{})",
                state.path,
                state.mode.canonical(),
                closed
            )
        }
        None => format!("archivo({})", id),
    }
}

/// Atajo para `write(archivo)`: si el handle está abierto y es legible,
/// devuelve el contenido restante (texto o lista de bytes) y avanza el
/// cursor igual que `read()`. Si no es legible o está cerrado, devuelve
/// `None` para que `write` muestre la descripción del handle.
pub fn value_for_write(id: usize) -> Result<Option<Value>, String> {
    let mut registry = lock_registry()?;
    let state = state_mut(&mut registry, id)?;
    if state.file.is_none() || !state.mode.readable() {
        return Ok(None);
    }
    let path = state.path.clone();
    let binary = state.mode.binary;
    let file = file_mut(state, "write")?;
    let mut data = Vec::new();
    file.read_to_end(&mut data)
        .map_err(|error| format!("write: no se pudo leer '{}': {}", path, error))?;
    if binary {
        Ok(Some(bytes_value(data)))
    } else {
        Ok(Some(Value::Str(decode_text(&data, &path)?)))
    }
}

/// Cierra todos los archivos abiertos (se llama al terminar cada programa,
/// incluso si hubo un error, para no dejar handles abiertos en el REPL).
pub fn close_all() {
    let registry = match REGISTRY.get() {
        Some(registry) => registry,
        None => return,
    };
    let mut guard = match registry.lock() {
        Ok(guard) => guard,
        Err(_) => return,
    };
    for state in guard.values_mut() {
        if let Some(mut file) = state.file.take() {
            let _ = file.flush();
        }
    }
    guard.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(mode: &str) -> Mode {
        parse_mode(mode).unwrap_or_else(|error| panic!("modo '{}' inválido: {}", mode, error))
    }

    #[test]
    fn modos_validos_y_canonicos() {
        for (raw, canonical, readable, writable, binary) in [
            ("r", "r", true, false, false),
            ("rt", "r", true, false, false),
            ("tr", "r", true, false, false),
            ("w", "w", false, true, false),
            ("wt", "w", false, true, false),
            ("a", "a", false, true, false),
            ("at", "a", false, true, false),
            ("x", "x", false, true, false),
            ("xt", "x", false, true, false),
            ("r+", "r+", true, true, false),
            ("rt+", "r+", true, true, false),
            ("w+", "w+", true, true, false),
            ("a+", "a+", true, true, false),
            ("x+", "x+", true, true, false),
            ("rb", "rb", true, false, true),
            ("br", "rb", true, false, true),
            ("wb", "wb", false, true, true),
            ("ab", "ab", false, true, true),
            ("xb", "xb", false, true, true),
            ("rb+", "rb+", true, true, true),
            ("r+b", "rb+", true, true, true),
            ("br+", "rb+", true, true, true),
            ("wb+", "wb+", true, true, true),
            ("w+b", "wb+", true, true, true),
            ("ab+", "ab+", true, true, true),
            ("a+b", "ab+", true, true, true),
            ("xb+", "xb+", true, true, true),
            ("+rb", "rb+", true, true, true),
        ] {
            let mode = parsed(raw);
            assert_eq!(mode.canonical(), canonical, "modo {}", raw);
            assert_eq!(mode.readable(), readable, "readable {}", raw);
            assert_eq!(mode.writable(), writable, "writable {}", raw);
            assert_eq!(mode.binary, binary, "binary {}", raw);
        }
    }

    #[test]
    fn modos_invalidos() {
        for raw in [
            "", "z", "rw", "rr", "bt", "tb", "rbt", "r++", "q", "rq", "+", "b", "t", "rb++", "rbb",
            "rtt", "rw+", "R", "RB", " r", "r ",
        ] {
            let error = parse_mode(raw).unwrap_err();
            assert!(
                error.contains("modo inválido") && error.contains(raw),
                "modo {:?}: {}",
                raw,
                error
            );
        }
    }
}
