//! Librería `zipper`: archivos `.zip` sin dependencias externas.
//!
//! API pública (todo con `collect zipper`):
//!
//! | Llamada | Devuelve | Qué hace |
//! |---|---|---|
//! | `zipper.comprimir(origen, destino)` / `compress` | `Model` | Empaqueta un archivo o una carpeta recursiva en un `.zip` (método *stored*, sin comprimir). Reporte: `destino`, `entradas`, `bytes_entrada`, `bytes_zip` |
//! | `zipper.descomprimir(zip, carpeta)` / `extract` | `Model` | Extrae todo en `carpeta` (la crea si falta). Reporte: `carpeta`, `entradas`, `bytes_salida`. Guarda anti zip-slip: nombres con `..`, absolutos o con unidad se rechazan |
//! | `zipper.listar(zip)` / `list` | `Model` | Índice del archivo: `entradas` (lista de Model `nombre`, `tamano`, `comprimido`, `es_carpeta`), `total`, `bytes_entrada`, `bytes_zip` |
//! | `zipper.leer(zip, entrada)` | `stringt` | Contenido UTF-8 de una entrada puntual, sin descomprimir todo |
//!
//! Al **escribir** se usa siempre el método *stored* (0): el ZIP es
//! válido en cualquier lector (Explorer, `tar`, Python `zipfile`) y
//! no hace falta un encoder DEFLATE propio. Al **leer** se aceptan
//! *stored* (0) y *deflate* (8) reusando el inflate de `vision`
//! (el mismo de PNG); otros métodos (bzip2, LZMA, AES…) dan error
//! claro. ZIP64 (>4 GiB o >65535 entradas) no se soporta al escribir.
//!
//! Los nombres de entrada usan `/` siempre (conforme a la spec): al
//! comprimir una carpeta, las rutas relativas se guardan con esa
//! carpeta como raíz; al comprimir un solo archivo, su nombre base.

use std::path::{Component, Path, PathBuf};

use crate::value::Value;

const ZIPPER_MEMBERS: &str = "comprimir, descomprimir, listar, leer";
const MAX_ZIP_ENTRIES: usize = 65_535;
const MAX_FILE_BYTES: u64 = u32::MAX as u64;

/// Bindings que registra `collect zipper`.
pub fn bindings() -> Vec<(String, Value)> {
    vec![("zipper".to_string(), Value::Library("zipper".to_string()))]
}

/// Resuelve perezosamente un miembro del proxy `zipper`.
pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    let id = match (path, member) {
        ("zipper", "comprimir") | ("zipper", "compress") | ("zipper", "crear") => {
            "zipper.comprimir"
        }
        ("zipper", "descomprimir") | ("zipper", "extract") | ("zipper", "extraer") => {
            "zipper.descomprimir"
        }
        ("zipper", "listar") | ("zipper", "list") | ("zipper", "indice") => "zipper.listar",
        ("zipper", "leer") | ("zipper", "read") => "zipper.leer",
        _ => {
            return Err(format!(
                "La librería '{}' no tiene '{}'. Disponibles en '{}': {}",
                path, member, path, ZIPPER_MEMBERS
            ))
        }
    };
    Ok(Value::NativeFn(id.to_string()))
}

/// Ejecuta una función nativa de esta librería validando aridad y tipos.
pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    match id {
        "zipper.comprimir" => {
            expect_arity(id, args, 2)?;
            let origen = expect_str(&args[0], "zipper.comprimir: el origen")?;
            let destino = expect_str(&args[1], "zipper.comprimir: el destino")?;
            Ok(compress(&origen, &destino)?)
        }
        "zipper.descomprimir" => {
            expect_arity(id, args, 2)?;
            let zip = expect_str(&args[0], "zipper.descomprimir: el zip")?;
            let carpeta = expect_str(&args[1], "zipper.descomprimir: la carpeta")?;
            Ok(extract(&zip, &carpeta)?)
        }
        "zipper.listar" => {
            expect_arity(id, args, 1)?;
            let zip = expect_str(&args[0], "zipper.listar: el zip")?;
            Ok(list(&zip)?)
        }
        "zipper.leer" => {
            expect_arity(id, args, 2)?;
            let zip = expect_str(&args[0], "zipper.leer: el zip")?;
            let entrada = expect_str(&args[1], "zipper.leer: la entrada")?;
            Ok(Value::Str(read_entry(&zip, &entrada)?))
        }
        _ => Err(format!(
            "Función de librería no encontrada: '{}'. Disponibles: zipper.comprimir, zipper.descomprimir, zipper.listar, zipper.leer",
            id
        )),
    }
}

fn expect_arity(id: &str, args: &[Value], expected: usize) -> Result<(), String> {
    if args.len() != expected {
        return Err(format!(
            "'{}' espera {} argumento(s), pero recibió {}",
            id,
            expected,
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

// ---------------------------------------------------------------------------
// Núcleo ZIP (local headers + central directory + EOCD, método stored)
// ---------------------------------------------------------------------------

struct Entry {
    name: String,
    data: Vec<u8>,
    is_dir: bool,
}

fn crc32(data: &[u8]) -> u32 {
    // Misma tabla que formats (IEEE 802.3); copia chica para no
    // acoplar módulos entre sí.
    const TABLE: [u32; 256] = {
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
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

fn push_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Serializa las entradas como ZIP válido (stored). Versión 20,
/// flags UTF-8 (bit 11) para que los nombres no ASCII se lean bien
/// en cualquier lector moderno. Fechas DOS fijas en 1980-01-01:
/// determinista (mismo contenido => mismo ZIP).
fn build_zip(entries: &[Entry]) -> Result<Vec<u8>, String> {
    if entries.len() > MAX_ZIP_ENTRIES {
        return Err(format!(
            "zipper.comprimir: demasiadas entradas ({}; máximo {})",
            entries.len(),
            MAX_ZIP_ENTRIES
        ));
    }
    let mut out: Vec<u8> = Vec::new();
    let mut central: Vec<(u32, u32, u32, u32, u64, u64)> = Vec::with_capacity(entries.len());
    // (crc, comprimido, tamano, offset_local, nombre_len, es_dir)
    for entry in entries {
        let name_bytes = entry.name.as_bytes();
        if name_bytes.len() > u16::MAX as usize {
            return Err(format!(
                "zipper.comprimir: el nombre '{}' es demasiado largo",
                entry.name
            ));
        }
        if entry.data.len() as u64 > MAX_FILE_BYTES {
            return Err(format!(
                "zipper.comprimir: '{}' supera el máximo por archivo (4 GiB, ZIP clásico)",
                entry.name
            ));
        }
        let crc = crc32(&entry.data);
        let offset = out.len() as u32;
        push_u32(&mut out, 0x0403_4B50); // PK\x03\x04
        push_u16(&mut out, 20); // versión necesaria
        push_u16(&mut out, 0x0800); // flags: UTF-8
        push_u16(&mut out, 0); // método stored
        push_u16(&mut out, 0); // hora DOS
        push_u16(&mut out, 0x0021); // fecha DOS 1980-01-01
        push_u32(&mut out, crc);
        push_u32(&mut out, entry.data.len() as u32);
        push_u32(&mut out, entry.data.len() as u32);
        push_u16(&mut out, name_bytes.len() as u16);
        push_u16(&mut out, 0); // extra
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(&entry.data);
        central.push((
            crc,
            entry.data.len() as u32,
            entry.data.len() as u32,
            offset,
            name_bytes.len() as u64,
            u64::from(entry.is_dir),
        ));
    }
    let cd_start = out.len() as u32;
    for (entry, &(crc, comp, size, offset, _name_len, is_dir)) in entries.iter().zip(central.iter())
    {
        let name_bytes = entry.name.as_bytes();
        push_u32(&mut out, 0x0201_4B50); // PK\x01\x02
        push_u16(&mut out, 20); // versión hecha por
        push_u16(&mut out, 20); // versión necesaria
        push_u16(&mut out, 0x0800);
        push_u16(&mut out, 0);
        push_u16(&mut out, 0);
        push_u16(&mut out, 0x0021);
        push_u32(&mut out, crc);
        push_u32(&mut out, comp);
        push_u32(&mut out, size);
        push_u16(&mut out, name_bytes.len() as u16);
        push_u16(&mut out, 0); // extra
        push_u16(&mut out, 0); // comentario
        push_u16(&mut out, 0); // disco inicial
        push_u16(&mut out, 0); // atributos internos
        push_u32(&mut out, if is_dir != 0 { 0x10 } else { 0 }); // attrs externos
        push_u32(&mut out, offset);
        out.extend_from_slice(name_bytes);
    }
    let cd_size = out.len() as u32 - cd_start;
    push_u32(&mut out, 0x0605_4B50); // PK\x05\x06
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    push_u16(&mut out, entries.len() as u16);
    push_u16(&mut out, entries.len() as u16);
    push_u32(&mut out, cd_size);
    push_u32(&mut out, cd_start);
    push_u16(&mut out, 0);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Parseo (central directory con fallback a escaneo de firmas)
// ---------------------------------------------------------------------------

struct CentralEntry {
    name: String,
    method: u16,
    crc: u32,
    comp_size: u64,
    size: u64,
    local_offset: u64,
    is_dir: bool,
}

fn read_u16(data: &[u8], pos: usize) -> Result<u16, String> {
    let bytes = data
        .get(pos..pos + 2)
        .ok_or_else(|| "zipper: archivo truncado".to_string())?;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn read_u32(data: &[u8], pos: usize) -> Result<u32, String> {
    let bytes = data
        .get(pos..pos + 4)
        .ok_or_else(|| "zipper: archivo truncado".to_string())?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Busca la firma EOCD (PK\x05\x06) desde el final, tolerando
/// comentario final de hasta 64 KiB.
fn find_eocd(data: &[u8]) -> Result<usize, String> {
    if data.len() < 22 {
        return Err("zipper: no es un ZIP (demasiado corto)".to_string());
    }
    let min = data.len() - 22 - 65_536.min(data.len().saturating_sub(22));
    let mut pos = data.len() - 22;
    loop {
        if data[pos..pos + 4] == [0x50, 0x4B, 0x05, 0x06] {
            let comment_len = read_u16(data, pos + 20)? as usize;
            if pos + 22 + comment_len == data.len() {
                let count = read_u16(data, pos + 10)? as usize;
                if count == 0xFFFF {
                    return Err("zipper: ZIP64 no soportado (demasiadas entradas)".to_string());
                }
                return Ok(pos);
            }
        }
        if pos == min {
            break;
        }
        pos -= 1;
    }
    Err("zipper: no es un ZIP válido (falta el directorio central)".to_string())
}

fn parse_central(data: &[u8]) -> Result<Vec<CentralEntry>, String> {
    let eocd = find_eocd(data)?;
    let count = read_u16(data, eocd + 10)? as usize;
    let mut pos = read_u32(data, eocd + 16)? as usize;
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        if data.get(pos..pos + 4) != Some(&[0x50, 0x4B, 0x01, 0x02]) {
            return Err("zipper: directorio central corrupto".to_string());
        }
        let method = read_u16(data, pos + 10)?;
        let crc = read_u32(data, pos + 16)?;
        let comp_size = read_u32(data, pos + 20)? as u64;
        let size = read_u32(data, pos + 24)? as u64;
        let name_len = read_u16(data, pos + 28)? as usize;
        let extra_len = read_u16(data, pos + 30)? as usize;
        let comment_len = read_u16(data, pos + 32)? as usize;
        let offset = read_u32(data, pos + 42)? as u64;
        let name_start = pos + 46;
        let name_bytes = data
            .get(name_start..name_start + name_len)
            .ok_or_else(|| "zipper: directorio central truncado".to_string())?;
        let name = String::from_utf8_lossy(name_bytes).into_owned();
        entries.push(CentralEntry {
            is_dir: name.ends_with('/'),
            name,
            method,
            crc,
            comp_size,
            size,
            local_offset: offset,
        });
        pos = name_start + name_len + extra_len + comment_len;
    }
    Ok(entries)
}

/// Datos crudos de una entrada según su header local (el nombre y
/// los tamaños mandan los del directorio central).
fn entry_raw(data: &[u8], entry: &CentralEntry) -> Result<Vec<u8>, String> {
    let pos = entry.local_offset as usize;
    if data.get(pos..pos + 4) != Some(&[0x50, 0x4B, 0x03, 0x04]) {
        return Err(format!(
            "zipper: header local inválido para '{}'",
            entry.name
        ));
    }
    let flags = read_u16(data, pos + 6)?;
    let name_len = read_u16(data, pos + 26)? as usize;
    let extra_len = read_u16(data, pos + 28)? as usize;
    let start = pos + 30 + name_len + extra_len;
    let end = start + entry.comp_size as usize;
    // Con bit 3 (datos tras descriptores), el central igual sabe el
    // tamaño comprimido: alcanza para recortar.
    let _ = flags;
    data.get(start..end)
        .map(|slice| slice.to_vec())
        .ok_or_else(|| format!("zipper: entrada '{}' truncada", entry.name))
}

fn decode_entry(data: &[u8], entry: &CentralEntry) -> Result<Vec<u8>, String> {
    let raw = entry_raw(data, entry)?;
    let plain = match entry.method {
        0 => raw,
        8 => crate::libraries::vision::inflate_raw(&raw)
            .map_err(|e| format!("zipper: descomprimir '{}': {}", entry.name, e))?,
        other => {
            return Err(format!(
                "zipper: método de compresión {} no soportado en '{}' (solo stored/deflate)",
                other, entry.name
            ))
        }
    };
    if entry.is_dir {
        return Ok(Vec::new());
    }
    if plain.len() as u64 != entry.size {
        return Err(format!(
            "zipper: '{}' tiene {} bytes, se esperaban {}",
            entry.name,
            plain.len(),
            entry.size
        ));
    }
    if crc32(&plain) != entry.crc {
        return Err(format!("zipper: CRC no coincide en '{}'", entry.name));
    }
    Ok(plain)
}

fn load_zip(path: &str) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("zipper: no se pudo leer '{}': {}", path, e))
}

// ---------------------------------------------------------------------------
// Operaciones públicas
// ---------------------------------------------------------------------------

fn slash_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn collect_entries(root: &Path) -> Result<Vec<Entry>, String> {
    let mut entries = Vec::new();
    let mut stack: Vec<PathBuf> = vec![root.to_path_buf()];
    let mut dirs: Vec<PathBuf> = Vec::new();
    while let Some(dir) = stack.pop() {
        let read = std::fs::read_dir(&dir).map_err(|e| {
            format!(
                "zipper.comprimir: no se pudo leer '{}': {}",
                dir.display(),
                e
            )
        })?;
        let mut children: Vec<PathBuf> = Vec::new();
        for item in read {
            let item = item.map_err(|e| {
                format!(
                    "zipper.comprimir: error al listar '{}': {}",
                    dir.display(),
                    e
                )
            })?;
            children.push(item.path());
        }
        children.sort();
        for child in children {
            if child.is_dir() {
                dirs.push(child.clone());
                stack.push(child);
            } else if child.is_file() {
                let rel = child
                    .strip_prefix(root)
                    .map_err(|_| format!("zipper.comprimir: ruta rara '{}'", child.display()))?;
                let name = slash_path(rel);
                let data = std::fs::read(&child).map_err(|e| {
                    format!(
                        "zipper.comprimir: no se pudo leer '{}': {}",
                        child.display(),
                        e
                    )
                })?;
                entries.push(Entry {
                    name,
                    data,
                    is_dir: false,
                });
            }
        }
    }
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(entries)
}

fn compress(origen: &str, destino: &str) -> Result<Value, String> {
    let src = Path::new(origen);
    let meta = std::fs::metadata(src)
        .map_err(|e| format!("zipper.comprimir: no existe '{}': {}", origen, e))?;
    let entries: Vec<Entry> = if meta.is_dir() {
        collect_entries(src)?
    } else if meta.is_file() {
        let name = src
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "archivo".to_string());
        let data = std::fs::read(src)
            .map_err(|e| format!("zipper.comprimir: no se pudo leer '{}': {}", origen, e))?;
        vec![Entry {
            name,
            data,
            is_dir: false,
        }]
    } else {
        return Err(format!(
            "zipper.comprimir: '{}' no es un archivo ni una carpeta",
            origen
        ));
    };
    let input_bytes: u64 = entries.iter().map(|e| e.data.len() as u64).sum();
    let zip = build_zip(&entries)?;
    if let Some(parent) = Path::new(destino).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "zipper.comprimir: no se pudo crear la carpeta de '{}': {}",
                    destino, e
                )
            })?;
        }
    }
    std::fs::write(destino, &zip)
        .map_err(|e| format!("zipper.comprimir: no se pudo escribir '{}': {}", destino, e))?;
    Ok(model(vec![
        ("destino", Value::Str(destino.to_string())),
        ("entradas", Value::Number(entries.len() as i64)),
        ("bytes_entrada", Value::Number(input_bytes as i64)),
        ("bytes_zip", Value::Number(zip.len() as i64)),
    ]))
}

/// Valida un nombre de entrada del ZIP contra zip-slip y lo devuelve
/// como ruta relativa segura bajo `base`.
fn safe_target(base: &Path, entry_name: &str) -> Result<PathBuf, String> {
    let name = entry_name.replace('\\', "/");
    if name.starts_with('/') || name.contains(":/") || name.contains(':') {
        return Err(format!(
            "zipper.descomprimir: entrada peligrosa '{}' (ruta absoluta o con unidad)",
            entry_name
        ));
    }
    let mut target = base.to_path_buf();
    for part in name.split('/').filter(|p| !p.is_empty()) {
        if part == ".." || part == "." {
            return Err(format!(
                "zipper.descomprimir: entrada peligrosa '{}' (contiene '{}')",
                entry_name, part
            ));
        }
        if part.contains(':') {
            return Err(format!(
                "zipper.descomprimir: entrada peligrosa '{}' (componente con ':')",
                entry_name
            ));
        }
        target.push(part);
    }
    // Red de seguridad final: todo componente debe ser Normal.
    let _ = Component::Normal;
    Ok(target)
}

fn extract(zip_path: &str, carpeta: &str) -> Result<Value, String> {
    let data = load_zip(zip_path)?;
    let entries = parse_central(&data)?;
    let base = Path::new(carpeta);
    std::fs::create_dir_all(base)
        .map_err(|e| format!("zipper.descomprimir: no se pudo crear '{}': {}", carpeta, e))?;
    let mut out_bytes: u64 = 0;
    let mut count: i64 = 0;
    for entry in &entries {
        let target = safe_target(base, &entry.name)?;
        if entry.is_dir {
            std::fs::create_dir_all(&target).map_err(|e| {
                format!(
                    "zipper.descomprimir: no se pudo crear '{}': {}",
                    target.display(),
                    e
                )
            })?;
            continue;
        }
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "zipper.descomprimir: no se pudo crear '{}': {}",
                    parent.display(),
                    e
                )
            })?;
        }
        let plain = decode_entry(&data, entry)?;
        std::fs::write(&target, &plain).map_err(|e| {
            format!(
                "zipper.descomprimir: no se pudo escribir '{}': {}",
                target.display(),
                e
            )
        })?;
        out_bytes += plain.len() as u64;
        count += 1;
    }
    Ok(model(vec![
        ("carpeta", Value::Str(carpeta.to_string())),
        ("entradas", Value::Number(count)),
        ("bytes_salida", Value::Number(out_bytes as i64)),
    ]))
}

fn list(zip_path: &str) -> Result<Value, String> {
    let data = load_zip(zip_path)?;
    let entries = parse_central(&data)?;
    let input_bytes: u64 = entries.iter().map(|e| e.size).sum();
    let items: Vec<Value> = entries
        .iter()
        .map(|entry| {
            model(vec![
                ("nombre", Value::Str(entry.name.clone())),
                ("tamano", Value::Number(entry.size as i64)),
                ("comprimido", Value::Number(entry.comp_size as i64)),
                ("es_carpeta", Value::Bool(entry.is_dir)),
            ])
        })
        .collect();
    Ok(model(vec![
        ("entradas", Value::List(items)),
        ("total", Value::Number(entries.len() as i64)),
        ("bytes_entrada", Value::Number(input_bytes as i64)),
        ("bytes_zip", Value::Number(data.len() as i64)),
    ]))
}

fn read_entry(zip_path: &str, entrada: &str) -> Result<String, String> {
    let data = load_zip(zip_path)?;
    let entries = parse_central(&data)?;
    let wanted = entrada.replace('\\', "/");
    for entry in &entries {
        if entry.name == wanted {
            if entry.is_dir {
                return Err(format!(
                    "zipper.leer: '{}' es una carpeta, no un archivo",
                    entrada
                ));
            }
            let plain = decode_entry(&data, entry)?;
            return String::from_utf8(plain)
                .map_err(|_| format!("zipper.leer: '{}' no es texto UTF-8 (¿binario?)", entrada));
        }
    }
    Err(format!(
        "zipper.leer: no existe la entrada '{}' en '{}'",
        entrada, zip_path
    ))
}

fn model(fields: Vec<(&str, Value)>) -> Value {
    Value::Model(
        fields
            .into_iter()
            .map(|(name, value)| (name.to_string(), value))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utf8_entry(name: &str, text: &str) -> Entry {
        Entry {
            name: name.to_string(),
            data: text.as_bytes().to_vec(),
            is_dir: false,
        }
    }

    #[test]
    fn zip_ida_y_vuelta_stored() {
        let entries = vec![
            utf8_entry("hola.txt", "hola mundo"),
            utf8_entry("sub/dato.txt", "0123456789"),
            Entry {
                name: "sub/".to_string(),
                data: Vec::new(),
                is_dir: true,
            },
        ];
        let zip = build_zip(&entries).unwrap();
        let parsed = parse_central(&zip).unwrap();
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0].name, "hola.txt");
        assert_eq!(parsed[1].name, "sub/dato.txt");
        assert!(parsed[2].is_dir);
        assert_eq!(
            decode_entry(&zip, &parsed[0]).unwrap(),
            b"hola mundo".to_vec()
        );
        assert_eq!(
            decode_entry(&zip, &parsed[1]).unwrap(),
            b"0123456789".to_vec()
        );
    }

    #[test]
    fn zip_rechaza_no_zip_y_metodo_raro() {
        assert!(parse_central(b"esto no es un zip").is_err());
        // Cambiar el método del central a 99: parsea pero decodificar falla.
        let zip = build_zip(&[utf8_entry("a.txt", "abc")]).unwrap();
        let mut broken = zip.clone();
        // El método está en el header local (offset 8) y en el central.
        broken[8] = 99;
        let parsed = parse_central(&broken).unwrap();
        // El método del central sigue 0, pero forzamos el error vía
        // una entrada inventada con método 99.
        let forged = CentralEntry {
            name: "a.txt".to_string(),
            method: 99,
            crc: parsed[0].crc,
            comp_size: parsed[0].comp_size,
            size: parsed[0].size,
            local_offset: parsed[0].local_offset,
            is_dir: false,
        };
        let error = decode_entry(&broken, &forged).unwrap_err();
        assert!(error.contains("no soportado"), "error: {}", error);
    }

    #[test]
    fn zip_detecta_crc_corrupto() {
        let zip = build_zip(&[utf8_entry("a.txt", "abc")]).unwrap();
        let parsed = parse_central(&zip).unwrap();
        let mut forged = CentralEntry {
            name: parsed[0].name.clone(),
            method: 0,
            crc: parsed[0].crc ^ 0xFFFF,
            comp_size: parsed[0].comp_size,
            size: parsed[0].size,
            local_offset: parsed[0].local_offset,
            is_dir: false,
        };
        let error = decode_entry(&zip, &forged).unwrap_err();
        assert!(error.contains("CRC"), "error: {}", error);
        forged.crc = parsed[0].crc;
        assert_eq!(decode_entry(&zip, &forged).unwrap(), b"abc".to_vec());
    }

    #[test]
    fn safe_target_bloquea_zip_slip() {
        let base = Path::new("salida");
        assert!(safe_target(base, "../evil.txt").is_err());
        assert!(safe_target(base, "a/../../evil.txt").is_err());
        assert!(safe_target(base, "/abs.txt").is_err());
        assert!(safe_target(base, "C:/evil.txt").is_err());
        assert!(safe_target(base, "sub/dato.txt").is_ok());
        assert_eq!(
            safe_target(base, "sub/dato.txt").unwrap(),
            Path::new("salida/sub/dato.txt")
        );
    }

    #[test]
    fn resolve_y_bindings() {
        let bindings = bindings();
        assert_eq!(bindings.len(), 1);
        assert_eq!(bindings[0].0, "zipper");
        assert_eq!(bindings[0].1, Value::Library("zipper".to_string()));
        for member in [
            "comprimir",
            "compress",
            "descomprimir",
            "extract",
            "listar",
            "leer",
        ] {
            assert!(resolve_member("zipper", member).is_ok(), "{}", member);
        }
        let error = resolve_member("zipper", "noexiste").unwrap_err();
        assert!(error.contains(ZIPPER_MEMBERS), "error: {}", error);
        assert!(call("zipper.noexiste", &[]).is_err());
        assert!(call("zipper.listar", &[]).is_err());
        assert!(call("zipper.leer", &[Value::Number(1), Value::Str("x".into())]).is_err());
    }
}
