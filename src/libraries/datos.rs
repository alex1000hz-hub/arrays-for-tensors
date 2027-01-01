use crate::tensor::{check_shape_limit, Tensor};
use crate::value::Value;

/// Librería `data` (alias `datos`): datos para entrenar, sin librerías
/// externas. Todo devuelve Model con las piezas listas para el loop:
///
///   collect datos
///   let ds = datos.csv("datos.csv")            // x, y, filas, columnas, encabezados
///   let ds2 = datos.csv_text("x,y\n1,2\n3,4")  // igual, desde texto
///   let norm = datos.normalizar(ds.x)          // x, media, desviacion
///   let listo = datos.aplicar(otro_x, norm.media, norm.desviacion)
///   let sec = datos.secuencias(ids, 4, 2)      // entradas, salidas (paso opcional)
///   let oh = datos.one_hot(ids, 10)            // tensor [len(ids), 10] con 1s
///   let loader = datos.dataloader(ds.x, ds.y, 32, true, 42)
///   let lote = loader.lote()                   // Model {x, y, indice}
///   let texto = datos.a_json(model)            // JSON de un valor (Model/tensor/lista/número/stringt/bool/nil)
///   let v = datos.desde_json(texto)            // inverso: objetos -> Model, arreglos -> tensor o lista, null -> nil
///   datos.guardar_json(v, "x.json")            // escribe el archivo (devuelve true)
///   let v2 = datos.leer_json("x.json")         // lee y parsea en un paso
///
/// `csv`/`csv_text` aceptan comillas dobles, comas y saltos de línea
/// dentro de comillas y `""` como comilla escapada. Asume primera fila
/// de encabezado si no es numérica y última columna = objetivo (y).
/// `dataloader` es con estado (lo crea el intérprete); el resto son
/// funciones puras tensor -> tensor/Model.
pub fn bindings() -> Vec<(String, Value)> {
    vec![
        ("data".to_string(), Value::Library("data".to_string())),
        ("datos".to_string(), Value::Library("data".to_string())),
    ]
}

fn canonical(path: &str) -> &str {
    match path {
        "datos" => "data",
        other => other,
    }
}

pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    match (canonical(path), member) {
        ("data", "csv") => Ok(Value::NativeFn("data.csv".to_string())),
        ("data", "csv_text") => Ok(Value::NativeFn("data.csv_text".to_string())),
        ("data", "shuffle") => Ok(Value::NativeFn("data.shuffle".to_string())),
        ("data", "split") => Ok(Value::NativeFn("data.split".to_string())),
        ("data", "secuencias") => Ok(Value::NativeFn("data.secuencias".to_string())),
        ("data", "one_hot") => Ok(Value::NativeFn("data.one_hot".to_string())),
        ("data", "normalizar") => Ok(Value::NativeFn("data.normalizar".to_string())),
        ("data", "aplicar") => Ok(Value::NativeFn("data.aplicar".to_string())),
        ("data", "dataloader") => Ok(Value::NativeFn("data.dataloader".to_string())),
        ("data", "aumentar") | ("data", "augment") => {
            Ok(Value::NativeFn("data.aumentar".to_string()))
        }
        ("data", "a_json") | ("data", "to_json") => {
            Ok(Value::NativeFn("data.a_json".to_string()))
        }
        ("data", "desde_json") | ("data", "from_json") => {
            Ok(Value::NativeFn("data.desde_json".to_string()))
        }
        ("data", "guardar_json") | ("data", "save_json") => {
            Ok(Value::NativeFn("data.guardar_json".to_string()))
        }
        ("data", "leer_json") | ("data", "load_json") => {
            Ok(Value::NativeFn("data.leer_json".to_string()))
        }
        _ => Err(format!(
            "La librería '{}' no tiene '{}'. En 'data/datos': csv, csv_text, shuffle, split, secuencias, one_hot, normalizar, aplicar, dataloader, aumentar, a_json, desde_json, guardar_json, leer_json",
            path, member
        )),
    }
}

pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    match id {
        "data.csv" => {
            if args.len() != 1 {
                return Err("datos.csv espera (ruta)".to_string());
            }
            let path = expect_string(&args[0], "La ruta de datos.csv")?;
            load_csv(&path)
        }
        "data.csv_text" => {
            if args.len() != 1 {
                return Err("datos.csv_text espera (texto)".to_string());
            }
            let text = expect_string(&args[0], "El texto de datos.csv_text")?;
            parse_csv_value(&text)
        }
        "data.shuffle" => {
            if args.len() < 2 || args.len() > 3 {
                return Err("datos.shuffle espera (x, y[, semilla])".to_string());
            }
            let x = expect_tensor(&args[0], "datos.shuffle: x")?;
            let y = expect_tensor(&args[1], "datos.shuffle: y")?;
            let seed = if args.len() == 3 {
                expect_int(&args[2], "la semilla de datos.shuffle")?
            } else {
                42
            };
            shuffle_xy(&x, &y, seed)
        }
        "data.split" => {
            if args.len() != 3 {
                return Err("datos.split espera (x, y, fraccion_train)".to_string());
            }
            let x = expect_tensor(&args[0], "datos.split: x")?;
            let y = expect_tensor(&args[1], "datos.split: y")?;
            let fraction = match &args[2] {
                Value::Number(number) => *number as f64,
                Value::Decimal(dec) => *dec,
                other => {
                    return Err(format!(
                        "datos.split: la fracción debe ser un número, pero se obtuvo {}",
                        other.type_name()
                    ))
                }
            };
            split_xy(&x, &y, fraction)
        }
        "data.secuencias" => {
            if args.len() < 2 || args.len() > 3 {
                return Err("datos.secuencias espera (ids, largo[, paso])".to_string());
            }
            let ids = expect_tensor(&args[0], "datos.secuencias: ids")?;
            let largo = expect_int(&args[1], "el largo de datos.secuencias")?;
            let paso = if args.len() == 3 {
                expect_int(&args[2], "el paso de datos.secuencias")?
            } else {
                1
            };
            secuencias(&ids, largo, paso)
        }
        "data.one_hot" => {
            if args.len() != 2 {
                return Err("datos.one_hot espera (ids, depth)".to_string());
            }
            let depth = expect_int(&args[1], "la profundidad de datos.one_hot")?;
            if depth <= 0 {
                return Err("datos.one_hot: depth debe ser >= 1".to_string());
            }
            let depth = depth as usize;
            let ids: Vec<i64> = match &args[0] {
                Value::Tensor(tensor) => {
                    if tensor.ndim() != 1 {
                        return Err(format!(
                            "datos.one_hot espera ids 1D, pero la forma es {}",
                            crate::tensor::format_shape(tensor.shape())
                        ));
                    }
                    let mut ids = Vec::with_capacity(tensor.numel());
                    for &value in tensor.data() {
                        if !value.is_finite() || value.fract() != 0.0 {
                            return Err(format!("datos.one_hot: id inválido {}", value));
                        }
                        if value < 0.0 {
                            return Err(format!("datos.one_hot: id negativo {}", value as i64));
                        }
                        ids.push(value as i64);
                    }
                    ids
                }
                Value::List(items) => {
                    let mut ids = Vec::with_capacity(items.len());
                    for item in items {
                        let id = expect_int(item, "un id de datos.one_hot")?;
                        if id < 0 {
                            return Err(format!("datos.one_hot: id negativo {}", id));
                        }
                        ids.push(id);
                    }
                    ids
                }
                other => {
                    return Err(format!(
                        "datos.one_hot espera ids como tensor 1D o lista, pero se obtuvo {}",
                        other.type_name()
                    ))
                }
            };
            check_shape_limit("datos.one_hot", &[ids.len(), depth])?;
            let mut data = vec![0.0; ids.len() * depth];
            for (row, &id) in ids.iter().enumerate() {
                if id as usize >= depth {
                    return Err(format!(
                        "datos.one_hot: id {} fuera de rango para depth {}",
                        id, depth
                    ));
                }
                data[row * depth + id as usize] = 1.0;
            }
            Ok(Value::Tensor(Tensor::new(data, vec![ids.len(), depth])?))
        }
        "data.normalizar" => {
            if args.len() != 1 {
                return Err("datos.normalizar espera (x)".to_string());
            }
            let x = expect_tensor(&args[0], "datos.normalizar: x")?;
            normalizar(&x)
        }
        "data.aplicar" => {
            if args.len() != 3 {
                return Err(
                    "datos.aplicar espera (x, media, desviacion)".to_string()
                );
            }
            let x = expect_tensor(&args[0], "datos.aplicar: x")?;
            let media = expect_stats_tensor(&args[1], "datos.aplicar: media")?;
            let desviacion = expect_stats_tensor(&args[2], "datos.aplicar: desviacion")?;
            Ok(Value::Tensor(aplicar(&x, &media, &desviacion)?))
        }
        "data.dataloader" => Err(
            "datos.dataloader se crea desde el intérprete (una sola forma: datos.dataloader(x, y, tamano[, barajar[, semilla]]))"
                .to_string(),
        ),
        "data.aumentar" => {
            if args.len() < 3 || args.len() > 6 {
                return Err(
                    "datos.aumentar espera (x, y, modo[, ...]): \"ruido\" (escala, n[, semilla]), \"flip\" (prob[, semilla]), \"mixup\" (alfa[, n, semilla])"
                        .to_string(),
                );
            }
            let x = expect_tensor(&args[0], "datos.aumentar: x")?;
            let y = expect_tensor(&args[1], "datos.aumentar: y")?;
            let modo = expect_string(&args[2], "datos.aumentar: el modo")?;
            aumentar(&x, &y, &modo, &args[3..])
        }
        "data.a_json" => {
            if args.len() != 1 {
                return Err("datos.a_json espera (valor)".to_string());
            }
            Ok(Value::Str(value_to_json(&args[0])?))
        }
        "data.desde_json" => {
            if args.len() != 1 {
                return Err("datos.desde_json espera (texto)".to_string());
            }
            let text = expect_string(&args[0], "El texto de datos.desde_json")?;
            let parsed = crate::libraries::notebooks::parse_note_json(&text).map_err(|e| {
                e.replace("JSON de nota inválido", "datos.desde_json: JSON inválido")
            })?;
            Ok(json_to_value(&parsed)?)
        }
        "data.guardar_json" => {
            if args.len() != 2 {
                return Err("datos.guardar_json espera (valor, ruta)".to_string());
            }
            let route = expect_string(&args[1], "La ruta de datos.guardar_json")?;
            let json = value_to_json(&args[0])?;
            std::fs::write(&route, format!("{}\n", json)).map_err(|e| {
                format!(
                    "datos.guardar_json: no se pudo escribir '{}': {}",
                    route, e
                )
            })?;
            Ok(Value::Bool(true))
        }
        "data.leer_json" => {
            if args.len() != 1 {
                return Err("datos.leer_json espera (ruta)".to_string());
            }
            let route = expect_string(&args[0], "La ruta de datos.leer_json")?;
            let text = std::fs::read_to_string(&route).map_err(|e| {
                format!(
                    "datos.leer_json: no se pudo leer '{}': {}",
                    route, e
                )
            })?;
            let parsed = crate::libraries::notebooks::parse_note_json(&text).map_err(|e| {
                e.replace("JSON de nota inválido", "datos.leer_json: JSON inválido")
            })?;
            Ok(json_to_value(&parsed)?)
        }
        _ => Err(format!(
            "Función de librería no encontrada: '{}'. Disponibles: data.csv, data.csv_text, data.shuffle, data.split, data.secuencias, data.one_hot, data.normalizar, data.aplicar, data.dataloader, data.aumentar, data.a_json, data.desde_json, data.guardar_json, data.leer_json",
            id
        )),
    }
}

/// Convierte un `Value` del lenguaje a texto JSON. Model -> objeto,
/// tensor -> arreglo anidado según su forma, lista -> arreglo
/// (los elementos no serializables van como texto descriptivo vía
/// `write`-like), número/decimal -> número, stringt -> stringt
/// escapado, bool -> true/false, nil -> null. El resto (fn, imagen,
/// video, librería) es error claro: no tiene representación JSON.
fn value_to_json(value: &Value) -> Result<String, String> {
    use crate::libraries::notebooks::{format_json_number, json_escape, tensor_to_json};
    match value {
        Value::Nil => Ok("null".to_string()),
        Value::Bool(flag) => Ok(flag.to_string()),
        Value::Number(number) => Ok(number.to_string()),
        Value::Decimal(dec) => Ok(format_json_number(*dec)),
        Value::Str(text) => Ok(format!("\"{}\"", json_escape(text))),
        Value::Tensor(tensor) => Ok(tensor_to_json(tensor)),
        Value::Model(fields) => {
            let parts: Vec<String> = fields
                .iter()
                .map(|(key, item)| {
                    Ok(format!(
                        "\"{}\": {}",
                        json_escape(key),
                        value_to_json(item)?
                    ))
                })
                .collect::<Result<Vec<_>, String>>()?;
            Ok(format!("{{{}}}", parts.join(", ")))
        }
        Value::List(items) => {
            let parts: Vec<String> = items
                .iter()
                .map(value_to_json)
                .collect::<Result<Vec<_>, String>>()?;
            Ok(format!("[{}]", parts.join(", ")))
        }
        other => Err(format!(
            "datos.a_json: un valor de tipo {} no tiene representación JSON",
            other.type_name()
        )),
    }
}

/// Convierte el árbol JSON parseado (`NoteJson`) de vuelta a `Value`:
/// objeto -> Model, arreglo -> tensor cuando es numérico y regular
/// (mismo criterio que las notas) o lista en caso contrario,
/// null -> nil, stringt/bool igual, entero -> number, resto ->
/// decimal.
fn json_to_value(node: &crate::libraries::notebooks::NoteJson) -> Result<Value, String> {
    use crate::libraries::notebooks::{json_val_to_tensor, NoteJson};
    fn is_integer(number: f64) -> bool {
        number.is_finite()
            && number.fract() == 0.0
            && number >= i64::MIN as f64
            && number <= i64::MAX as f64
    }
    match node {
        NoteJson::Null => Ok(Value::Nil),
        NoteJson::Bool(flag) => Ok(Value::Bool(*flag)),
        NoteJson::Num(number) => {
            if is_integer(*number) {
                Ok(Value::Number(*number as i64))
            } else {
                Ok(Value::Decimal(*number))
            }
        }
        NoteJson::Str(text) => Ok(Value::Str(text.clone())),
        NoteJson::Obj(fields) => {
            let mut model = Vec::with_capacity(fields.len());
            for (key, item) in fields {
                model.push((key.clone(), json_to_value(item)?));
            }
            Ok(Value::Model(model))
        }
        NoteJson::Arr(items) => {
            let tensor = json_val_to_tensor(&to_json_val(node));
            match tensor {
                Ok(tensor)
                    if items.iter().all(|item| {
                        matches!(item, NoteJson::Num(_)) || matches!(item, NoteJson::Arr(_))
                    }) =>
                {
                    Ok(Value::Tensor(tensor))
                }
                _ => {
                    let mut list = Vec::with_capacity(items.len());
                    for item in items {
                        list.push(json_to_value(item)?);
                    }
                    Ok(Value::List(list))
                }
            }
        }
    }
}

/// `NoteJson` (parseo completo) -> `JsonVal` (solo números/arreglos,
/// el formato que ya entiende `json_val_to_tensor`). Devuelve None
/// si hay strings/bools/null/objetos adentro.
fn to_json_val(
    node: &crate::libraries::notebooks::NoteJson,
) -> crate::libraries::notebooks::JsonVal {
    use crate::libraries::notebooks::{JsonVal, NoteJson};
    match node {
        NoteJson::Num(number) => JsonVal::Num(*number),
        NoteJson::Arr(items) => JsonVal::Arr(items.iter().map(to_json_val).collect()),
        _ => JsonVal::Num(0.0),
    }
}

fn expect_string(value: &Value, what: &str) -> Result<String, String> {
    match value {
        Value::Str(text) => Ok(text.clone()),
        other => Err(format!(
            "{} debe ser un string, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

fn expect_tensor(value: &Value, what: &str) -> Result<Tensor, String> {
    match value {
        Value::Tensor(tensor) => Ok(tensor.clone()),
        other => Err(format!(
            "{} debe ser un tensor, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

fn expect_stats_tensor(value: &Value, what: &str) -> Result<Tensor, String> {
    match value {
        Value::Tensor(tensor) => Ok(tensor.clone()),
        Value::Number(number) => Ok(Tensor::scalar(*number as f64)),
        Value::Decimal(number) => Ok(Tensor::scalar(*number)),
        other => Err(format!(
            "{} debe ser un tensor o un número, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

fn expect_int(value: &Value, what: &str) -> Result<i64, String> {
    match value {
        Value::Number(number) => Ok(*number),
        Value::Decimal(dec)
            if dec.is_finite()
                && dec.fract() == 0.0
                && *dec >= i64::MIN as f64
                && *dec < 9_223_372_036_854_775_808.0 =>
        {
            Ok(*dec as i64)
        }
        Value::Decimal(dec) => Err(format!(
            "{} debe ser un entero de 64 bits, pero se obtuvo {}",
            what, dec
        )),
        other => Err(format!(
            "{} debe ser un entero, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

fn row_numel(tensor: &Tensor) -> usize {
    tensor.shape()[1..].iter().product()
}

pub(crate) fn gather_rows(tensor: &Tensor, rows: &[usize]) -> Result<Tensor, String> {
    if tensor.ndim() == 0 {
        return Err("Se esperaba un tensor con filas (al menos 1D)".to_string());
    }
    let per_row = row_numel(tensor);
    let mut shape = tensor.shape().to_vec();
    shape[0] = rows.len();
    check_shape_limit("datos", &shape)?;
    let mut data = Vec::with_capacity(rows.len() * per_row);
    for &row in rows {
        if row >= tensor.shape()[0] {
            return Err(format!(
                "Fila {} fuera de rango (hay {} filas)",
                row,
                tensor.shape()[0]
            ));
        }
        data.extend_from_slice(&tensor.data()[row * per_row..(row + 1) * per_row]);
    }
    Tensor::new(data, shape)
}

pub(crate) fn shuffled_indices(count: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..count).collect();
    if count <= 1 {
        return order;
    }
    let mut state = if seed == 0 { 0x2545F4914F6CDD1D } else { seed };
    let mut next_rand = move || {
        // xorshift64*
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545F4914F6CDD1D)
    };
    for i in (1..count).rev() {
        let j = (next_rand() % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    order
}

fn check_pair(x: &Tensor, y: &Tensor, func: &str) -> Result<usize, String> {
    if x.ndim() == 0 || y.ndim() == 0 {
        return Err(format!("{}: x e y deben tener filas (al menos 1D)", func));
    }
    if x.shape()[0] != y.shape()[0] {
        return Err(format!(
            "{}: x tiene {} filas pero y tiene {}",
            func,
            x.shape()[0],
            y.shape()[0]
        ));
    }
    Ok(x.shape()[0])
}

/// Parte un CSV en filas/celdas respetando comillas dobles, comas y
/// saltos de línea dentro de comillas, y `""` como comilla escapada.
fn parse_csv_rows(text: &str) -> Result<Vec<Vec<String>>, String> {
    fn finish_field(row: &mut Vec<String>, field: &mut String, quoted: &mut bool) {
        let value = if *quoted {
            field.clone()
        } else {
            field.trim().to_string()
        };
        row.push(value);
        field.clear();
        *quoted = false;
    }

    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut chars = text.chars().peekable();
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut quoted = false;
    let mut quote_line = 1usize;
    let mut line = 1usize;

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else if ch == '\r' {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                field.push('\n');
                line += 1;
            } else {
                if ch == '\n' {
                    line += 1;
                }
                field.push(ch);
            }
            continue;
        }
        match ch {
            '"' if field.trim().is_empty() => {
                field.clear();
                in_quotes = true;
                quoted = true;
                quote_line = line;
            }
            ',' => finish_field(&mut row, &mut field, &mut quoted),
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                finish_field(&mut row, &mut field, &mut quoted);
                rows.push(std::mem::take(&mut row));
                line += 1;
            }
            '\n' => {
                finish_field(&mut row, &mut field, &mut quoted);
                rows.push(std::mem::take(&mut row));
                line += 1;
            }
            other => field.push(other),
        }
    }
    if in_quotes {
        return Err(format!(
            "CSV inválido: comilla sin cerrar (empezó en la línea {})",
            quote_line
        ));
    }
    if !row.is_empty() || !field.is_empty() || quoted {
        finish_field(&mut row, &mut field, &mut quoted);
        rows.push(row);
    }
    rows.retain(|cells| cells.iter().any(|cell| !cell.trim().is_empty()));
    Ok(rows)
}

fn parse_csv_value(text: &str) -> Result<Value, String> {
    let rows = parse_csv_rows(text)?;
    if rows.is_empty() {
        return Err("El CSV está vacío".to_string());
    }
    let cols = rows[0].len();
    if cols < 2 {
        return Err("El CSV necesita al menos 2 columnas (x..., y)".to_string());
    }
    let has_header = rows[0]
        .iter()
        .any(|cell| cell.trim().parse::<f64>().is_err());
    let headers = if has_header {
        rows[0].join(",")
    } else {
        String::new()
    };
    let data_rows = if has_header { &rows[1..] } else { &rows[..] };
    if data_rows.is_empty() {
        return Err("El CSV no tiene filas de datos".to_string());
    }
    let mut x_data: Vec<f64> = Vec::new();
    let mut y_data: Vec<f64> = Vec::new();
    for (line_idx, row) in data_rows.iter().enumerate() {
        if row.len() != cols {
            return Err(format!(
                "CSV fila {}: se esperaban {} columnas y hay {}",
                line_idx + if has_header { 2 } else { 1 },
                cols,
                row.len()
            ));
        }
        for (col_idx, cell) in row.iter().enumerate() {
            let cell_text = cell.trim();
            let value: f64 = cell_text
                .parse()
                .ok()
                .filter(|v: &f64| v.is_finite())
                .ok_or_else(|| {
                    format!(
                        "CSV fila {} columna {}: '{}' no es un número",
                        line_idx + if has_header { 2 } else { 1 },
                        col_idx + 1,
                        cell
                    )
                })?;
            if col_idx + 1 == cols {
                y_data.push(value);
            } else {
                x_data.push(value);
            }
        }
    }
    let n = data_rows.len();
    let x = Tensor::new(x_data, vec![n, cols - 1])?;
    let y = Tensor::new(y_data, vec![n, 1])?;
    Ok(Value::Model(vec![
        ("x".to_string(), Value::Tensor(x)),
        ("y".to_string(), Value::Tensor(y)),
        ("filas".to_string(), Value::Number(n as i64)),
        ("columnas".to_string(), Value::Number(cols as i64)),
        ("encabezados".to_string(), Value::Str(headers)),
    ]))
}

fn load_csv(path: &str) -> Result<Value, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("No se pudo leer el CSV '{}': {}", path, e))?;
    parse_csv_value(&text)
}

fn shuffle_xy(x: &Tensor, y: &Tensor, seed: i64) -> Result<Value, String> {
    let rows = check_pair(x, y, "datos.shuffle")?;
    let order = shuffled_indices(rows, seed as u64);
    Ok(Value::Model(vec![
        ("x".to_string(), Value::Tensor(gather_rows(x, &order)?)),
        ("y".to_string(), Value::Tensor(gather_rows(y, &order)?)),
        ("filas".to_string(), Value::Number(rows as i64)),
    ]))
}

fn slice_rows(tensor: &Tensor, start: usize, end: usize) -> Result<Tensor, String> {
    let per_row = row_numel(tensor);
    let data = tensor.data()[start * per_row..end * per_row].to_vec();
    let mut shape = tensor.shape().to_vec();
    shape[0] = end - start;
    Tensor::new(data, shape)
}

fn split_xy(x: &Tensor, y: &Tensor, fraction: f64) -> Result<Value, String> {
    let rows = check_pair(x, y, "datos.split")?;
    if !(fraction > 0.0 && fraction < 1.0) {
        return Err(format!(
            "datos.split: la fracción debe estar entre 0 y 1, pero es {}",
            fraction
        ));
    }
    let train_rows = ((rows as f64) * fraction).floor() as usize;
    if train_rows == 0 || train_rows >= rows {
        return Err(format!(
            "datos.split: la fracción {} deja un conjunto vacío ({} filas)",
            fraction, rows
        ));
    }
    Ok(Value::Model(vec![
        (
            "x_train".to_string(),
            Value::Tensor(slice_rows(x, 0, train_rows)?),
        ),
        (
            "y_train".to_string(),
            Value::Tensor(slice_rows(y, 0, train_rows)?),
        ),
        (
            "x_val".to_string(),
            Value::Tensor(slice_rows(x, train_rows, rows)?),
        ),
        (
            "y_val".to_string(),
            Value::Tensor(slice_rows(y, train_rows, rows)?),
        ),
    ]))
}

fn secuencias(ids: &Tensor, largo: i64, paso: i64) -> Result<Value, String> {
    if ids.ndim() != 1 {
        return Err(format!(
            "datos.secuencias espera ids 1D, pero la forma es {:?}",
            ids.shape()
        ));
    }
    if largo < 1 {
        return Err("datos.secuencias: el largo debe ser >= 1".to_string());
    }
    if paso < 1 {
        return Err("datos.secuencias: el paso debe ser >= 1".to_string());
    }
    let largo = largo as usize;
    let paso = paso as usize;
    let len = ids.shape()[0];
    if len <= largo {
        return Err(format!(
            "datos.secuencias: hay {} ids pero el largo es {} (no queda siguiente)",
            len, largo
        ));
    }
    let mut starts: Vec<usize> = Vec::new();
    let mut start = 0usize;
    while start + largo < len {
        starts.push(start);
        if matches!(start.checked_add(paso), Some(next) if next > start) {
            start += paso;
        } else {
            break;
        }
    }
    if starts.is_empty() {
        return Err(format!(
            "datos.secuencias: hay {} ids, largo {} y paso {} (no queda ninguna ventana con siguiente)",
            len, largo, paso
        ));
    }
    let count = starts.len();
    // Las ventanas pueden solaparse: count * largo puede superar el límite
    // de un tensor aunque los ids de entrada sean chicos. Validar antes de
    // reservar evita intentar asignar memoria gigante.
    check_shape_limit("datos.secuencias", &[count, largo])?;
    let mut entradas = Vec::with_capacity(count * largo);
    let mut salidas = Vec::with_capacity(count);
    for start in starts {
        entradas.extend_from_slice(&ids.data()[start..start + largo]);
        salidas.push(ids.data()[start + largo]);
    }
    Ok(Value::Model(vec![
        (
            "entradas".to_string(),
            Value::Tensor(Tensor::new(entradas, vec![count, largo])?),
        ),
        (
            "salidas".to_string(),
            Value::Tensor(Tensor::new(salidas, vec![count])?),
        ),
    ]))
}

/// Aplica una normalización `(x - media) / desviacion` con broadcast de
/// las estadísticas por fila (o escalares). Una desviación 0 se trata
/// como 1 para no dividir por cero.
fn aplicar(x: &Tensor, media: &Tensor, desviacion: &Tensor) -> Result<Tensor, String> {
    if x.ndim() == 0 {
        return Err("datos.aplicar espera un tensor con filas (al menos 1D)".to_string());
    }
    let per_row = row_numel(x);
    if per_row == 0 {
        return Err("datos.aplicar: las filas de x no pueden estar vacías".to_string());
    }
    let stat_value = |tensor: &Tensor, col: usize, what: &str| -> Result<f64, String> {
        let numel = tensor.numel();
        if numel == per_row {
            Ok(tensor.data()[col])
        } else if numel == 1 {
            Ok(tensor.data()[0])
        } else {
            Err(format!(
                "datos.aplicar: '{}' tiene {} valores y x tiene {} columnas por fila",
                what, numel, per_row
            ))
        }
    };
    let total = x.numel();
    let mut data = Vec::with_capacity(total);
    for index in 0..total {
        let col = index % per_row;
        let m = stat_value(media, col, "media")?;
        let d_raw = stat_value(desviacion, col, "desviacion")?;
        let d = if d_raw == 0.0 { 1.0 } else { d_raw };
        data.push((x.data()[index] - m) / d);
    }
    Tensor::new(data, x.shape().to_vec())
}

/// RNG chico con semilla (xorshift64*), mismo estilo que
/// `Tensor::rand`/`randn`. Sin semilla se siembra del reloj.
struct AugRng {
    state: u64,
}

impl AugRng {
    fn new(seed: Option<i64>) -> Self {
        let state = match seed {
            Some(s) => {
                let v = (s as u64) ^ 0x9E3779B97F4A7C15;
                if v == 0 {
                    0x2545F4914F6CDD1D
                } else {
                    v
                }
            }
            None => {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(0);
                let v = nanos ^ ((std::process::id() as u64) << 32) ^ 0x9E3779B97F4A7C15;
                if v == 0 {
                    0x2545F4914F6CDD1D
                } else {
                    v
                }
            }
        };
        AugRng { state }
    }

    fn next_u64(&mut self) -> u64 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        self.state.wrapping_mul(0x2545F4914F6CDD1D)
    }

    /// Uniforme en [0, 1).
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    /// Normal (0, 1) por Box–Muller (consume dos uniformes).
    fn normal(&mut self) -> f64 {
        let u1 = 1.0 - self.uniform(); // (0, 1]
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Gamma(shape, 1) por Marsaglia–Tsang (shape >= 1 va directo;
    /// para shape < 1 usa la identidad Gamma(a) = Gamma(a+1)·U^(1/a)).
    fn gamma(&mut self, shape: f64) -> f64 {
        if shape.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || !shape.is_finite() {
            return 1.0;
        }
        if shape < 1.0 {
            let u = self.uniform().max(f64::MIN_POSITIVE);
            return self.gamma(shape + 1.0) * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let mut x = self.normal();
            let mut v = 1.0 + c * x;
            while v <= 0.0 {
                x = self.normal();
                v = 1.0 + c * x;
            }
            v = v * v * v;
            let u = self.uniform();
            if u < 1.0 - 0.0331 * x.powi(4) {
                return d * v;
            }
            if u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }

    /// Beta(a, a) simétrica para mixup.
    fn beta_symmetric(&mut self, alpha: f64) -> f64 {
        if alpha <= 0.0 {
            return if self.uniform() < 0.5 { 0.0 } else { 1.0 };
        }
        let a = self.gamma(alpha);
        let b = self.gamma(alpha);
        if a + b <= 0.0 {
            0.5
        } else {
            a / (a + b)
        }
    }
}

fn expect_f64(value: &Value, what: &str) -> Result<f64, String> {
    match value {
        Value::Number(n) => Ok(*n as f64),
        Value::Decimal(d) => Ok(*d),
        other => Err(format!(
            "{} debe ser un número, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

fn expect_count(value: &Value, what: &str) -> Result<usize, String> {
    let n = expect_int(value, what)?;
    if n < 0 {
        return Err(format!("{} debe ser mayor o igual que cero", what));
    }
    Ok(n as usize)
}

fn with_rows(tensor: &Tensor, rows: usize, data: Vec<f64>) -> Result<Tensor, String> {
    let mut shape = tensor.shape().to_vec();
    if shape.is_empty() {
        return Err("datos.aumentar: se esperaba un tensor con filas".to_string());
    }
    shape[0] = rows;
    let result = Tensor::new(data, shape)?;
    Ok(result.with_meta(
        tensor.dtype(),
        tensor.device(),
        crate::tensor::next_tensor_id(),
    ))
}

fn aumentar(x: &Tensor, y: &Tensor, modo: &str, rest: &[Value]) -> Result<Value, String> {
    let rows = check_pair(x, y, "datos.aumentar")?;
    let per_row_x = row_numel(x);
    let per_row_y = row_numel(y);
    if per_row_x == 0 || per_row_y == 0 {
        return Err("datos.aumentar: las filas no pueden estar vacías".to_string());
    }
    match modo {
        "ruido" | "noise" => {
            if rest.len() < 2 || rest.len() > 3 {
                return Err("datos.aumentar \"ruido\" espera (escala, n[, semilla])".to_string());
            }
            let escala = expect_f64(&rest[0], "datos.aumentar: la escala")?;
            if !escala.is_finite() || escala < 0.0 {
                return Err(format!(
                    "datos.aumentar \"ruido\": la escala debe ser finita y mayor o igual que cero (se obtuvo {})",
                    escala
                ));
            }
            let n = expect_count(&rest[1], "datos.aumentar: n")?;
            let seed = if rest.len() == 3 {
                Some(expect_int(&rest[2], "la semilla")?)
            } else {
                None
            };
            let total = rows
                .checked_add(rows.saturating_mul(n))
                .ok_or_else(|| "datos.aumentar: demasiadas copias (desborde)".to_string())?;
            check_shape_limit("datos.aumentar", &[total, per_row_x.max(1)])?;
            check_shape_limit("datos.aumentar", &[total, per_row_y.max(1)])?;
            let mut rng = AugRng::new(seed);
            let mut x_data: Vec<f64> = Vec::with_capacity(total * per_row_x);
            let mut y_data: Vec<f64> = Vec::with_capacity(total * per_row_y);
            x_data.extend_from_slice(x.data());
            y_data.extend_from_slice(y.data());
            for _ in 0..n {
                for &v in x.data() {
                    // Con escala 0 el ruido es 0: copia exacta (sin
                    // consumir normales no importa, el resultado es el mismo).
                    x_data.push(v + escala * rng.normal());
                }
                y_data.extend_from_slice(y.data());
            }
            Ok(Value::Model(vec![
                ("x".to_string(), Value::Tensor(with_rows(x, total, x_data)?)),
                ("y".to_string(), Value::Tensor(with_rows(y, total, y_data)?)),
                ("filas".to_string(), Value::Number(total as i64)),
            ]))
        }
        "flip" | "espejar" => {
            if rest.is_empty() || rest.len() > 2 {
                return Err("datos.aumentar \"flip\" espera (prob[, semilla])".to_string());
            }
            let prob = expect_f64(&rest[0], "datos.aumentar: la probabilidad")?;
            if !(0.0..=1.0).contains(&prob) || !prob.is_finite() {
                return Err(format!(
                    "datos.aumentar \"flip\": la probabilidad debe estar entre 0 y 1 (se obtuvo {})",
                    prob
                ));
            }
            let seed = if rest.len() == 2 {
                Some(expect_int(&rest[1], "la semilla")?)
            } else {
                None
            };
            let mut rng = AugRng::new(seed);
            let mut x_data: Vec<f64> = Vec::with_capacity(x.numel());
            for row in x.data().chunks(per_row_x.max(1)) {
                let mut flipped: Vec<f64> = row.to_vec();
                flipped.reverse();
                let use_flipped = rng.uniform() < prob;
                x_data.extend_from_slice(if use_flipped { &flipped } else { row });
            }
            Ok(Value::Model(vec![
                ("x".to_string(), Value::Tensor(with_rows(x, rows, x_data)?)),
                ("y".to_string(), Value::Tensor(y.clone())),
                ("filas".to_string(), Value::Number(rows as i64)),
            ]))
        }
        "mixup" => {
            if rest.is_empty() || rest.len() > 3 {
                return Err("datos.aumentar \"mixup\" espera (alfa[, n, semilla])".to_string());
            }
            let alfa = expect_f64(&rest[0], "datos.aumentar: alfa")?;
            if !alfa.is_finite() || alfa < 0.0 {
                return Err(format!(
                    "datos.aumentar \"mixup\": alfa debe ser finito y mayor o igual que cero (se obtuvo {})",
                    alfa
                ));
            }
            let n = if rest.len() >= 2 {
                expect_count(&rest[1], "datos.aumentar: n")?
            } else {
                rows
            };
            let seed = if rest.len() == 3 {
                Some(expect_int(&rest[2], "la semilla")?)
            } else {
                None
            };
            let total = rows
                .checked_add(n)
                .ok_or_else(|| "datos.aumentar: demasiadas mezclas (desborde)".to_string())?;
            check_shape_limit("datos.aumentar", &[total, per_row_x.max(1)])?;
            check_shape_limit("datos.aumentar", &[total, per_row_y.max(1)])?;
            let mut rng = AugRng::new(seed);
            let mut x_data: Vec<f64> = Vec::with_capacity(total * per_row_x);
            let mut y_data: Vec<f64> = Vec::with_capacity(total * per_row_y);
            x_data.extend_from_slice(x.data());
            y_data.extend_from_slice(y.data());
            for _ in 0..n {
                let i = (rng.next_u64() % rows as u64) as usize;
                let mut j = i;
                if rows > 1 {
                    j = (rng.next_u64() % (rows - 1) as u64) as usize;
                    if j >= i {
                        j += 1;
                    }
                }
                let lambda = rng.beta_symmetric(alfa);
                let xi = &x.data()[i * per_row_x..(i + 1) * per_row_x];
                let xj = &x.data()[j * per_row_x..(j + 1) * per_row_x];
                for k in 0..per_row_x {
                    x_data.push(lambda * xi[k] + (1.0 - lambda) * xj[k]);
                }
                let yi = &y.data()[i * per_row_y..(i + 1) * per_row_y];
                let yj = &y.data()[j * per_row_y..(j + 1) * per_row_y];
                for k in 0..per_row_y {
                    y_data.push(lambda * yi[k] + (1.0 - lambda) * yj[k]);
                }
            }
            Ok(Value::Model(vec![
                ("x".to_string(), Value::Tensor(with_rows(x, total, x_data)?)),
                ("y".to_string(), Value::Tensor(with_rows(y, total, y_data)?)),
                ("filas".to_string(), Value::Number(total as i64)),
            ]))
        }
        other => Err(format!(
            "datos.aumentar: modo desconocido \"{}\". Modos: \"ruido\", \"flip\", \"mixup\"",
            other
        )),
    }
}

fn normalizar(x: &Tensor) -> Result<Value, String> {
    if x.ndim() == 0 {
        return Err("datos.normalizar espera un tensor con filas".to_string());
    }
    let per_row = row_numel(x);
    let rows = x.shape()[0];
    if rows == 0 {
        return Err("datos.normalizar espera un tensor con al menos una fila".to_string());
    }
    if per_row == 0 {
        return Err("datos.normalizar: las filas de x no pueden estar vacías".to_string());
    }
    let mut media = vec![0.0; per_row];
    for row_data in x.data().chunks(per_row) {
        for (mean_value, &value) in media.iter_mut().zip(row_data.iter()) {
            *mean_value += value;
        }
    }
    for value in media.iter_mut() {
        *value /= rows as f64;
    }
    let mut desviacion = vec![0.0; per_row];
    for row_data in x.data().chunks(per_row) {
        for ((dev_value, &value), &mean_value) in
            desviacion.iter_mut().zip(row_data.iter()).zip(media.iter())
        {
            let diff = value - mean_value;
            *dev_value += diff * diff;
        }
    }
    for value in desviacion.iter_mut() {
        *value = (*value / rows as f64).sqrt();
        if *value == 0.0 {
            *value = 1.0;
        }
    }
    let data: Vec<f64> = x
        .data()
        .iter()
        .enumerate()
        .map(|(i, v)| (v - media[i % per_row]) / desviacion[i % per_row])
        .collect();
    Ok(Value::Model(vec![
        (
            "x".to_string(),
            Value::Tensor(Tensor::new(data, x.shape().to_vec())?),
        ),
        (
            "media".to_string(),
            Value::Tensor(Tensor::new(media, vec![per_row])?),
        ),
        (
            "desviacion".to_string(),
            Value::Tensor(Tensor::new(desviacion, vec![per_row])?),
        ),
    ]))
}
