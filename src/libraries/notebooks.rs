use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::tensor::{format_shape, Tensor};
use crate::value::Value;

/// Librería `notebooks`: lee notas `.note` de MathNote y las ejecuta.
///
///   collect notebooks
///   let nb = notebooks.file(ruta, "read")   // Model con title/formula/strokes/result/procedure
///   let resultado = run.math(nb)            // Model con result/procedure/numeric/engine/formula
///   let guardar_resultado = resultado.result
///
/// `run.math` manda la fórmula de la nota al engine Python de MathNote
/// (SymPy/NumPy/JAX) y nunca devuelve un resultado inventado: si el
/// engine no está, falla con error claro.
///
/// Además del JSON `TENSORLANG-NOTE` de siempre (`"write"`/`"append"`),
/// se lee el formato plano dividido (`.note` solo con la fórmula y
/// `.resh` hermano solo con el resultado) y se escribe con los modos
/// `"write_split"`, `"write_note"` y `"write_resh"`.
pub fn bindings() -> Vec<(String, Value)> {
    vec![
        (
            "notebooks".to_string(),
            Value::Library("notebooks".to_string()),
        ),
        (
            "run".to_string(),
            Value::Library("notebooks.run".to_string()),
        ),
    ]
}

pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    match (path, member) {
        ("notebooks", "file") => Ok(Value::NativeFn("notebooks.file".to_string())),
        ("notebooks", "eval") => Ok(Value::NativeFn("notebooks.eval".to_string())),
        ("notebooks", "count") => Ok(Value::NativeFn("notebooks.count".to_string())),
        ("notebooks", "cell") => Ok(Value::NativeFn("notebooks.cell".to_string())),
        ("notebooks", "run") => Ok(Value::Library("notebooks.run".to_string())),
        ("notebooks", "run_math") => Ok(Value::NativeFn("notebooks.run_math".to_string())),
        ("notebooks.run", "math") => Ok(Value::NativeFn("notebooks.run.math".to_string())),
        ("notebooks.run", "run_math") => {
            Ok(Value::NativeFn("notebooks.run_math".to_string()))
        }
        _ => Err(format!(
            "La librería '{}' no tiene '{}'. En 'notebooks': file, eval, count, cell, run.math; en 'run': math",
            path, member
        )),
    }
}

pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    match id {
        "notebooks.file" => call_file(args),
        "notebooks.eval" => {
            if args.len() != 1 {
                return Err(format!(
                    "notebooks.eval espera 1 argumento (la fórmula), pero recibió {}",
                    args.len()
                ));
            }
            let formula = expect_string(&args[0], "La fórmula de notebooks.eval")?;
            let notebook = Value::Model(vec![
                ("title".to_string(), Value::Str(String::new())),
                ("formula".to_string(), Value::Str(formula)),
            ]);
            run_math_on_notebook(&notebook)
        }
        "notebooks.count" => {
            if args.len() != 1 {
                return Err(format!(
                    "notebooks.count espera 1 argumento (la ruta), pero recibió {}",
                    args.len()
                ));
            }
            let path = expect_string(&args[0], "La ruta de notebooks.count")?;
            let document = read_note_document(&path)?;
            Ok(Value::Number(document.cells.len() as i64))
        }
        "notebooks.cell" => {
            if args.len() != 2 {
                return Err(format!(
                    "notebooks.cell espera 2 argumentos (ruta, indice), pero recibió {}",
                    args.len()
                ));
            }
            let path = expect_string(&args[0], "La ruta de notebooks.cell")?;
            let raw_index = match &args[1] {
                Value::Number(number) => *number,
                Value::Decimal(number)
                    if number.is_finite() && number.fract() == 0.0 =>
                {
                    *number as i64
                }
                other => {
                    return Err(format!(
                        "notebooks.cell: el índice debe ser un número entero, pero se obtuvo {}",
                        other.type_name()
                    ))
                }
            };
            let document = read_note_document(&path)?;
            let total = document.cells.len() as i64;
            if total == 0 {
                return Err(format!("La nota '{}' no tiene celdas", path));
            }
            let normalized = if raw_index < 0 {
                raw_index + total
            } else {
                raw_index
            };
            if normalized < 0 || normalized >= total {
                return Err(format!(
                    "notebooks.cell: índice {} fuera de rango (la nota tiene {} celda(s): 0..{})",
                    raw_index,
                    total,
                    total - 1
                ));
            }
            let index = normalized as usize;
            let cell = &document.cells[index];
            let mut fields = vec![
                ("title".to_string(), Value::Str(document.title.clone())),
                ("created".to_string(), Value::Str(document.created.clone())),
                ("indice".to_string(), Value::Number(index as i64)),
                ("total".to_string(), Value::Number(total)),
            ];
            fields.extend(cell_model_fields(cell)?);
            Ok(Value::Model(fields))
        }
        "notebooks.run.math" | "notebooks.run_math" => {
            if args.len() != 1 {
                return Err(format!(
                    "run.math espera 1 argumento (la nota), pero recibió {}",
                    args.len()
                ));
            }
            run_math_on_notebook(&args[0])
        }
        _ => Err(format!(
            "Función de librería no encontrada: '{}'. Disponibles: notebooks.file, notebooks.eval, notebooks.count, notebooks.cell, run.math",
            id
        )),
    }
}

fn expect_string(value: &Value, what: &str) -> Result<String, String> {
    match value {
        Value::Str(text) => Ok(text.clone()),
        other => Err(format!(
            "{} debe ser un stringt, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

fn model_field<'a>(value: &'a Value, name: &str) -> Option<&'a str> {
    if let Value::Model(fields) = value {
        for (key, field_value) in fields {
            if key == name {
                if let Value::Str(text) = field_value {
                    return Some(text);
                }
            }
        }
    }
    None
}

fn model_field_value<'a>(value: &'a Value, name: &str) -> Option<&'a Value> {
    if let Value::Model(fields) = value {
        for (key, field_value) in fields {
            if key == name {
                return Some(field_value);
            }
        }
    }
    None
}

pub(crate) fn format_json_number(value: f64) -> String {
    if !value.is_finite() {
        // JSON no admite NaN/inf: se escribe null (al releerlo falla la
        // validación de result_tensor en vez de corromper el archivo).
        return "null".to_string();
    }
    if value.fract() == 0.0 && value.abs() <= 9.0e15 {
        format!("{}", value as i64)
    } else {
        format!("{}", value)
    }
}

pub(crate) fn tensor_to_json(tensor: &Tensor) -> String {
    fn write_value(out: &mut String, data: &[f64], shape: &[usize], offset: usize) {
        if shape.is_empty() {
            out.push_str(&format_json_number(data[offset]));
            return;
        }
        out.push('[');
        if shape.len() == 1 {
            for i in 0..shape[0] {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format_json_number(data[offset + i]));
            }
        } else {
            let stride: usize = shape[1..].iter().product();
            for i in 0..shape[0] {
                if i > 0 {
                    out.push_str(", ");
                }
                write_value(out, data, &shape[1..], offset + i * stride);
            }
        }
        out.push(']');
    }
    let mut out = String::new();
    write_value(&mut out, tensor.data(), tensor.shape(), 0);
    out
}

pub(crate) enum JsonVal {
    Num(f64),
    Arr(Vec<JsonVal>),
}

const MAX_JSON_DEPTH: usize = 128;

pub(crate) fn parse_json_value(chars: &[char], pos: &mut usize) -> Option<JsonVal> {
    parse_json_value_depth(chars, pos, 0)
}

fn parse_json_value_depth(chars: &[char], pos: &mut usize, depth: usize) -> Option<JsonVal> {
    while *pos < chars.len() && chars[*pos].is_whitespace() {
        *pos += 1;
    }
    if *pos >= chars.len() {
        return None;
    }
    if chars[*pos] == '[' {
        if depth >= MAX_JSON_DEPTH {
            return None;
        }
        *pos += 1;
        let mut items = Vec::new();
        loop {
            while *pos < chars.len() && chars[*pos].is_whitespace() {
                *pos += 1;
            }
            if *pos < chars.len() && chars[*pos] == ']' {
                *pos += 1;
                return Some(JsonVal::Arr(items));
            }
            let item = parse_json_value_depth(chars, pos, depth + 1)?;
            items.push(item);
            while *pos < chars.len() && chars[*pos].is_whitespace() {
                *pos += 1;
            }
            if *pos < chars.len() && chars[*pos] == ',' {
                *pos += 1;
            } else if *pos < chars.len() && chars[*pos] == ']' {
                *pos += 1;
                return Some(JsonVal::Arr(items));
            } else {
                return None;
            }
        }
    }
    let start = *pos;
    while *pos < chars.len()
        && (chars[*pos].is_ascii_digit() || matches!(chars[*pos], '-' | '+' | '.' | 'e' | 'E'))
    {
        *pos += 1;
    }
    if *pos == start {
        return None;
    }
    let text: String = chars[start..*pos].iter().collect();
    text.parse::<f64>().ok().map(JsonVal::Num)
}

pub(crate) fn json_val_to_tensor(value: &JsonVal) -> Result<Tensor, String> {
    match value {
        JsonVal::Num(number) => Tensor::new(vec![*number], Vec::new()),
        JsonVal::Arr(items) => {
            if items.is_empty() {
                return Tensor::new(Vec::new(), vec![0]);
            }
            if items.iter().all(|item| matches!(item, JsonVal::Num(_))) {
                let data = items
                    .iter()
                    .map(|item| match item {
                        JsonVal::Num(number) => *number,
                        JsonVal::Arr(_) => 0.0,
                    })
                    .collect();
                return Tensor::new(data, vec![items.len()]);
            }
            if items.iter().all(|item| matches!(item, JsonVal::Arr(_))) {
                let mut sub_shape: Option<Vec<usize>> = None;
                let mut data = Vec::new();
                for item in items {
                    let tensor = json_val_to_tensor(item)?;
                    match &sub_shape {
                        None => sub_shape = Some(tensor.shape().to_vec()),
                        Some(prev) if prev.as_slice() != tensor.shape() => {
                            return Err(format!(
                                "result_tensor irregular: formas {} y {}",
                                format_shape(prev),
                                format_shape(tensor.shape())
                            ));
                        }
                        _ => {}
                    }
                    data.extend(tensor.data().iter().copied());
                }
                let mut shape = vec![items.len()];
                shape.extend(sub_shape.unwrap_or_default());
                return Tensor::new(data, shape);
            }
            Err("result_tensor mezcla números y arreglos".to_string())
        }
    }
}

fn tensor_and_number(value: &Value) -> (Value, Value) {
    match value {
        Value::Tensor(tensor) => {
            let number = if tensor.numel() == 1 {
                Value::Decimal(tensor.data()[0])
            } else {
                Value::Nil
            };
            (Value::Tensor(tensor.clone()), number)
        }
        Value::Number(n) => (
            Value::Tensor(Tensor::scalar(*n as f64)),
            Value::Decimal(*n as f64),
        ),
        Value::Decimal(d) => (Value::Tensor(Tensor::scalar(*d)), Value::Decimal(*d)),
        _ => (Value::Nil, Value::Nil),
    }
}

/// Fórmulas tensoriales de AFT (literales con `[` o matmul con `@`) se
/// evalúan acá mismo; el resto va al engine Python de MathNote.
fn try_aft_tensor_eval(formula: &str) -> Option<Value> {
    let trimmed = formula.trim();
    if !(trimmed.starts_with('[') || trimmed.contains('@')) {
        return None;
    }
    let text = format!("{}\n<end>\n", formula);
    match crate::interpreter::eval_expression_text(&text) {
        Ok(value @ (Value::Tensor(_) | Value::Number(_) | Value::Decimal(_))) => Some(value),
        _ => None,
    }
}

/* -------- Notas .note: JSON mínimo con celdas múltiples -------- */

#[derive(Clone, Debug)]
pub(crate) enum NoteJson {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<NoteJson>),
    Obj(Vec<(String, NoteJson)>),
}

pub(crate) fn parse_note_json(text: &str) -> Result<NoteJson, String> {
    let chars: Vec<char> = text.chars().collect();
    let mut pos = 0usize;
    skip_note_ws(&chars, &mut pos);
    let value = parse_note_json_value(&chars, &mut pos)?;
    skip_note_ws(&chars, &mut pos);
    if pos != chars.len() {
        return Err("JSON de nota inválido: sobran caracteres al final".to_string());
    }
    Ok(value)
}

fn skip_note_ws(chars: &[char], pos: &mut usize) {
    while *pos < chars.len() && chars[*pos].is_whitespace() {
        *pos += 1;
    }
}

fn parse_note_json_value(chars: &[char], pos: &mut usize) -> Result<NoteJson, String> {
    parse_note_json_value_depth(chars, pos, 0)
}

fn parse_note_json_value_depth(
    chars: &[char],
    pos: &mut usize,
    depth: usize,
) -> Result<NoteJson, String> {
    skip_note_ws(chars, pos);
    let Some(&ch) = chars.get(*pos) else {
        return Err("JSON de nota inválido: fin inesperado".to_string());
    };
    if matches!(ch, '{' | '[') && depth >= MAX_JSON_DEPTH {
        return Err(format!(
            "JSON de nota inválido: anidamiento demasiado profundo (máximo {})",
            MAX_JSON_DEPTH
        ));
    }
    match ch {
        '{' => {
            *pos += 1;
            let mut fields = Vec::new();
            skip_note_ws(chars, pos);
            if chars.get(*pos) == Some(&'}') {
                *pos += 1;
                return Ok(NoteJson::Obj(fields));
            }
            loop {
                skip_note_ws(chars, pos);
                if chars.get(*pos) != Some(&'"') {
                    return Err("JSON de nota inválido: se esperaba un nombre de campo".to_string());
                }
                let (key, used) = parse_json_string_chars(&chars[*pos..])
                    .ok_or_else(|| "JSON de nota inválido: texto mal escapado".to_string())?;
                *pos += used;
                skip_note_ws(chars, pos);
                if chars.get(*pos) != Some(&':') {
                    return Err("JSON de nota inválido: falta ':'".to_string());
                }
                *pos += 1;
                let value = parse_note_json_value_depth(chars, pos, depth + 1)?;
                fields.push((key, value));
                skip_note_ws(chars, pos);
                match chars.get(*pos) {
                    Some(',') => *pos += 1,
                    Some('}') => {
                        *pos += 1;
                        return Ok(NoteJson::Obj(fields));
                    }
                    _ => return Err("JSON de nota inválido: se esperaba ',' o '}'".to_string()),
                }
            }
        }
        '[' => {
            *pos += 1;
            let mut items = Vec::new();
            skip_note_ws(chars, pos);
            if chars.get(*pos) == Some(&']') {
                *pos += 1;
                return Ok(NoteJson::Arr(items));
            }
            loop {
                let value = parse_note_json_value_depth(chars, pos, depth + 1)?;
                items.push(value);
                skip_note_ws(chars, pos);
                match chars.get(*pos) {
                    Some(',') => *pos += 1,
                    Some(']') => {
                        *pos += 1;
                        return Ok(NoteJson::Arr(items));
                    }
                    _ => return Err("JSON de nota inválido: se esperaba ',' o ']'".to_string()),
                }
            }
        }
        '"' => {
            let (value, used) = parse_json_string_chars(&chars[*pos..])
                .ok_or_else(|| "JSON de nota inválido: texto mal escapado".to_string())?;
            *pos += used;
            Ok(NoteJson::Str(value))
        }
        't' => {
            if chars[*pos..].starts_with(&['t', 'r', 'u', 'e']) {
                *pos += 4;
                Ok(NoteJson::Bool(true))
            } else {
                Err("JSON de nota inválido: valor booleano mal formado".to_string())
            }
        }
        'f' => {
            if chars[*pos..].starts_with(&['f', 'a', 'l', 's', 'e']) {
                *pos += 5;
                Ok(NoteJson::Bool(false))
            } else {
                Err("JSON de nota inválido: valor booleano mal formado".to_string())
            }
        }
        'n' => {
            if chars[*pos..].starts_with(&['n', 'u', 'l', 'l']) {
                *pos += 4;
                Ok(NoteJson::Null)
            } else {
                Err("JSON de nota inválido: valor nulo mal formado".to_string())
            }
        }
        '-' | '0'..='9' => {
            let start = *pos;
            while *pos < chars.len()
                && (chars[*pos].is_ascii_digit()
                    || matches!(chars[*pos], '-' | '+' | '.' | 'e' | 'E'))
            {
                *pos += 1;
            }
            let number_text: String = chars[start..*pos].iter().collect();
            number_text
                .parse::<f64>()
                .ok()
                .filter(|value| value.is_finite())
                .map(NoteJson::Num)
                .ok_or_else(|| format!("JSON de nota inválido: número '{}'", number_text))
        }
        other => Err(format!(
            "JSON de nota inválido: carácter inesperado '{}'",
            other
        )),
    }
}

pub(crate) fn note_json_to_string(node: &NoteJson) -> String {
    match node {
        NoteJson::Null => "null".to_string(),
        NoteJson::Bool(flag) => flag.to_string(),
        NoteJson::Num(number) => format_json_number(*number),
        NoteJson::Str(text) => format!("\"{}\"", json_escape(text)),
        NoteJson::Arr(items) => format!(
            "[{}]",
            items
                .iter()
                .map(note_json_to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        NoteJson::Obj(fields) => format!(
            "{{{}}}",
            fields
                .iter()
                .map(|(key, value)| format!(
                    "\"{}\": {}",
                    json_escape(key),
                    note_json_to_string(value)
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn note_obj_get<'a>(node: &'a NoteJson, key: &str) -> Option<&'a NoteJson> {
    match node {
        NoteJson::Obj(fields) => fields
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value),
        _ => None,
    }
}

fn note_field_str(node: &NoteJson, key: &str) -> String {
    match note_obj_get(node, key) {
        Some(NoteJson::Str(text)) => text.clone(),
        Some(NoteJson::Num(number)) => format_json_number(*number),
        _ => String::new(),
    }
}

fn note_json_int(node: &NoteJson) -> Option<i64> {
    match node {
        NoteJson::Num(number)
            if number.is_finite()
                && number.fract() == 0.0
                && *number >= i64::MIN as f64
                && *number <= i64::MAX as f64 =>
        {
            Some(*number as i64)
        }
        _ => None,
    }
}

#[derive(Clone)]
struct NoteCell {
    formula: String,
    strokes: String,
    result: String,
    procedure: String,
    numeric: String,
    engine: String,
    result_tensor_json: Option<String>,
}

/// Texto de un campo de celda que en MathNote puede venir como string
/// (formato real de la GUI) o, en archivos escritos a mano siguiendo
/// su README viejo, como arreglo: los elementos de texto se unen con
/// `\n` y el resto se serializa como JSON en vez de perderse en "".
fn note_field_text(node: &NoteJson, key: &str) -> String {
    match note_obj_get(node, key) {
        Some(NoteJson::Str(text)) => text.clone(),
        Some(NoteJson::Num(number)) => format_json_number(*number),
        Some(NoteJson::Arr(items)) => items
            .iter()
            .map(|item| match item {
                NoteJson::Str(text) => text.clone(),
                NoteJson::Num(number) => format_json_number(*number),
                other => note_json_to_string(other),
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Some(other) => note_json_to_string(other),
        None => String::new(),
    }
}

/// Los trazos en la GUI de MathNote son un string con el JSON del
/// lienzo (`[[x,y],...]`). Si un archivo los trae como arreglo/objeto
/// JSON de verdad, se conserva serializado tal cual.
fn note_strokes_text(node: &NoteJson) -> String {
    match note_obj_get(node, "strokes") {
        Some(NoteJson::Str(text)) => text.clone(),
        Some(other) => note_json_to_string(other),
        None => String::new(),
    }
}

/// El procedimiento puede ser un string (formato de la GUI y de esta
/// librería, ya numerado por líneas) o un arreglo de pasos como el
/// que devuelve el engine: en ese caso se numera igual que en
/// `run.math`, salvo pasos que ya traigan su número.
fn note_procedure_text(node: &NoteJson) -> String {
    match note_obj_get(node, "procedure") {
        Some(NoteJson::Str(text)) => text.clone(),
        Some(NoteJson::Arr(items)) => items
            .iter()
            .enumerate()
            .map(|(index, item)| {
                let step = match item {
                    NoteJson::Str(text) => text.clone(),
                    NoteJson::Num(number) => format_json_number(*number),
                    other => note_json_to_string(other),
                };
                let already_numbered = {
                    let digits: String =
                        step.chars().take_while(|ch| ch.is_ascii_digit()).collect();
                    !digits.is_empty() && step[digits.len()..].starts_with(". ")
                };
                if already_numbered {
                    step
                } else {
                    format!("{}. {}", index + 1, step)
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Some(NoteJson::Num(number)) => format_json_number(*number),
        Some(other) => note_json_to_string(other),
        None => String::new(),
    }
}

/// Las notas guardadas por versiones viejas de la GUI de MathNote
/// volcaban toda la salida formateada en `result` y dejaban
/// `procedure` vacío:
///
/// ```text
/// Resultado: <result>
/// Procedimiento:
/// 1. ...
/// Numerico: <numeric>
/// Motor: <engine>
/// ```
///
/// o bien `Error: <error>` + procedimiento. Si una celda trae esa
/// forma, se separa en los campos estructurados equivalentes.
fn split_legacy_mathnote_output(cell: &mut NoteCell) {
    if !cell.procedure.is_empty() {
        return;
    }
    let text = cell.result.clone();
    let first_prefix = text
        .strip_prefix("Resultado:")
        .or_else(|| text.strip_prefix("Error:"));
    let Some(first) = first_prefix else {
        return;
    };
    #[derive(PartialEq)]
    enum Section {
        Result,
        Procedure,
        Numeric,
        Engine,
    }
    let mut section = Section::Result;
    let mut saw_marker = false;
    let first_line = first.lines().next().unwrap_or("");
    let mut result_lines: Vec<String> = vec![first_line.trim_start().to_string()];
    let mut procedure_lines: Vec<String> = Vec::new();
    let mut numeric_lines: Vec<String> = Vec::new();
    let mut engine_lines: Vec<String> = Vec::new();
    for line in text.lines().skip(1) {
        if line == "Procedimiento:" {
            section = Section::Procedure;
            saw_marker = true;
        } else if let Some(value) = line.strip_prefix("Numerico:") {
            section = Section::Numeric;
            saw_marker = true;
            numeric_lines.push(value.trim_start().to_string());
        } else if let Some(value) = line.strip_prefix("Motor:") {
            section = Section::Engine;
            saw_marker = true;
            engine_lines.push(value.trim_start().to_string());
        } else {
            match section {
                Section::Result => result_lines.push(line.to_string()),
                Section::Procedure => procedure_lines.push(line.to_string()),
                Section::Numeric => numeric_lines.push(line.to_string()),
                Section::Engine => engine_lines.push(line.to_string()),
            }
        }
    }
    if !saw_marker {
        return;
    }
    cell.result = result_lines.join("\n").trim_end().to_string();
    cell.procedure = procedure_lines.join("\n").trim_end().to_string();
    cell.numeric = numeric_lines.join("\n").trim().to_string();
    cell.engine = engine_lines.join("\n").trim().to_string();
}

#[derive(Clone)]
struct NoteDocument {
    title: String,
    created: String,
    cells: Vec<NoteCell>,
}

fn parse_note_cell(node: &NoteJson) -> Result<NoteCell, String> {
    if !matches!(node, NoteJson::Obj(_)) {
        return Err("JSON de nota inválido: cada celda debe ser un objeto".to_string());
    }
    let result_tensor_json = match note_obj_get(node, "result_tensor") {
        Some(NoteJson::Null) | None => None,
        Some(value) => Some(note_json_to_string(value)),
    };
    let mut cell = NoteCell {
        formula: note_field_text(node, "formula"),
        strokes: note_strokes_text(node),
        result: note_field_text(node, "result"),
        procedure: note_procedure_text(node),
        numeric: note_field_text(node, "numeric"),
        engine: note_field_text(node, "engine"),
        result_tensor_json,
    };
    split_legacy_mathnote_output(&mut cell);
    Ok(cell)
}

/// Ruta del `.resh` hermano de una nota: misma ruta con la extensión
/// cambiada (`prueba.note` -> `prueba.resh`).
fn resh_path_for(path: &str) -> std::path::PathBuf {
    Path::new(path).with_extension("resh")
}

fn parse_note_document(text: &str) -> Result<NoteDocument, String> {
    // Formato plano dividido: un `.note` que no empieza con `{` es
    // solo la fórmula en texto (y su resultado, si existe, va en el
    // `.resh` hermano, que se lee en `read_note_document`).
    if !text.trim_start().starts_with('{') {
        return Ok(NoteDocument {
            title: String::new(),
            created: String::new(),
            cells: vec![NoteCell {
                formula: text.trim_end().to_string(),
                strokes: String::new(),
                result: String::new(),
                procedure: String::new(),
                numeric: String::new(),
                engine: String::new(),
                result_tensor_json: None,
            }],
        });
    }
    let root = parse_note_json(text)
        .map_err(|_| "El archivo no es una nota .note válida (JSON inválido)".to_string())?;
    if !matches!(root, NoteJson::Obj(_)) {
        return Err(
            "El archivo no es una nota .note válida (se esperaba un objeto JSON)".to_string(),
        );
    }
    let format = match note_obj_get(&root, "format") {
        Some(NoteJson::Str(text)) => text.as_str(),
        _ => "",
    };
    // La GUI de MathNote escribe TENSORLANG-NOTE; "mathnote" es el
    // nombre que documentó su README viejo y puede aparecer en
    // archivos escritos a mano. Se aceptan los dos al leer; al
    // escribir siempre sale TENSORLANG-NOTE (lo que espera la GUI).
    if format != "TENSORLANG-NOTE" && format != "mathnote" {
        return Err(
            "El archivo no es una nota .note válida (format debe ser TENSORLANG-NOTE o mathnote)"
                .to_string(),
        );
    }
    if let Some(version_node) = note_obj_get(&root, "version") {
        match note_json_int(version_node) {
            Some(1) => {}
            Some(version) => {
                return Err(format!(
                    "Versión de nota no compatible: se esperaba 1 y se encontró {}",
                    version
                ));
            }
            None => {
                return Err(
                    "El archivo no es una nota .note válida ('version' debe ser el número entero 1)"
                        .to_string(),
                );
            }
        }
    }
    let title = note_field_str(&root, "title");
    let created = note_field_str(&root, "created");
    let mut cells = Vec::new();
    match note_obj_get(&root, "cells") {
        Some(NoteJson::Arr(items)) => {
            for item in items {
                cells.push(parse_note_cell(item)?);
            }
        }
        Some(_) => {
            return Err(
                "El archivo no es una nota .note válida ('cells' debe ser una lista)".to_string(),
            )
        }
        None => cells.push(parse_note_cell(&root)?),
    }
    Ok(NoteDocument {
        title,
        created,
        cells,
    })
}

fn note_json_to_json_val(node: &NoteJson) -> Result<JsonVal, String> {
    match node {
        NoteJson::Num(number) => Ok(JsonVal::Num(*number)),
        NoteJson::Arr(items) => {
            let mut values = Vec::with_capacity(items.len());
            for item in items {
                values.push(note_json_to_json_val(item)?);
            }
            Ok(JsonVal::Arr(values))
        }
        _ => Err("result_tensor debe ser numérico".to_string()),
    }
}

fn cell_result_tensor(cell: &NoteCell) -> Result<Value, String> {
    let Some(json) = &cell.result_tensor_json else {
        return Ok(Value::Nil);
    };
    let node = parse_note_json(json)?;
    let value = note_json_to_json_val(&node)?;
    Ok(Value::Tensor(json_val_to_tensor(&value)?))
}

fn cell_model_fields(cell: &NoteCell) -> Result<Vec<(String, Value)>, String> {
    Ok(vec![
        ("formula".to_string(), Value::Str(cell.formula.clone())),
        ("strokes".to_string(), Value::Str(cell.strokes.clone())),
        ("result".to_string(), Value::Str(cell.result.clone())),
        ("procedure".to_string(), Value::Str(cell.procedure.clone())),
        ("numeric".to_string(), Value::Str(cell.numeric.clone())),
        ("engine".to_string(), Value::Str(cell.engine.clone())),
        ("result_tensor".to_string(), cell_result_tensor(cell)?),
    ])
}

fn document_to_value(document: &NoteDocument) -> Result<Value, String> {
    let first = document.cells.first();
    let first_field = |key: &str| -> String {
        match (first, key) {
            (Some(cell), "formula") => cell.formula.clone(),
            (Some(cell), "strokes") => cell.strokes.clone(),
            (Some(cell), "result") => cell.result.clone(),
            (Some(cell), "procedure") => cell.procedure.clone(),
            (Some(cell), "numeric") => cell.numeric.clone(),
            (Some(cell), "engine") => cell.engine.clone(),
            _ => String::new(),
        }
    };
    let result_tensor = match first {
        Some(cell) => cell_result_tensor(cell)?,
        None => Value::Nil,
    };
    let mut celdas = Vec::with_capacity(document.cells.len());
    for cell in &document.cells {
        celdas.push(Value::Model(cell_model_fields(cell)?));
    }
    Ok(Value::Model(vec![
        ("title".to_string(), Value::Str(document.title.clone())),
        ("formula".to_string(), Value::Str(first_field("formula"))),
        ("strokes".to_string(), Value::Str(first_field("strokes"))),
        ("result".to_string(), Value::Str(first_field("result"))),
        (
            "procedure".to_string(),
            Value::Str(first_field("procedure")),
        ),
        ("numeric".to_string(), Value::Str(first_field("numeric"))),
        ("engine".to_string(), Value::Str(first_field("engine"))),
        ("result_tensor".to_string(), result_tensor),
        ("created".to_string(), Value::Str(document.created.clone())),
        ("celdas".to_string(), Value::List(celdas)),
    ]))
}

fn read_note_document(path: &str) -> Result<NoteDocument, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("No se pudo leer la nota '{}': {}", path, e))?;
    let mut document = parse_note_document(&text)?;
    // En el formato plano dividido el resultado vive en el `.resh`
    // hermano; en el JSON viejo no se mira ningún archivo extra.
    if !text.trim_start().starts_with('{') {
        if let Ok(resh_text) = std::fs::read_to_string(resh_path_for(path)) {
            if let Some(cell) = document.cells.first_mut() {
                if cell.result.is_empty() {
                    cell.result = resh_text.trim_end().to_string();
                }
            }
        }
    }
    Ok(document)
}

fn cell_from_model(note: &Value) -> (String, NoteCell) {
    let title = model_field(note, "title").unwrap_or("").to_string();
    let tensor_json = match model_field_value(note, "result_tensor") {
        Some(Value::Tensor(tensor)) => Some(tensor_to_json(tensor)),
        Some(Value::Number(number)) => Some(number.to_string()),
        Some(Value::Decimal(number)) => Some(format_json_number(*number)),
        _ => None,
    };
    (
        title,
        NoteCell {
            formula: model_field(note, "formula").unwrap_or("").to_string(),
            strokes: model_field(note, "strokes").unwrap_or("").to_string(),
            result: model_field(note, "result").unwrap_or("").to_string(),
            procedure: model_field(note, "procedure").unwrap_or("").to_string(),
            numeric: model_field(note, "numeric").unwrap_or("").to_string(),
            engine: model_field(note, "engine").unwrap_or("").to_string(),
            result_tensor_json: tensor_json,
        },
    )
}

fn call_file(args: &[Value]) -> Result<Value, String> {
    if args.is_empty() || args.len() > 3 {
        return Err(
            "notebooks.file espera (ruta, \"read\") o (ruta, \"write\"|\"append\", nota)"
                .to_string(),
        );
    }
    let path = expect_string(&args[0], "La ruta de notebooks.file")?;
    let mode = if args.len() >= 2 {
        expect_string(&args[1], "El modo de notebooks.file")?
    } else {
        "read".to_string()
    };

    match mode.to_ascii_lowercase().as_str() {
        "read" => {
            let document = read_note_document(&path)?;
            document_to_value(&document)
        }
        "write_split" | "split" | "write_note" | "write_resh" => {
            // Formato plano dividido: el `.note` guarda solo la fórmula
            // y el `.resh` hermano solo el resultado plano. Así, guardar
            // `1+1` deja el .note en `1+1` y el .resh en `2`.
            let mode_name = mode.to_ascii_lowercase();
            if args.len() != 3 {
                return Err(format!(
                    "notebooks.file(path, \"{}\", nota) espera 3 argumentos",
                    mode_name
                ));
            }
            let (_title, cell) = cell_from_model(&args[2]);
            let write_note = mode_name != "write_resh";
            let write_resh = mode_name != "write_note";
            write_plain_split(&path, &cell, write_note, write_resh)
        }
        "write" | "append" => {
            let mode_name = mode.to_ascii_lowercase();
            if args.len() != 3 {
                return Err(format!(
                    "notebooks.file(path, \"{}\", nota) espera 3 argumentos",
                    mode_name
                ));
            }
            let (title, cell) = cell_from_model(&args[2]);
            let document = if mode_name == "write" {
                NoteDocument {
                    title,
                    created: iso_now_utc(),
                    cells: vec![cell],
                }
            } else {
                let mut document = match std::fs::read_to_string(&path) {
                    // read_note_document suma el .resh hermano si la
                    // nota existente es plana (sin JSON).
                    Ok(_) => read_note_document(&path)?,
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => NoteDocument {
                        title: title.clone(),
                        created: iso_now_utc(),
                        cells: Vec::new(),
                    },
                    Err(error) => {
                        return Err(format!("No se pudo leer la nota '{}': {}", path, error))
                    }
                };
                if document.title.is_empty() && !title.is_empty() {
                    document.title = title;
                }
                if document.created.is_empty() {
                    document.created = iso_now_utc();
                }
                document.cells.push(cell);
                document
            };
            let json = build_note_json(&document);
            std::fs::write(&path, json)
                .map_err(|e| format!("No se pudo guardar la nota '{}': {}", path, e))?;
            Ok(Value::Bool(true))
        }
        other => Err(format!(
            "Modo no soportado en notebooks.file: '{}' (usá \"read\", \"write\", \"append\", \"write_split\", \"write_note\" o \"write_resh\")",
            other
        )),
    }
}

/// Escribe el formato plano dividido: `.note` con solo la fórmula y
/// `.resh` hermano con solo el resultado plano (sin procedimiento,
/// trazos ni tensor: para eso sigue el JSON de `"write"`).
fn write_plain_split(
    path: &str,
    cell: &NoteCell,
    write_note: bool,
    write_resh: bool,
) -> Result<Value, String> {
    if write_note {
        std::fs::write(path, &cell.formula)
            .map_err(|e| format!("No se pudo guardar la nota '{}': {}", path, e))?;
    }
    if write_resh {
        let resh_path = resh_path_for(path);
        std::fs::write(&resh_path, &cell.result).map_err(|e| {
            format!(
                "No se pudo guardar el resultado '{}': {}",
                resh_path.display(),
                e
            )
        })?;
    }
    Ok(Value::Bool(true))
}

fn build_note_json(document: &NoteDocument) -> String {
    let mut cells_json = String::new();
    for (index, cell) in document.cells.iter().enumerate() {
        if index > 0 {
            cells_json.push_str(",\n");
        }
        let tensor_part = match &cell.result_tensor_json {
            Some(json) => format!(",\n        \"result_tensor\": {}", json),
            None => String::new(),
        };
        // numeric/engine: claves extra que MathNote ignora al leer y
        // que esta librería sí preserva de un modelo de `run.math`.
        let mut extra_part = String::new();
        if !cell.numeric.is_empty() {
            extra_part.push_str(&format!(
                ",\n        \"numeric\": \"{}\"",
                json_escape(&cell.numeric)
            ));
        }
        if !cell.engine.is_empty() {
            extra_part.push_str(&format!(
                ",\n        \"engine\": \"{}\"",
                json_escape(&cell.engine)
            ));
        }
        cells_json.push_str(&format!(
            "    {{\n      \"formula\": \"{}\",\n      \"strokes\": \"{}\",\n      \"result\": \"{}\",\n      \"procedure\": \"{}\"{}{}\n    }}",
            json_escape(&cell.formula),
            json_escape(&cell.strokes),
            json_escape(&cell.result),
            json_escape(&cell.procedure),
            extra_part,
            tensor_part
        ));
    }
    format!(
        "{{\n  \"format\": \"TENSORLANG-NOTE\",\n  \"version\": 1,\n  \"title\": \"{}\",\n  \"created\": \"{}\",\n  \"cells\": [\n{}\n  ]\n}}\n",
        json_escape(&document.title),
        json_escape(&document.created),
        cells_json
    )
}

fn iso_now_utc() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86400);
    let tod = secs.rem_euclid(86400);
    let (hh, mm, ss) = (tod / 3600, (tod % 3600) / 60, tod % 60);
    // Civil desde días (algoritmo de Howard Hinnant).
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z", y, m, d, hh, mm, ss)
}

pub(crate) fn resolve_python() -> String {
    for key in ["MATHNOTE_PYTHON", "AFT_PYTHON"] {
        if let Ok(env_value) = std::env::var(key) {
            let value = env_value.trim();
            if !value.is_empty() {
                return value.to_string();
            }
        }
    }
    #[cfg(windows)]
    {
        let candidates = [
            r"C:\Python314\python.exe",
            r"C:\Python313\python.exe",
            r"C:\Python312\python.exe",
            r"C:\Python311\python.exe",
        ];
        for candidate in candidates {
            if Path::new(candidate).exists() {
                return candidate.to_string();
            }
        }
    }
    #[cfg(windows)]
    let names: &[&str] = &["python.exe"];
    #[cfg(not(windows))]
    let names: &[&str] = &["python3", "python"];
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for name in names {
                let exe = dir.join(name);
                if exe.exists() {
                    return exe.to_string_lossy().to_string();
                }
            }
        }
    }
    if cfg!(windows) {
        "python".to_string()
    } else {
        "python3".to_string()
    }
}

fn resolve_engine() -> String {
    if let Ok(env) = std::env::var("MATHNOTE_ENGINE") {
        if !env.trim().is_empty() {
            return env;
        }
    }
    let candidates = [
        r"E:\mathnote\engine\math_engine.py",
        "engine/math_engine.py",
        "../mathnote/engine/math_engine.py",
        "math_engine.py",
    ];
    for candidate in candidates {
        if std::path::Path::new(candidate).exists() {
            return candidate.to_string();
        }
    }
    // Sin ninguno presente: ruta relativa por defecto (nunca una absoluta
    // de otra maquina). El error posterior dira que falta el engine.
    "engine/math_engine.py".to_string()
}

fn run_math_on_notebook(arg: &Value) -> Result<Value, String> {
    let formula = model_field(arg, "formula")
        .ok_or_else(|| {
            "run.math espera una nota de notebooks.file(...) con campo formula".to_string()
        })?
        .to_string();
    if formula.trim().is_empty() {
        return Err("La nota no tiene fórmula (campo formula vacío)".to_string());
    }

    // Fórmula tensorial de AFT ([...] o @): se evalúa acá y el resultado
    // vuelve como tensor operable, sin pasar por el engine Python.
    if let Some(value) = try_aft_tensor_eval(&formula) {
        let result_text = value.to_string();
        let (result_tensor, result_number) = tensor_and_number(&value);
        return Ok(Value::Model(vec![
            ("result".to_string(), Value::Str(result_text.clone())),
            (
                "procedure".to_string(),
                Value::Str(format!("Evaluado en AFT (tensores): {}", formula)),
            ),
            ("numeric".to_string(), Value::Str(result_text)),
            ("engine".to_string(), Value::Str("AFT tensor".to_string())),
            ("formula".to_string(), Value::Str(formula)),
            ("result_tensor".to_string(), result_tensor),
            ("result_number".to_string(), result_number),
        ]));
    }

    let python = resolve_python();
    let engine = resolve_engine();
    if !std::path::Path::new(&engine).exists() {
        return Err(format!(
            "No se encontró el engine de MathNote ({}). Definí MATHNOTE_ENGINE con la ruta de math_engine.py",
            engine
        ));
    }

    let request = format!("{{\"formula\": \"{}\"}}", json_escape(&formula));
    let mut child = Command::new(&python)
        .arg(&engine)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| {
            format!(
                "No se pudo ejecutar el engine de MathNote con '{}': {}. Definí MATHNOTE_ENGINE",
                python, e
            )
        })?;
    if let Some(mut stdin) = child.stdin.take() {
        if let Err(e) = stdin.write_all(request.as_bytes()) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("No se pudo enviar la fórmula al engine: {}", e));
        }
    }
    let timeout = crate::libraries::processing::timeout_from_env("MATHNOTE_TIMEOUT", 60.0);
    let captured = crate::libraries::processing::capture_child(&mut child, timeout, "run.math")?;
    if captured.timed_out {
        return Err(
            "run.math: el engine de MathNote superó el tiempo límite y se detuvo (ajustá MATHNOTE_TIMEOUT en segundos; 0 lo desactiva)"
                .to_string(),
        );
    }
    let text = String::from_utf8_lossy(&captured.stdout).to_string();

    if let Some(error_text) = extract_json_string(&text, "error") {
        if !error_text.is_empty() {
            return Err(format!("El engine devolvió un error: {}", error_text));
        }
    }
    let result = extract_json_string(&text, "result").unwrap_or_default();
    let steps = extract_json_string_array(&text, "procedure").unwrap_or_default();
    let procedure = steps
        .iter()
        .enumerate()
        .map(|(i, step)| format!("{}. {}", i + 1, step))
        .collect::<Vec<_>>()
        .join("\n");
    let numeric = extract_json_string(&text, "numeric").unwrap_or_default();
    let engine_text = extract_json_string(&text, "engine").unwrap_or_default();

    // Si el resultado del engine es un escalar plano, tambien vuelve
    // como tensor (escalar) y como numero operable en AFT.
    let parsed_number = result
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|number| number.is_finite());
    let (result_tensor, result_number) = match parsed_number {
        Some(number) => (
            Value::Tensor(Tensor::scalar(number)),
            Value::Decimal(number),
        ),
        None => (Value::Nil, Value::Nil),
    };

    Ok(Value::Model(vec![
        ("result".to_string(), Value::Str(result)),
        ("procedure".to_string(), Value::Str(procedure)),
        ("numeric".to_string(), Value::Str(numeric)),
        ("engine".to_string(), Value::Str(engine_text)),
        ("formula".to_string(), Value::Str(formula)),
        ("result_tensor".to_string(), result_tensor),
        ("result_number".to_string(), result_number),
    ]))
}

/* -------- JSON minimo (strings/claves de nuestro propio formato) -------- */

pub(crate) fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

pub(crate) fn find_key_value_start<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let pattern = format!("\"{}\"", key);
    let mut search = text;
    while let Some(idx) = search.find(&pattern) {
        let rest = search[idx + pattern.len()..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            return Some(after_colon.trim_start());
        }
        search = &search[idx + pattern.len()..];
    }
    None
}

pub(crate) fn parse_json_string_chars(chars: &[char]) -> Option<(String, usize)> {
    if chars.first() != Some(&'"') {
        return None;
    }
    let mut out = String::new();
    let mut i = 1usize;
    while i < chars.len() {
        let c = chars[i];
        i += 1;
        match c {
            '"' => return Some((out, i)),
            '\\' => {
                if i >= chars.len() {
                    return None;
                }
                let esc = chars[i];
                i += 1;
                match esc {
                    '"' | '\\' | '/' => out.push(esc),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000C}'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let code = parse_hex4(chars, i)?;
                        i += 4;
                        if (0xD800..0xDC00).contains(&code) {
                            // Posible par surrogado bajo: \uXXXX seguidito.
                            if i + 6 <= chars.len() && chars[i] == '\\' && chars[i + 1] == 'u' {
                                if let Some(low) = parse_hex4(chars, i + 2) {
                                    if (0xDC00..0xE000).contains(&low) {
                                        let combined =
                                            0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                                        out.push(char::from_u32(combined).unwrap_or('\u{FFFD}'));
                                        i += 6;
                                        continue;
                                    }
                                }
                            }
                            out.push('\u{FFFD}');
                        } else {
                            out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                        }
                    }
                    _ => return None,
                }
            }
            _ => out.push(c),
        }
    }
    None
}

fn parse_hex4(chars: &[char], start: usize) -> Option<u32> {
    if start + 4 > chars.len() {
        return None;
    }
    let text: String = chars[start..start + 4].iter().collect();
    u32::from_str_radix(&text, 16).ok()
}

pub(crate) fn extract_json_string(text: &str, key: &str) -> Option<String> {
    let rest = find_key_value_start(text, key)?;
    let chars: Vec<char> = rest.chars().collect();
    parse_json_string_chars(&chars).map(|(value, _)| value)
}

pub(crate) fn extract_json_int(text: &str, key: &str) -> Option<i64> {
    let rest = find_key_value_start(text, key)?;
    let mut end = 0usize;
    for (i, ch) in rest.char_indices() {
        if ch == '-' || ch.is_ascii_digit() {
            end = i + ch.len_utf8();
        } else {
            break;
        }
    }
    if end == 0 {
        return None;
    }
    rest[..end].parse::<i64>().ok()
}

pub(crate) fn extract_json_string_array(text: &str, key: &str) -> Option<Vec<String>> {
    let rest = find_key_value_start(text, key)?;
    let chars: Vec<char> = rest.chars().collect();
    if chars.first() != Some(&'[') {
        return None;
    }
    let mut values = Vec::new();
    let mut i = 1usize;
    loop {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() {
            return None;
        }
        if chars[i] == ']' {
            return Some(values);
        }
        let (value, used) = parse_json_string_chars(&chars[i..])?;
        values.push(value);
        i += used;
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i < chars.len() && chars[i] == ',' {
            i += 1;
        } else if i < chars.len() && chars[i] == ']' {
            return Some(values);
        } else {
            return None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_json_number_no_finitos_es_null() {
        assert_eq!(format_json_number(f64::NAN), "null");
        assert_eq!(format_json_number(f64::INFINITY), "null");
        assert_eq!(format_json_number(f64::NEG_INFINITY), "null");
        assert_eq!(format_json_number(3.0), "3");
        assert_eq!(format_json_number(0.5), "0.5");
    }

    #[test]
    fn parse_json_rechaza_anidamiento_excesivo() {
        let deep = format!("{}0{}", "[".repeat(200), "]".repeat(200));
        let chars: Vec<char> = deep.chars().collect();
        let mut pos = 0usize;
        assert!(parse_json_value(&chars, &mut pos).is_none());
        let error = parse_note_json(&deep).unwrap_err();
        assert!(
            error.contains("anidamiento demasiado profundo"),
            "{}",
            error
        );
    }

    #[test]
    fn parse_json_acepta_anidamiento_hasta_el_limite() {
        let ok = format!(
            "{}0{}",
            "[".repeat(MAX_JSON_DEPTH),
            "]".repeat(MAX_JSON_DEPTH)
        );
        let chars: Vec<char> = ok.chars().collect();
        let mut pos = 0usize;
        assert!(parse_json_value(&chars, &mut pos).is_some());
        assert!(parse_note_json(&ok).is_ok());
        let note = parse_note_json("{\"title\": \"t\", \"cells\": [1, true, null]}").unwrap();
        assert!(note_json_to_string(&note).contains("\"title\""));
    }
}
