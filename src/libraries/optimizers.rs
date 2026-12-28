//! Librería `optimizers`: hacer que un modelo entrene y pese mejor.
//!
//! `collect optimizers` registra proxies livianos; nada corre hasta
//! llamar una función. La librería se apoya en lo que ya existe
//! (`adam(...)`, `opt.step()`, `.to(f32)`, `save_params(...)`) y suma
//! las piezas que faltaban para optimizar pesos y tamaño:
//!
//! | Bloque | Funciones |
//! |---|---|
//! | Pesos que entrenan mejor | `ema_crear` (promedio móvil exponencial), `ema_update`, `ema_apply`, `ema_restore`, `dropout`, `guardia`/`actualizar`/`parar`/`restaurar_mejor` |
//! | Pesos que ocupan menos | `prune` (poda por umbral), `poda_porcentual` (el X% más chico), `a_f32` (bajar a precisión simple), `cuantizar` / `desquantizar` (int8 simétrico por tensor o por canal/fila) |
//! | Optimizadores del intérprete | `adam`/`adamw`/`rmsprop`/`sgd`/`lion` como objetos (`step`, `zero_grad`, `set_lr`, `lr`, `guardar_estado`, `cargar_estado` para reanudar); recorte `clip_grad` (norma) y `clip_grad_value` (por valor) |
//! | Medir antes de tocar | `count_params`, `resumen`, `tamano_bytes` |
//!
//! Nombres en inglés con alias en español (`podar`, `contar_parametros`,
//! `cuantizar`, `desquantizar`, `resumen`, `tamano`). Los alias de
//! `collect` son `optimizadores` y `optimizar`.
//!
//! Notas honestas:
//! - La poda pone a cero los pesos con `|w| <= umbral` (muta las
//!   variables; sobre un tensor suelto devuelve una copia podada).
//! - El estado EMA vive en un registro compartido por `id` (igual que
//!   el `optimizer` de `adam(...)`): `ema_update` acumula el promedio,
//!   `ema_apply` copia el promedio a los pesos, `ema_restore` vuelve
//!   a los pesos de cuando se creó.
//! - `cuantizar` guarda la rejilla int8 (escala + códigos) dentro del
//!   `Model` devuelto: es el formato listo para empaquetar en archivo
//!   mañana sin cambiar la API. `desquantizar` reconstruye el tensor.
//! - `tamano_bytes` estima bytes de datos puros (n × tamaño por valor);
//!   un archivo real suma encabezados o el JSON de `save_params`.

use crate::tensor::{DType, Tensor};
use crate::value::{Value, VarHandle};

const MEMBERS: &str = "prune/podar, poda_porcentual, ema_crear/crear_ema, ema_update/actualizar_ema, ema_apply/aplicar_ema, ema_restore/restaurar_ema, dropout, guardia, actualizar, parar, restaurar_mejor, cuantizar, desquantizar, guardar_int8, cargar_int8, a_f32, count_params/contar_parametros, resumen, tamano_bytes/tamano";

// ---------------------------------------------------------------------------
// Bindings y resolución (proxy lazy)
// ---------------------------------------------------------------------------

pub fn bindings() -> Vec<(String, Value)> {
    vec![(
        "optimizers".to_string(),
        Value::Library("optimizers".to_string()),
    )]
}

pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    let id = match member {
        "prune" | "podar" => "optimizers.prune",
        "poda_porcentual" | "prune_percent" | "podar_porcentaje" => "optimizers.poda_porcentual",
        "ema_crear" | "crear_ema" | "ema_create" | "create_ema" => "optimizers.ema_crear",
        "ema_update" | "actualizar_ema" | "update_ema" => "optimizers.ema_update",
        "ema_apply" | "aplicar_ema" | "apply_ema" => "optimizers.ema_apply",
        "ema_restore" | "restaurar_ema" | "restore_ema" => "optimizers.ema_restore",
        "dropout" | "abandonar" => "optimizers.dropout",
        "guardia" | "guard" => "optimizers.guardia",
        "actualizar" | "update" => "optimizers.actualizar",
        "parar" | "should_stop" => "optimizers.parar",
        "restaurar_mejor" | "restore_best" => "optimizers.restaurar_mejor",
        "cuantizar" | "quantize" | "quantizar_int8" => "optimizers.cuantizar",
        "desquantizar" | "dequantize" | "descuantizar" => "optimizers.desquantizar",
        "guardar_int8" | "save_int8" => "optimizers.guardar_int8",
        "cargar_int8" | "load_int8" => "optimizers.cargar_int8",
        "a_f32" | "to_f32" => "optimizers.a_f32",
        "count_params" | "contar_parametros" | "num_params" => "optimizers.count_params",
        "resumen" | "summary" => "optimizers.resumen",
        "tamano_bytes" | "tamano" | "size_bytes" | "bytes" => "optimizers.tamano_bytes",
        _ => {
            return Err(format!(
                "La librería '{}' no tiene '{}'. Disponibles en 'optimizers': {}",
                path, member, MEMBERS
            ));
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

fn value_to_f64(value: &Value, what: &str) -> Result<f64, String> {
    let number = match value {
        Value::Number(number) => *number as f64,
        Value::Decimal(decimal) => *decimal,
        other => {
            return Err(format!(
                "{} debe ser un número, pero se obtuvo {}",
                what,
                other.type_name()
            ));
        }
    };
    if !number.is_finite() {
        return Err(format!(
            "{} debe ser un número finito, pero se obtuvo {}",
            what, number
        ));
    }
    Ok(number)
}

fn num(number: f64) -> Value {
    Value::Decimal(number)
}

fn model(fields: Vec<(&str, Value)>) -> Value {
    Value::Model(
        fields
            .into_iter()
            .map(|(name, value)| (name.to_string(), value))
            .collect(),
    )
}

fn model_field<'a>(fields: &'a [(String, Value)], key: &str) -> Option<&'a Value> {
    fields
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
}

/// Juntar las variables `var(...)` de un valor (suelta o lista anidada),
/// sin repetir la misma variable.
fn collect_var_handles(value: &Value, out: &mut Vec<VarHandle>) {
    match value {
        Value::Var(handle) => {
            if !out
                .iter()
                .any(|h: &VarHandle| h.borrow().id == handle.borrow().id)
            {
                out.push(handle.clone());
            }
        }
        Value::List(items) => {
            for item in items {
                collect_var_handles(item, out);
            }
        }
        _ => {}
    }
}

fn collect_tensors_as_values(value: &Value, out: &mut Vec<Tensor>) -> Result<(), String> {
    match value {
        Value::Tensor(tensor) => out.push(tensor.clone()),
        Value::Var(handle) => out.push(handle.borrow().data.clone()),
        Value::List(items) => {
            for item in items {
                collect_tensors_as_values(item, out)?;
            }
        }
        Value::Number(_) | Value::Decimal(_) => {
            let v = value_to_f64(value, "optimizers")?;
            out.push(Tensor::scalar(v));
        }
        other => {
            return Err(format!(
                "optimizers espera parámetros (tensor, variable o lista de ellos), pero se obtuvo {}",
                other.type_name()
            ));
        }
    }
    Ok(())
}

/// Todos los valores numéricos de params (aplanado, en orden).
fn flat_values(value: &Value, what: &str) -> Result<Vec<f64>, String> {
    let mut tensors: Vec<Tensor> = Vec::new();
    collect_tensors_as_values(value, &mut tensors)
        .map_err(|_| format!("{}: se esperaban parámetros numéricos", what))?;
    let mut out: Vec<f64> = Vec::new();
    for tensor in tensors {
        out.extend_from_slice(tensor.data());
    }
    Ok(out)
}

fn count_flat(value: &Value) -> Result<usize, String> {
    Ok(flat_values(value, "optimizers.count_params")?.len())
}

fn bytes_for(n: usize, bytes_per: usize) -> usize {
    n.saturating_mul(bytes_per)
}

// El estado EMA vive en el intérprete (`ema_states`, junto al
// `AdamState` de `adam(...)`): `VarHandle` es `Rc` y no puede ir en un
// registro global `Sync`. Las llamadas `optimizers.ema_*` se despachan
// ahí en `call_value`; acá solo queda el error por si alguien llama el
// id directo sin pasar por el intérprete.

// ---------------------------------------------------------------------------
// Funciones de módulo
// ---------------------------------------------------------------------------

pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    match id {
        "optimizers.count_params" => {
            expect_arity(id, args, 1)?;
            let n = count_flat(&args[0])?;
            Ok(Value::Number(n as i64))
        }
        "optimizers.resumen" => {
            expect_arity(id, args, 1)?;
            let values = flat_values(&args[0], id)?;
            if values.is_empty() {
                return Err("optimizers.resumen: no hay parámetros".to_string());
            }
            let n = values.len();
            let ceros = values.iter().filter(|v| **v == 0.0).count();
            let min = values.iter().copied().fold(f64::INFINITY, f64::min);
            let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let media = values.iter().sum::<f64>() / n as f64;
            Ok(model(vec![
                ("n_params", Value::Number(n as i64)),
                ("ceros", Value::Number(ceros as i64)),
                ("fraccion_ceros", num(ceros as f64 / n as f64)),
                ("min", num(min)),
                ("max", num(max)),
                ("media", num(media)),
                ("bytes_f64", Value::Number(bytes_for(n, 8) as i64)),
                ("bytes_f32", Value::Number(bytes_for(n, 4) as i64)),
                ("bytes_f16", Value::Number(bytes_for(n, 2) as i64)),
                ("bytes_int8", Value::Number(bytes_for(n, 1) as i64)),
            ]))
        }
        "optimizers.tamano_bytes" => {
            if args.is_empty() || args.len() > 2 {
                return Err(format!(
                    "'{}' espera 1 o 2 argumentos (params[, formato]), pero recibió {}",
                    id,
                    args.len()
                ));
            }
            let n = count_flat(&args[0])?;
            if args.len() == 2 {
                let fmt = match &args[1] {
                    Value::Str(text) => text.as_str(),
                    other => {
                        return Err(format!(
                            "optimizers.tamano_bytes: el formato debe ser un stringt \"f64\"/\"f32\"/\"f16\"/\"int8\", pero se obtuvo {}",
                            other.type_name()
                        ));
                    }
                };
                let per = match fmt {
                    "f64" | "float64" | "double" => 8,
                    "f32" | "float32" | "float" => 4,
                    "f16" | "float16" | "half" => 2,
                    "int8" | "i8" | "uint8" => 1,
                    _ => {
                        return Err(format!(
                            "optimizers.tamano_bytes: formato desconocido '{}' (usá f64, f32, f16 o int8)",
                            fmt
                        ));
                    }
                };
                return Ok(Value::Number(bytes_for(n, per) as i64));
            }
            Ok(model(vec![
                ("n_params", Value::Number(n as i64)),
                ("f64", Value::Number(bytes_for(n, 8) as i64)),
                ("f32", Value::Number(bytes_for(n, 4) as i64)),
                ("f16", Value::Number(bytes_for(n, 2) as i64)),
                ("int8", Value::Number(bytes_for(n, 1) as i64)),
            ]))
        }
        "optimizers.prune" => {
            expect_arity(id, args, 2)?;
            let umbral = value_to_f64(&args[1], "optimizers.prune: el umbral")?;
            if umbral < 0.0 {
                return Err(
                    "optimizers.prune: el umbral debe ser mayor o igual que cero".to_string(),
                );
            }
            prune_value(&args[0], umbral)
        }
        "optimizers.a_f32" => {
            expect_arity(id, args, 1)?;
            a_f32_value(&args[0])
        }
        "optimizers.cuantizar" => {
            if args.is_empty() || args.len() > 2 {
                return Err(format!(
                    "'{}' espera 1 o 2 argumentos (tensor[, modo]), pero recibió {}",
                    id,
                    args.len()
                ));
            }
            let canal = match args.get(1) {
                None => false,
                Some(Value::Str(m)) if matches!(m.as_str(), "canal" | "channel" | "por_canal" | "filas") => {
                    true
                }
                Some(Value::Str(m)) if m == "tensor" => false,
                Some(other) => {
                    return Err(format!(
                        "optimizers.cuantizar: el modo debe ser \"canal\" o \"tensor\", pero se obtuvo {}",
                        other.type_name()
                    ))
                }
            };
            cuantizar_value(&args[0], canal)
        }
        "optimizers.poda_porcentual" => {
            expect_arity(id, args, 2)?;
            let fraccion =
                value_to_f64(&args[1], "optimizers.poda_porcentual: la fracción")?;
            if !(0.0..=1.0).contains(&fraccion) {
                return Err(format!(
                    "optimizers.poda_porcentual: la fracción debe estar entre 0 y 1 (se obtuvo {})",
                    fraccion
                ));
            }
            let values = flat_values(&args[0], id)?;
            if values.is_empty() {
                return Err("optimizers.poda_porcentual: no hay parámetros".to_string());
            }
            let mut abs: Vec<f64> = values.iter().map(|v| v.abs()).collect();
            abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let k = (fraccion * abs.len() as f64).ceil() as usize;
            let umbral = if k == 0 { -1.0 } else { abs[k - 1] };
            prune_value(&args[0], umbral)
        }
        "optimizers.desquantizar" => {
            if args.is_empty() || args.len() > 2 {
                return Err(format!(
                    "'{}' espera 1 o 2 argumentos (empaquetado[, forma]), pero recibió {}",
                    id,
                    args.len()
                ));
            }
            desquantizar_value(&args[0], args.get(1))
        }
        "optimizers.ema_crear"
        | "optimizers.ema_update"
        | "optimizers.ema_apply"
        | "optimizers.ema_restore" => Err(format!(
            "{} debe llamarse desde un programa TensorLang (el estado EMA vive en el intérprete)",
            id
        )),
        "optimizers.guardia"
        | "optimizers.actualizar"
        | "optimizers.parar"
        | "optimizers.restaurar_mejor" => Err(format!(
            "{} debe llamarse desde un programa TensorLang (el estado de la guardia vive en el intérprete)",
            id
        )),
        "optimizers.dropout" => Err(
            "optimizers.dropout debe llamarse desde un programa TensorLang (necesita el autograd)"
                .to_string(),
        ),
        "optimizers.guardar_int8" | "optimizers.cargar_int8" => Err(format!(
            "{} debe llamarse desde un programa TensorLang (muta las variables, igual que save_params)",
            id
        )),
        _ => Err(format!(
            "Función de la librería 'optimizers' no encontrada: '{}'",
            id
        )),
    }
}

fn prune_value(value: &Value, umbral: f64) -> Result<Value, String> {
    match value {
        Value::Var(_) | Value::List(_) => {
            // Si hay tensores sueltos en la lista, se devuelve copia
            // transformada; si todo son vars, se mutan y va el conteo.
            let mut handles: Vec<VarHandle> = Vec::new();
            collect_var_handles(value, &mut handles);
            let mut has_plain_tensor = false;
            fn scan(v: &Value, has: &mut bool) {
                match v {
                    Value::Tensor(_) => *has = true,
                    Value::List(items) => {
                        for item in items {
                            scan(item, has);
                        }
                    }
                    _ => {}
                }
            }
            scan(value, &mut has_plain_tensor);
            if has_plain_tensor {
                return prune_transform(value, umbral);
            }
            if handles.is_empty() {
                return Err(
                    "optimizers.prune espera una variable var(...), un tensor o una lista de ellos"
                        .to_string(),
                );
            }
            let mut total: usize = 0;
            let mut podados: usize = 0;
            for handle in &handles {
                let mut borrowed = handle.borrow_mut();
                total += borrowed.data.numel();
                borrowed.data.apply_in_place(|v| {
                    if v.abs() <= umbral {
                        podados += 1;
                        0.0
                    } else {
                        v
                    }
                });
            }
            Ok(model(vec![
                ("podados", Value::Number(podados as i64)),
                ("total", Value::Number(total as i64)),
                ("fraccion_podada", num(if total == 0 { 0.0 } else { podados as f64 / total as f64 })),
            ]))
        }
        Value::Tensor(tensor) => Ok(Value::Tensor(pruned_tensor(tensor, umbral))),
        other => Err(format!(
            "optimizers.prune espera una variable var(...), un tensor o una lista de ellos, pero se obtuvo {}",
            other.type_name()
        )),
    }
}

fn prune_transform(value: &Value, umbral: f64) -> Result<Value, String> {
    match value {
        Value::Var(handle) => {
            handle
                .borrow_mut()
                .data
                .apply_in_place(|v| if v.abs() <= umbral { 0.0 } else { v });
            Ok(value.clone())
        }
        Value::Tensor(tensor) => Ok(Value::Tensor(pruned_tensor(tensor, umbral))),
        Value::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(prune_transform(item, umbral)?);
            }
            Ok(Value::List(out))
        }
        other => Err(format!(
            "optimizers.prune: elemento no numérico ({})",
            other.type_name()
        )),
    }
}

fn pruned_tensor(tensor: &Tensor, umbral: f64) -> Tensor {
    tensor.map(|v| if v.abs() <= umbral { 0.0 } else { v })
}

fn a_f32_value(value: &Value) -> Result<Value, String> {
    match value {
        Value::Var(handle) => {
            let mut borrowed = handle.borrow_mut();
            borrowed.data = borrowed.data.to_dtype_device(DType::F32, borrowed.data.device());
            Ok(value.clone())
        }
        Value::Tensor(tensor) => Ok(Value::Tensor(
            tensor.to_dtype_device(DType::F32, tensor.device()),
        )),
        Value::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(a_f32_value(item)?);
            }
            Ok(Value::List(out))
        }
        other => Err(format!(
            "optimizers.a_f32 espera una variable var(...), un tensor o una lista de ellos, pero se obtuvo {}",
            other.type_name()
        )),
    }
}

/// Rejilla int8 simétrica de un tensor: (escala, códigos i8, error_max).
fn quantize_tensor(tensor: &Tensor) -> Result<(f64, Vec<i8>, f64), String> {
    let data = tensor.data();
    if data.is_empty() {
        return Err("tensor vacío".to_string());
    }
    if data.iter().any(|v| !v.is_finite()) {
        return Err("tensor con valores no finitos".to_string());
    }
    let max_abs = data.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
    let mut codes: Vec<i8> = Vec::with_capacity(data.len());
    let mut error_max = 0.0f64;
    for &v in data {
        let code = (v / scale).round().clamp(-127.0, 127.0) as i8;
        let approx = code as f64 * scale;
        error_max = error_max.max((v - approx).abs());
        codes.push(code);
    }
    Ok((scale, codes, error_max))
}

fn cuantizar_value(value: &Value, canal: bool) -> Result<Value, String> {
    let tensor = match value {
        Value::Tensor(tensor) => tensor.clone(),
        Value::Var(handle) => handle.borrow().data.clone(),
        other => {
            return Err(format!(
                "optimizers.cuantizar espera un tensor o una variable var(...), pero se obtuvo {}",
                other.type_name()
            ));
        }
    };
    let data = tensor.data();
    if data.is_empty() {
        return Err("optimizers.cuantizar: el tensor está vacío".to_string());
    }
    if data.iter().any(|v| !v.is_finite()) {
        return Err("optimizers.cuantizar: el tensor tiene valores no finitos".to_string());
    }
    let min = data.iter().copied().fold(f64::INFINITY, f64::min);
    let max = data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if canal {
        if tensor.ndim() != 2 {
            return Err(
                "optimizers.cuantizar: el modo canal requiere un tensor 2D (matriz)".to_string(),
            );
        }
        let shape = tensor.shape().to_vec();
        let (rows, cols) = (shape[0], shape[1]);
        let mut escalas: Vec<Value> = Vec::with_capacity(rows);
        let mut codes: Vec<i8> = Vec::with_capacity(data.len());
        let mut error_max = 0.0f64;
        for r in 0..rows {
            let row = &data[r * cols..(r + 1) * cols];
            let max_abs = row.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            escalas.push(num(scale));
            for &v in row {
                let code = (v / scale).round().clamp(-127.0, 127.0) as i8;
                error_max = error_max.max((v - code as f64 * scale).abs());
                codes.push(code);
            }
        }
        let q: Vec<Value> = codes.iter().map(|&c| Value::Number(c as i64)).collect();
        let forma: Vec<Value> = shape.iter().map(|&d| Value::Number(d as i64)).collect();
        return Ok(model(vec![
            ("kind", Value::Str("int8".to_string())),
            ("modo", Value::Str("canal".to_string())),
            ("forma", Value::List(forma)),
            ("filas", Value::Number(rows as i64)),
            ("columnas", Value::Number(cols as i64)),
            ("escalas", Value::List(escalas)),
            ("zp", Value::Number(0)),
            ("min", num(min)),
            ("max", num(max)),
            ("error_max", num(error_max)),
            ("q", Value::List(q)),
        ]));
    }
    let (scale, codes, error_max) =
        quantize_tensor(&tensor).map_err(|e| format!("optimizers.cuantizar: {}", e))?;
    let q: Vec<Value> = codes.iter().map(|&c| Value::Number(c as i64)).collect();
    Ok(model(vec![
        ("kind", Value::Str("int8".to_string())),
        ("n", Value::Number(data.len() as i64)),
        ("scale", num(scale)),
        ("zp", Value::Number(0)),
        ("min", num(min)),
        ("max", num(max)),
        ("error_max", num(error_max)),
        ("q", Value::List(q)),
    ]))
}

fn desquantizar_value(packed: &Value, shape_arg: Option<&Value>) -> Result<Value, String> {
    let fields = match packed {
        Value::Model(fields) => fields,
        other => {
            return Err(format!(
                "optimizers.desquantizar espera el Model de cuantizar, pero se obtuvo {}",
                other.type_name()
            ));
        }
    };
    let codes = match model_field(fields, "q") {
        Some(Value::List(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(value_to_f64(
                    item,
                    "optimizers.desquantizar: los códigos q",
                )?);
            }
            out
        }
        _ => {
            return Err("optimizers.desquantizar: falta la lista de códigos 'q'".to_string());
        }
    };
    let parse_shape = |arg: Option<&Value>| -> Result<Vec<usize>, String> {
        match arg {
            Some(Value::List(items)) => {
                let mut dims = Vec::with_capacity(items.len());
                for item in items {
                    let d = value_to_f64(item, "optimizers.desquantizar: la forma")?;
                    if d < 0.0 || d.fract() != 0.0 {
                        return Err(format!(
                            "optimizers.desquantizar: dimensiones inválidas en la forma (se obtuvo {})",
                            d
                        ));
                    }
                    dims.push(d as usize);
                }
                Ok(dims)
            }
            Some(Value::Tensor(tensor)) if tensor.ndim() == 1 => {
                Ok(tensor.data().iter().map(|v| *v as usize).collect())
            }
            Some(other) => Err(format!(
                "optimizers.desquantizar: la forma debe ser una lista de números, pero se obtuvo {}",
                other.type_name()
            )),
            None => Ok(vec![codes.len()]),
        }
    };
    let modo_canal = matches!(
        model_field(fields, "modo"),
        Some(Value::Str(m)) if m == "canal"
    );
    if modo_canal {
        let escalas: Vec<f64> = match model_field(fields, "escalas") {
            Some(Value::List(items)) => items
                .iter()
                .map(|item| value_to_f64(item, "optimizers.desquantizar: las escalas"))
                .collect::<Result<Vec<f64>, String>>()?,
            _ => {
                return Err(
                    "optimizers.desquantizar: falta la lista de escalas (modo canal)".to_string(),
                )
            }
        };
        let columnas_f = value_to_f64(
            model_field(fields, "columnas").ok_or_else(|| {
                "optimizers.desquantizar: falta 'columnas' (modo canal)".to_string()
            })?,
            "optimizers.desquantizar: columnas",
        )?;
        if columnas_f <= 0.0 || columnas_f.fract() != 0.0 {
            return Err("optimizers.desquantizar: columnas inválidas".to_string());
        }
        let columnas = columnas_f as usize;
        let shape = if shape_arg.is_some() {
            parse_shape(shape_arg)?
        } else {
            vec![escalas.len(), columnas]
        };
        let expected: usize = shape.iter().product();
        if shape.len() != 2 || shape[1] != columnas || expected != codes.len() {
            return Err(format!(
                "optimizers.desquantizar: la forma {} no coincide con {} códigos por canal",
                crate::tensor::format_shape(&shape),
                codes.len()
            ));
        }
        let data: Vec<f64> = codes
            .iter()
            .enumerate()
            .map(|(i, code)| code * escalas[i / columnas])
            .collect();
        let tensor =
            Tensor::new(data, shape).map_err(|e| format!("optimizers.desquantizar: {}", e))?;
        return Ok(Value::Tensor(tensor));
    }
    let scale = value_to_f64(
        model_field(fields, "scale").ok_or_else(|| {
            "optimizers.desquantizar: falta 'scale' en el empaquetado".to_string()
        })?,
        "optimizers.desquantizar: la escala",
    )?;
    let zp = match model_field(fields, "zp") {
        Some(value) => value_to_f64(value, "optimizers.desquantizar: zp")?,
        None => 0.0,
    };
    let shape = parse_shape(shape_arg)?;
    let expected: usize = shape.iter().product();
    if expected != codes.len() {
        return Err(format!(
            "optimizers.desquantizar: la forma {} tiene {} valores pero hay {} códigos",
            crate::tensor::format_shape(&shape),
            expected,
            codes.len()
        ));
    }
    let data: Vec<f64> = codes.iter().map(|code| (code - zp) * scale).collect();
    let tensor = Tensor::new(data, shape).map_err(|e| format!("optimizers.desquantizar: {}", e))?;
    Ok(Value::Tensor(tensor))
}

// ---------------------------------------------------------------------------
// Archivo int8 `.tli`: 1 byte por peso + escala por tensor
// ---------------------------------------------------------------------------
//
// Formato (little-endian, sin dependencias):
//   magic "TLINT8\0\1" (8 bytes)
//   u32: cantidad de tensores
//   por tensor:
//     u64: numel
//     u32: ndim
//     ndim x u64: forma
//     f64: escala
//     i64: zp (0, simétrico)
//     numel x i8: códigos
//
// Lo usan `guardar_int8`/`cargar_int8` del intérprete (mutan handles,
// igual que `save_params`/`load_params`); acá queda solo la rejilla y
// el parseo defensivo (cortes, formas imposibles y basura dan error).

pub const INT8_MAGIC: &[u8; 8] = b"TLINT8\x00\x01";

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_f64(out: &mut Vec<u8>, v: f64) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Serializa una lista de tensores ya cuantizados a `.tli`.
pub fn encode_int8_file(tensors: &[Tensor]) -> Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(INT8_MAGIC);
    push_u32(&mut out, tensors.len() as u32);
    for tensor in tensors {
        let (scale, codes, _) =
            quantize_tensor(tensor).map_err(|e| format!("guardar_int8: {}", e))?;
        push_u64(&mut out, tensor.numel() as u64);
        push_u32(&mut out, tensor.ndim() as u32);
        for &dim in tensor.shape() {
            push_u64(&mut out, dim as u64);
        }
        push_f64(&mut out, scale);
        push_i64(&mut out, 0);
        out.extend(codes.iter().map(|&c| c as u8));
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
    fn i64(&mut self) -> Result<i64, String> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([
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

/// Parsea un `.tli` ya leído a tensores reconstruidos (f64).
pub fn decode_int8_file(bytes: &[u8]) -> Result<Vec<Tensor>, String> {
    const MAX_TENSORS: u32 = 1_000_000;
    const MAX_DIM: u64 = 10_000_000;
    let mut cur = Cursor { bytes, pos: 0 };
    let magic = cur.take(8).map_err(|e| format!("cargar_int8: {}", e))?;
    if magic != INT8_MAGIC {
        return Err(
            "cargar_int8: no es un archivo .tli de TensorLang (magic inválido)".to_string(),
        );
    }
    let count = cur.u32().map_err(|e| format!("cargar_int8: {}", e))?;
    if count > MAX_TENSORS {
        return Err(format!(
            "cargar_int8: cantidad de tensores imposible ({})",
            count
        ));
    }
    let mut tensors: Vec<Tensor> = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let numel = cur.u64().map_err(|e| format!("cargar_int8: {}", e))?;
        let ndim = cur.u32().map_err(|e| format!("cargar_int8: {}", e))?;
        if ndim > 16 {
            return Err(format!(
                "cargar_int8: tensor con demasiadas dimensiones ({})",
                ndim
            ));
        }
        let mut shape: Vec<usize> = Vec::with_capacity(ndim as usize);
        let mut product: u128 = 1;
        for _ in 0..ndim {
            let dim = cur.u64().map_err(|e| format!("cargar_int8: {}", e))?;
            if dim > MAX_DIM {
                return Err(format!("cargar_int8: dimensión imposible ({})", dim));
            }
            product = product.saturating_mul(dim as u128);
            shape.push(dim as usize);
        }
        if product != numel as u128 {
            return Err(format!(
                "cargar_int8: la forma {} no da {} valores",
                crate::tensor::format_shape(&shape),
                numel
            ));
        }
        if numel as usize > crate::tensor::MAX_TENSOR_ELEMENTS {
            return Err(format!(
                "cargar_int8: tensor demasiado grande ({} elementos, máximo {})",
                numel,
                crate::tensor::MAX_TENSOR_ELEMENTS
            ));
        }
        let scale = cur.f64().map_err(|e| format!("cargar_int8: {}", e))?;
        if !scale.is_finite() || scale <= 0.0 {
            return Err(format!("cargar_int8: escala inválida ({})", scale));
        }
        let zp = cur.i64().map_err(|e| format!("cargar_int8: {}", e))?;
        let raw = cur
            .take(numel as usize)
            .map_err(|e| format!("cargar_int8: {}", e))?;
        let data: Vec<f64> = raw
            .iter()
            .map(|&b| ((b as i8 as i64 - zp) as f64) * scale)
            .collect();
        let tensor = Tensor::new(data, shape).map_err(|e| format!("cargar_int8: {}", e))?;
        tensors.push(tensor);
    }
    if cur.pos != bytes.len() {
        return Err(format!(
            "cargar_int8: sobran {} bytes al final del archivo",
            bytes.len() - cur.pos
        ));
    }
    Ok(tensors)
}

// ---------------------------------------------------------------------------
// Tests unitarios
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    fn native_fn(value: &Value) -> &str {
        match value {
            Value::NativeFn(id) => id,
            other => panic!("se esperaba una función nativa, se obtuvo {:?}", other),
        }
    }

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    fn make_var(data: Vec<f64>, shape: Vec<usize>) -> VarHandle {
        Rc::new(RefCell::new(crate::value::VarState {
            id: crate::value::next_var_id(),
            data: Tensor::new(data, shape).unwrap(),
            grad: None,
            op: crate::value::VarOp::Leaf,
            parents: Vec::new(),
        }))
    }

    fn get<'a>(fields: &'a [(String, Value)], key: &str) -> &'a Value {
        model_field(fields, key).unwrap_or_else(|| panic!("falta el campo {}", key))
    }

    #[test]
    fn bindings_y_resolve() {
        let bindings = bindings();
        assert_eq!(bindings.len(), 1);
        assert_eq!(bindings[0].0, "optimizers");
        assert_eq!(bindings[0].1, Value::Library("optimizers".to_string()));
        assert_eq!(
            native_fn(&resolve_member("optimizers", "prune").unwrap()),
            "optimizers.prune"
        );
        assert_eq!(
            native_fn(&resolve_member("optimizers", "podar").unwrap()),
            "optimizers.prune"
        );
        assert_eq!(
            native_fn(&resolve_member("optimizadores", "cuantizar").unwrap()),
            "optimizers.cuantizar"
        );
        assert!(resolve_member("optimizers", "noexiste").is_err());
    }

    #[test]
    fn int8_archivo_roundtrip_y_corrupcion() {
        let tensors = vec![
            Tensor::new(vec![0.0, 1.27, -2.54, 0.635], vec![2, 2]).unwrap(),
            Tensor::new(vec![3.0], vec![1]).unwrap(),
        ];
        let bytes = encode_int8_file(&tensors).unwrap();
        // 8 magic + 4 count + por tensor (8 numel + 4 ndim + 8*ndim +
        // 8 scale + 8 zp + numel): t1 = 8+4+16+8+8+4 = 48; t2 = 8+4+8+8+8+1 = 37
        assert_eq!(bytes.len(), 8 + 4 + 48 + 37);
        let back = decode_int8_file(&bytes).unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].shape(), &[2, 2]);
        assert!(approx(back[0].data()[2], -2.54));
        assert!(approx(back[1].data()[0], 3.0));

        // Corrupciones: magic, truncado, escala y bytes de más.
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert!(decode_int8_file(&bad).unwrap_err().contains("magic"));
        assert!(decode_int8_file(&bytes[..bytes.len() - 1]).is_err());
        assert!(decode_int8_file(&[]).is_err());
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(decode_int8_file(&extra).unwrap_err().contains("sobran"));
    }

    #[test]
    fn prune_muta_vars_y_devuelve_conteo() {
        let w = make_var(vec![0.001, 2.0, -0.0005, 0.0], vec![4]);
        let params = Value::List(vec![Value::Var(w.clone())]);
        match call("optimizers.prune", &[params, num(0.01)]).unwrap() {
            Value::Model(fields) => {
                assert_eq!(get(&fields, "podados"), &Value::Number(3));
                assert_eq!(get(&fields, "total"), &Value::Number(4));
                assert!(approx(
                    value_to_f64(get(&fields, "fraccion_podada"), "t").unwrap(),
                    0.75
                ));
            }
            other => panic!("se esperaba Model, se obtuvo {}", other.type_name()),
        }
        let data = w.borrow().data.data().to_vec();
        assert_eq!(data, vec![0.0, 2.0, 0.0, 0.0]);
        // Tensor suelto: devuelve copia podada sin mutar el original.
        let t = Value::Tensor(Tensor::new(vec![0.001, 5.0], vec![2]).unwrap());
        match call("optimizers.prune", &[t, num(0.01)]).unwrap() {
            Value::Tensor(out) => assert_eq!(out.data(), &[0.0, 5.0]),
            other => panic!("se esperaba Tensor, se obtuvo {}", other.type_name()),
        }
        assert!(call("optimizers.prune", &[num(1.0), num(0.1)]).is_err());
        assert!(call("optimizers.prune", &[Value::Str("x".to_string()), num(0.1)]).is_err());
    }

    #[test]
    fn cuantizar_desquantizar_roundtrip() {
        let t = Value::Tensor(Tensor::new(vec![0.0, 1.27, -2.54, 0.635], vec![2, 2]).unwrap());
        let packed = call("optimizers.cuantizar", &[t]).unwrap();
        let fields = match &packed {
            Value::Model(fields) => fields.clone(),
            other => panic!("se esperaba Model, se obtuvo {}", other.type_name()),
        };
        assert_eq!(get(&fields, "n"), &Value::Number(4));
        assert!(approx(
            value_to_f64(get(&fields, "scale"), "t").unwrap(),
            0.02
        ));
        // 1.27/0.02 = 63.5 -> 64 (1.28) y 0.635/0.02 = 31.75 -> 32
        // (0.64): el mayor desvío de la rejilla es 0.01.
        assert!(approx(
            value_to_f64(get(&fields, "error_max"), "t").unwrap(),
            0.01
        ));
        let shape = Value::List(vec![Value::Number(2), Value::Number(2)]);
        match call("optimizers.desquantizar", &[packed, shape]).unwrap() {
            Value::Tensor(out) => {
                assert_eq!(out.shape(), &[2, 2]);
                // 1.27 cae entre 63 y 64 de la rejilla: va a 64 -> 1.28.
                assert!(approx(out.data()[1], 1.28));
                assert!(approx(out.data()[2], -2.54));
            }
            other => panic!("se esperaba Tensor, se obtuvo {}", other.type_name()),
        }
        // Sin forma: [n] plano.
        let packed2 = call(
            "optimizers.cuantizar",
            &[Value::Tensor(Tensor::new(vec![1.0], vec![1]).unwrap())],
        )
        .unwrap();
        match call("optimizers.desquantizar", &[packed2]).unwrap() {
            Value::Tensor(out) => assert_eq!(out.shape(), &[1]),
            other => panic!("se esperaba Tensor, se obtuvo {}", other.type_name()),
        }
        assert!(call("optimizers.cuantizar", &[num(1.0)]).is_err());
    }

    // El EMA (crear/update/apply/restore) vive en el intérprete
    // (`ema_states`): se verifica end-to-end en `tests/optimizers.rs`
    // (`ema_aplica_y_restaura`), no acá.

    #[test]
    fn resumen_tamano_y_conteo() {
        let params = Value::List(vec![
            Value::Tensor(Tensor::new(vec![0.0, 2.0], vec![2]).unwrap()),
            Value::Tensor(Tensor::new(vec![-1.0], vec![1]).unwrap()),
        ]);
        assert_eq!(
            call("optimizers.count_params", std::slice::from_ref(&params)).unwrap(),
            Value::Number(3)
        );
        match call("optimizers.resumen", std::slice::from_ref(&params)).unwrap() {
            Value::Model(fields) => {
                assert_eq!(get(&fields, "bytes_f64"), &Value::Number(24));
                assert_eq!(get(&fields, "bytes_int8"), &Value::Number(3));
                assert_eq!(get(&fields, "ceros"), &Value::Number(1));
                assert!(approx(
                    value_to_f64(get(&fields, "media"), "t").unwrap(),
                    1.0 / 3.0
                ));
            }
            other => panic!("se esperaba Model, se obtuvo {}", other.type_name()),
        }
        assert_eq!(
            call(
                "optimizers.tamano_bytes",
                &[params.clone(), Value::Str("f32".to_string())]
            )
            .unwrap(),
            Value::Number(12)
        );
        assert!(call(
            "optimizers.tamano_bytes",
            &[params, Value::Str("f128".to_string())]
        )
        .is_err());
    }

    #[test]
    fn a_f32_baja_precision() {
        let w = make_var(vec![1.0 / 3.0], vec![1]);
        let params = Value::List(vec![Value::Var(w.clone())]);
        call("optimizers.a_f32", &[params]).unwrap();
        assert_eq!(w.borrow().data.dtype(), DType::F32);
        let expected = (1.0f64 / 3.0) as f32 as f64;
        assert!(approx(w.borrow().data.data()[0], expected));
    }

    #[test]
    fn set_de_variables_sin_repetir_cuenta_una_vez() {
        // La misma variable dos veces en la lista cuenta una sola vez
        // para mutaciones (prune/ema), igual que en num_params de metrics.
        let w = make_var(vec![0.001, 3.0], vec![2]);
        let params = Value::List(vec![Value::Var(w.clone()), Value::Var(w.clone())]);
        let mut handles: Vec<VarHandle> = Vec::new();
        collect_var_handles(&params, &mut handles);
        assert_eq!(handles.len(), 1);
    }
}
