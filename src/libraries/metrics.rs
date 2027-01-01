//! Librería `metrics`: métricas de entrenamiento, generación y datos.
//!
//! `collect metrics` registra proxies livianos; nada se ejecuta hasta
//! llamar una función. Todo son funciones puras sobre listas y tensores
//! que el propio programa ya tiene (losses, gradientes, predicciones,
//! textos...). Nada se mide "solo": las métricas salen de los valores
//! que tu bucle de entrenamiento/generación ya produjo.
//!
//! | Bloque | Funciones |
//! |---|---|
//! | Pérdida y predicción | `media`, `promedio_ventana`, `perplejidad`, `bits_por_caracter`, `bits_por_byte`, `gap`, `accuracy`, `accuracy_topk`, `entropia`, `mejor_val` |
//! | Salud del entrenamiento | `grad_norm`, `norma_tras_clip`, `porcentaje_clip`, `norma_pesos`, `ratio_actualizacion`, `contar_explosiones`, `varianza`, `desviacion`, `pendiente`, `lr_cosine`, `lr_exponencial` |
//! | Rendimiento | `pasos_por_segundo`, `tokens_por_segundo`, `eta`, `num_params`, `memoria_params`, `tamano_checkpoint`, `flops`, `epocas`, `tokens_vistos` |
//! | Generación | `exact_match`, `accuracy_por_categoria`, `accuracy_por_longitud`, `cer`, `wer`, `bleu`, `rouge1`, `rouge_l`, `palabras_validas`, `formato_correcto`, `longitud_promedio`, `porcentaje_al_limite`, `tasa_repeticion`, `distinct1`, `distinct2`, `perplejidad_media` |
//! | Datos y tokenizer | `tokens_por_caracter`, `porcentaje_desconocidos`, `tokens_por_ejemplo`, `duplicados`, `fuga`, `distribucion_tokens`, `vocab_usado` |
//! | Tareas específicas | `error_absoluto_medio`, `error_relativo_medio`, `precision`, `recall`, `f1`, `metricas_clasificacion`, `matriz_confusion`, `f1_palabras`, `f1_qa` |
//!
//! Notas: los ángulos no aplican acá; las pérdidas van en nats (log
//! natural, como devuelve `cross_entropy`). `accuracy` compara números
//! exactos (ids/clases); para decimales conviene redondear antes.
//! BLEU es de corpus, sin suavizado (si falta un 4-grama, da 0).

use std::collections::{HashMap, HashSet};

use crate::tensor::Tensor;
use crate::value::Value;

const MEMBERS: &str = "sinh, cosh, tanh, asinh, acosh, atanh, media, promedio_ventana, perplejidad, bits_por_caracter, bits_por_byte, gap, accuracy, accuracy_topk, entropia, mejor_val, grad_norm, norma_tras_clip, porcentaje_clip, norma_pesos, ratio_actualizacion, contar_explosiones, varianza, desviacion, pendiente, lr_cosine, lr_escalones, lr_exponencial, eval, split, pasos_por_segundo, tokens_por_segundo, eta, num_params, memoria_params, tamano_checkpoint, flops, epocas, tokens_vistos, exact_match, accuracy_por_categoria, accuracy_por_longitud, cer, wer, bleu, rouge1, rouge_l, palabras_validas, formato_correcto, longitud_promedio, porcentaje_al_limite, tasa_repeticion, distinct1, distinct2, perplejidad_media, tokens_por_caracter, porcentaje_desconocidos, tokens_por_ejemplo, duplicados, fuga, distribucion_tokens, vocab_usado, error_absoluto_medio, error_relativo_medio, precision, recall, f1, precision_macro, recall_macro, f1_macro, metricas_macro, metricas_clasificacion, matriz_confusion, f1_palabras, f1_qa";

// ---------------------------------------------------------------------------
// Bindings y resolución (proxy lazy)
// ---------------------------------------------------------------------------

pub fn bindings() -> Vec<(String, Value)> {
    vec![("metrics".to_string(), Value::Library("metrics".to_string()))]
}

pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    let id = match (path, member) {
        ("metrics", "sinh") => "metrics.sinh",
        ("metrics", "cosh") => "metrics.cosh",
        ("metrics", "tanh") => "metrics.tanh",
        ("metrics", "asinh") => "metrics.asinh",
        ("metrics", "acosh") => "metrics.acosh",
        ("metrics", "atanh") => "metrics.atanh",
        ("metrics", "media") | ("metrics", "mean") => "metrics.media",
        ("metrics", "promedio_ventana") | ("metrics", "windowed_mean") => {
            "metrics.promedio_ventana"
        }
        ("metrics", "perplejidad") | ("metrics", "perplexity") | ("metrics", "ppl") => {
            "metrics.perplejidad"
        }
        ("metrics", "bits_por_caracter") | ("metrics", "bpc") => "metrics.bits_por_caracter",
        ("metrics", "bits_por_byte") | ("metrics", "bpb") => "metrics.bits_por_byte",
        ("metrics", "gap") => "metrics.gap",
        ("metrics", "accuracy") | ("metrics", "precision_top1") => "metrics.accuracy",
        ("metrics", "accuracy_topk") | ("metrics", "topk_accuracy") => "metrics.accuracy_topk",
        ("metrics", "entropia") | ("metrics", "entropy") => "metrics.entropia",
        ("metrics", "mejor_val") | ("metrics", "best_val") => "metrics.mejor_val",
        ("metrics", "grad_norm") => "metrics.grad_norm",
        ("metrics", "norma_tras_clip") | ("metrics", "clipped_norm") => "metrics.norma_tras_clip",
        ("metrics", "porcentaje_clip") | ("metrics", "clip_fraction") => "metrics.porcentaje_clip",
        ("metrics", "norma_pesos") | ("metrics", "weight_norm") => "metrics.norma_pesos",
        ("metrics", "ratio_actualizacion") | ("metrics", "update_ratio") => {
            "metrics.ratio_actualizacion"
        }
        ("metrics", "contar_explosiones") | ("metrics", "count_explosions") => {
            "metrics.contar_explosiones"
        }
        ("metrics", "varianza") | ("metrics", "variance") => "metrics.varianza",
        ("metrics", "desviacion") | ("metrics", "std") => "metrics.desviacion",
        ("metrics", "pendiente") | ("metrics", "slope") => "metrics.pendiente",
        ("metrics", "lr_cosine") | ("metrics", "cosine_lr") => "metrics.lr_cosine",
        ("metrics", "lr_escalones") | ("metrics", "lr_step") => "metrics.lr_escalones",
        ("metrics", "eval") | ("metrics", "evaluar") => "metrics.eval",
        ("metrics", "split") | ("metrics", "separar") => "metrics.split",
        ("metrics", "lr_exponencial") | ("metrics", "exponential_lr") => "metrics.lr_exponencial",
        ("metrics", "pasos_por_segundo") | ("metrics", "steps_per_second") => {
            "metrics.pasos_por_segundo"
        }
        ("metrics", "tokens_por_segundo") | ("metrics", "tokens_per_second") => {
            "metrics.tokens_por_segundo"
        }
        ("metrics", "eta") => "metrics.eta",
        ("metrics", "num_params") | ("metrics", "num_parameters") => "metrics.num_params",
        ("metrics", "memoria_params") | ("metrics", "params_memory") => "metrics.memoria_params",
        ("metrics", "tamano_checkpoint") | ("metrics", "checkpoint_size") => {
            "metrics.tamano_checkpoint"
        }
        ("metrics", "flops") => "metrics.flops",
        ("metrics", "epocas") | ("metrics", "epochs") => "metrics.epocas",
        ("metrics", "tokens_vistos") | ("metrics", "tokens_seen") => "metrics.tokens_vistos",
        ("metrics", "exact_match") => "metrics.exact_match",
        ("metrics", "accuracy_por_categoria") => "metrics.accuracy_por_categoria",
        ("metrics", "accuracy_por_longitud") => "metrics.accuracy_por_longitud",
        ("metrics", "cer") | ("metrics", "char_error_rate") => "metrics.cer",
        ("metrics", "wer") | ("metrics", "word_error_rate") => "metrics.wer",
        ("metrics", "bleu") => "metrics.bleu",
        ("metrics", "rouge1") => "metrics.rouge1",
        ("metrics", "rouge_l") => "metrics.rouge_l",
        ("metrics", "palabras_validas") | ("metrics", "valid_word_rate") => {
            "metrics.palabras_validas"
        }
        ("metrics", "formato_correcto") | ("metrics", "format_rate") => "metrics.formato_correcto",
        ("metrics", "longitud_promedio") | ("metrics", "avg_length") => "metrics.longitud_promedio",
        ("metrics", "porcentaje_al_limite") => "metrics.porcentaje_al_limite",
        ("metrics", "tasa_repeticion") | ("metrics", "repetition_rate") => {
            "metrics.tasa_repeticion"
        }
        ("metrics", "distinct1") => "metrics.distinct1",
        ("metrics", "distinct2") => "metrics.distinct2",
        ("metrics", "perplejidad_media") => "metrics.perplejidad_media",
        ("metrics", "tokens_por_caracter") | ("metrics", "tokens_per_char") => {
            "metrics.tokens_por_caracter"
        }
        ("metrics", "porcentaje_desconocidos") | ("metrics", "unknown_rate") => {
            "metrics.porcentaje_desconocidos"
        }
        ("metrics", "tokens_por_ejemplo") | ("metrics", "tokens_per_example") => {
            "metrics.tokens_por_ejemplo"
        }
        ("metrics", "duplicados") | ("metrics", "duplicates") => "metrics.duplicados",
        ("metrics", "fuga") | ("metrics", "leakage") => "metrics.fuga",
        ("metrics", "distribucion_tokens") | ("metrics", "token_distribution") => {
            "metrics.distribucion_tokens"
        }
        ("metrics", "vocab_usado") | ("metrics", "vocab_used") => "metrics.vocab_usado",
        ("metrics", "error_absoluto_medio") | ("metrics", "mae") => "metrics.error_absoluto_medio",
        ("metrics", "error_relativo_medio") | ("metrics", "mape") => "metrics.error_relativo_medio",
        ("metrics", "precision") | ("metrics", "precisao") => "metrics.precision",
        ("metrics", "recall") => "metrics.recall",
        ("metrics", "f1") => "metrics.f1",
        ("metrics", "precision_macro") | ("metrics", "macro_precision") => {
            "metrics.precision_macro"
        }
        ("metrics", "recall_macro") | ("metrics", "macro_recall") => "metrics.recall_macro",
        ("metrics", "f1_macro") | ("metrics", "macro_f1") => "metrics.f1_macro",
        ("metrics", "metricas_macro") | ("metrics", "macro_metrics") => "metrics.metricas_macro",
        ("metrics", "metricas_clasificacion") | ("metrics", "classification_metrics") => {
            "metrics.metricas_clasificacion"
        }
        ("metrics", "matriz_confusion") | ("metrics", "confusion_matrix") => {
            "metrics.matriz_confusion"
        }
        ("metrics", "f1_palabras") | ("metrics", "word_f1") => "metrics.f1_palabras",
        ("metrics", "f1_qa") | ("metrics", "qa_f1") => "metrics.f1_qa",
        _ => {
            return Err(format!(
                "La librería '{}' no tiene '{}'. Disponibles en 'metrics': {}",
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

fn value_to_f64(value: &Value, what: &str) -> Result<f64, String> {
    let number = match value {
        Value::Number(number) => *number as f64,
        Value::Decimal(decimal) => *decimal,
        other => {
            return Err(format!(
                "{} debe ser un número, pero se obtuvo {}",
                what,
                other.type_name()
            ))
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

fn raw_number(value: &Value, what: &str) -> Result<f64, String> {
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

fn expect_count(value: &Value, what: &str) -> Result<usize, String> {
    let number = value_to_f64(value, what)?;
    if number < 0.0 || number.fract() != 0.0 {
        return Err(format!(
            "{} debe ser un entero mayor o igual que cero (se obtuvo {})",
            what, number
        ));
    }
    Ok(number as usize)
}

fn expect_num_list(value: &Value, what: &str) -> Result<Vec<f64>, String> {
    expect_num_list_impl(value, what, true)
}

fn expect_num_list_any(value: &Value, what: &str) -> Result<Vec<f64>, String> {
    expect_num_list_impl(value, what, false)
}

fn expect_num_list_impl(value: &Value, what: &str, finite: bool) -> Result<Vec<f64>, String> {
    let convert = |item: &Value| -> Result<f64, String> {
        if finite {
            value_to_f64(item, what)
        } else {
            raw_number(item, what)
        }
    };
    match value {
        Value::List(items) => items.iter().map(convert).collect(),
        Value::Tensor(tensor) => {
            if finite && tensor.data().iter().any(|v| !v.is_finite()) {
                return Err(format!("{} tiene valores no finitos", what));
            }
            Ok(tensor.data().to_vec())
        }
        Value::Var(handle) => {
            let data = handle.borrow().data.data().to_vec();
            if finite && data.iter().any(|v| !v.is_finite()) {
                return Err(format!("{} tiene valores no finitos", what));
            }
            Ok(data)
        }
        other => Err(format!(
            "{} debe ser una lista de números, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

fn expect_str_list(value: &Value, what: &str) -> Result<Vec<String>, String> {
    match value {
        Value::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Value::Str(text) => out.push(text.clone()),
                    other => {
                        return Err(format!(
                            "{} debe ser una lista de stringt, pero tiene un {}",
                            what,
                            other.type_name()
                        ))
                    }
                }
            }
            Ok(out)
        }
        other => Err(format!(
            "{} debe ser una lista de stringt, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

fn expect_bool_list(value: &Value, what: &str) -> Result<Vec<bool>, String> {
    match value {
        Value::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Value::Bool(flag) => out.push(*flag),
                    other => {
                        return Err(format!(
                            "{} debe ser una lista de bool, pero tiene un {}",
                            what,
                            other.type_name()
                        ))
                    }
                }
            }
            Ok(out)
        }
        other => Err(format!(
            "{} debe ser una lista de bool, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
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

fn check_same_len(a: usize, b: usize, what: &str) -> Result<(), String> {
    if a != b {
        return Err(format!(
            "{}: las listas deben tener el mismo largo ({} y {})",
            what, a, b
        ));
    }
    Ok(())
}

fn mean_of(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

// Estadísticas de una lista de parámetros (vars/tensores/números):
// devuelve (cantidad de elementos, suma de cuadrados).
fn params_stats(value: &Value, use_grad: bool, what: &str) -> Result<(usize, f64), String> {
    match value {
        Value::List(items) => {
            let mut count = 0usize;
            let mut sumsq = 0.0f64;
            for item in items {
                let (c, s) = params_stats(item, use_grad, what)?;
                count += c;
                sumsq += s;
            }
            Ok((count, sumsq))
        }
        Value::Tensor(tensor) => Ok((tensor.numel(), tensor.data().iter().map(|v| v * v).sum())),
        Value::Var(handle) => {
            let borrowed = handle.borrow();
            let data = if use_grad {
                match &borrowed.grad {
                    Some(grad) => grad.data(),
                    None => borrowed.data.data(),
                }
            } else {
                borrowed.data.data()
            };
            Ok((data.len(), data.iter().map(|v| v * v).sum()))
        }
        Value::Number(number) => Ok((1, (*number as f64).powi(2))),
        Value::Decimal(decimal) => Ok((1, decimal * decimal)),
        other => Err(format!(
            "{} espera parametros (lista de tensores o variables), pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

fn tokenize_words(text: &str) -> Vec<String> {
    text.split_whitespace().map(|w| w.to_string()).collect()
}

fn edit_distance<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = if ca == cb { 0 } else { 1 };
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

fn lcs_len(a: &[String], b: &[String]) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let mut prev = vec![0usize; b.len() + 1];
    let mut cur = vec![0usize; b.len() + 1];
    for ca in a {
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = if ca == cb {
                prev[j] + 1
            } else {
                prev[j + 1].max(cur[j])
            };
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

fn ngrams(words: &[String], n: usize) -> Vec<Vec<String>> {
    if words.len() < n {
        return Vec::new();
    }
    words.windows(n).map(|w| w.to_vec()).collect()
}

fn key_of(value: &Value) -> String {
    match value {
        Value::Number(number) => number.to_string(),
        Value::Decimal(decimal) => {
            if *decimal == 0.0 {
                "0".to_string()
            } else if decimal.fract() == 0.0 && decimal.abs() < 1e15 {
                (*decimal as i64).to_string()
            } else {
                decimal.to_string()
            }
        }
        Value::Str(text) => text.clone(),
        Value::Bool(flag) => flag.to_string(),
        other => other.to_string(),
    }
}

fn expect_value_list(value: &Value, what: &str) -> Result<Vec<Value>, String> {
    match value {
        Value::List(items) => Ok(items.clone()),
        // En AFT `[1, 1, 0]` es un tensor 1D: se acepta como lista de valores.
        Value::Tensor(tensor) if tensor.ndim() == 1 => {
            Ok(tensor.data().iter().map(|&n| Value::Decimal(n)).collect())
        }
        Value::Var(handle) if handle.borrow().data.ndim() == 1 => Ok(handle
            .borrow()
            .data
            .data()
            .iter()
            .map(|&n| Value::Decimal(n))
            .collect()),
        other => Err(format!(
            "{} debe ser una lista, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

fn expect_ranked(value: &Value, what: &str) -> Result<Vec<Vec<f64>>, String> {
    match value {
        Value::List(items) => items
            .iter()
            .map(|item| expect_num_list(item, what))
            .collect(),
        Value::Tensor(tensor) if tensor.ndim() == 2 => {
            let shape = tensor.shape();
            if shape.len() != 2 {
                return Err(format!("{}: se esperaba un tensor 2D", what));
            }
            let cols = shape[1];
            Ok(tensor.data().chunks(cols).map(|row| row.to_vec()).collect())
        }
        Value::Var(handle) if handle.borrow().data.ndim() == 2 => {
            let borrowed = handle.borrow();
            let cols = borrowed.data.shape()[1];
            Ok(borrowed
                .data
                .data()
                .chunks(cols)
                .map(|row| row.to_vec())
                .collect())
        }
        other => Err(format!(
            "{} debe ser una lista de listas o un tensor 2D, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

// ---------------------------------------------------------------------------
// Funciones de módulo
// ---------------------------------------------------------------------------

pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    match id {
        "metrics.sinh" | "metrics.cosh" | "metrics.tanh" | "metrics.asinh" | "metrics.acosh"
        | "metrics.atanh" => {
            expect_arity(id, args, 1)?;
            let x = value_to_f64(&args[0], id)?;
            let result = match id {
                "metrics.sinh" => x.sinh(),
                "metrics.cosh" => x.cosh(),
                "metrics.tanh" => x.tanh(),
                "metrics.asinh" => x.asinh(),
                "metrics.acosh" => {
                    if x < 1.0 {
                        return Err(format!(
                            "metrics.acosh: el argumento debe ser mayor o igual que 1 (se obtuvo {})",
                            x
                        ));
                    }
                    x.acosh()
                }
                _ => {
                    if x.abs() >= 1.0 {
                        return Err(format!(
                            "metrics.atanh: el argumento debe estar entre -1 y 1 (se obtuvo {})",
                            x
                        ));
                    }
                    x.atanh()
                }
            };
            Ok(num(result))
        }
        "metrics.media" => {
            expect_arity("metrics.media", args, 1)?;
            let values = expect_num_list(&args[0], "metrics.media")?;
            if values.is_empty() {
                return Err("metrics.media: la lista esta vacia".to_string());
            }
            Ok(num(mean_of(&values)))
        }
        "metrics.promedio_ventana" => {
            expect_arity("metrics.promedio_ventana", args, 2)?;
            let values = expect_num_list(&args[0], "metrics.promedio_ventana")?;
            let window = expect_count(&args[1], "metrics.promedio_ventana: la ventana")?;
            if values.is_empty() {
                return Err("metrics.promedio_ventana: la lista esta vacia".to_string());
            }
            if window == 0 {
                return Err(
                    "metrics.promedio_ventana: la ventana debe ser mayor que cero".to_string(),
                );
            }
            let take = window.min(values.len());
            Ok(num(mean_of(&values[values.len() - take..])))
        }
        "metrics.perplejidad" => {
            expect_arity("metrics.perplejidad", args, 1)?;
            let loss = value_to_f64(&args[0], "metrics.perplejidad: el loss")?;
            let result = loss.exp();
            if !result.is_finite() {
                return Err(
                    "metrics.perplejidad: el resultado desborda (loss demasiado grande)"
                        .to_string(),
                );
            }
            Ok(num(result))
        }
        "metrics.perplejidad_media" => {
            expect_arity("metrics.perplejidad_media", args, 1)?;
            let losses = expect_num_list(&args[0], "metrics.perplejidad_media")?;
            if losses.is_empty() {
                return Err("metrics.perplejidad_media: la lista esta vacia".to_string());
            }
            let result = mean_of(&losses).exp();
            if !result.is_finite() {
                return Err("metrics.perplejidad_media: el resultado desborda".to_string());
            }
            Ok(num(result))
        }
        "metrics.bits_por_caracter" => {
            expect_arity("metrics.bits_por_caracter", args, 1)?;
            let loss = value_to_f64(&args[0], "metrics.bits_por_caracter: el loss")?;
            Ok(num(loss / std::f64::consts::LN_2))
        }
        "metrics.bits_por_byte" => {
            expect_arity("metrics.bits_por_byte", args, 3)?;
            let loss = value_to_f64(&args[0], "metrics.bits_por_byte: el loss")?;
            let chars = value_to_f64(&args[1], "metrics.bits_por_byte: los caracteres")?;
            let bytes = value_to_f64(&args[2], "metrics.bits_por_byte: los bytes")?;
            if chars <= 0.0 || bytes <= 0.0 {
                return Err(
                    "metrics.bits_por_byte: caracteres y bytes deben ser mayores que cero"
                        .to_string(),
                );
            }
            Ok(num(loss / std::f64::consts::LN_2 * chars / bytes))
        }
        "metrics.gap" => {
            expect_arity("metrics.gap", args, 2)?;
            let val = value_to_f64(&args[0], "metrics.gap: el val loss")?;
            let train = value_to_f64(&args[1], "metrics.gap: el train loss")?;
            Ok(num(val - train))
        }
        "metrics.accuracy" => {
            expect_arity("metrics.accuracy", args, 2)?;
            let preds = expect_num_list(&args[0], "metrics.accuracy: las predicciones")?;
            let reals = expect_num_list(&args[1], "metrics.accuracy: los valores reales")?;
            check_same_len(preds.len(), reals.len(), "metrics.accuracy")?;
            if preds.is_empty() {
                return Err("metrics.accuracy: las listas estan vacias".to_string());
            }
            let hits = preds
                .iter()
                .zip(reals.iter())
                .filter(|(p, r)| p == r)
                .count();
            Ok(num(hits as f64 / preds.len() as f64))
        }
        "metrics.accuracy_topk" => {
            expect_arity("metrics.accuracy_topk", args, 3)?;
            let ranked = expect_ranked(&args[0], "metrics.accuracy_topk: las predicciones")?;
            let reals = expect_num_list(&args[1], "metrics.accuracy_topk: los valores reales")?;
            let k = expect_count(&args[2], "metrics.accuracy_topk: k")?;
            if k == 0 {
                return Err("metrics.accuracy_topk: k debe ser mayor que cero".to_string());
            }
            check_same_len(ranked.len(), reals.len(), "metrics.accuracy_topk")?;
            if ranked.is_empty() {
                return Err("metrics.accuracy_topk: las listas estan vacias".to_string());
            }
            let mut hits = 0usize;
            for (candidates, real) in ranked.iter().zip(reals.iter()) {
                if candidates.iter().take(k).any(|c| c == real) {
                    hits += 1;
                }
            }
            Ok(num(hits as f64 / ranked.len() as f64))
        }
        "metrics.entropia" => {
            expect_arity("metrics.entropia", args, 1)?;
            let probs = expect_num_list(&args[0], "metrics.entropia")?;
            if probs.is_empty() {
                return Err("metrics.entropia: la lista esta vacia".to_string());
            }
            for &p in &probs {
                if !(0.0..=1.0).contains(&p) {
                    return Err(format!(
                        "metrics.entropia: cada probabilidad debe estar entre 0 y 1 (se obtuvo {})",
                        p
                    ));
                }
            }
            let entropy: f64 = probs
                .iter()
                .filter(|&&p| p > 0.0)
                .map(|&p| -p * p.ln())
                .sum();
            Ok(num(entropy))
        }
        "metrics.mejor_val" => {
            expect_arity("metrics.mejor_val", args, 1)?;
            let values = expect_num_list(&args[0], "metrics.mejor_val")?;
            if values.is_empty() {
                return Err("metrics.mejor_val: la lista esta vacia".to_string());
            }
            let mut best_idx = 0usize;
            for (i, &v) in values.iter().enumerate().skip(1) {
                if v < values[best_idx] {
                    best_idx = i;
                }
            }
            Ok(model(vec![
                ("valor", num(values[best_idx])),
                ("paso", Value::Number(best_idx as i64 + 1)),
            ]))
        }
        "metrics.grad_norm" => {
            expect_arity("metrics.grad_norm", args, 1)?;
            let (_, sumsq) = params_stats(&args[0], true, "metrics.grad_norm")?;
            Ok(num(sumsq.sqrt()))
        }
        "metrics.norma_pesos" => {
            expect_arity("metrics.norma_pesos", args, 1)?;
            let (_, sumsq) = params_stats(&args[0], false, "metrics.norma_pesos")?;
            Ok(num(sumsq.sqrt()))
        }
        "metrics.num_params" => {
            expect_arity("metrics.num_params", args, 1)?;
            let (count, _) = params_stats(&args[0], false, "metrics.num_params")?;
            Ok(Value::Number(count as i64))
        }
        "metrics.memoria_params" | "metrics.tamano_checkpoint" => {
            expect_arity(id, args, 1)?;
            let (count, _) = params_stats(&args[0], false, id)?;
            // Estimado: cada parametro es un decimal (f64) de 8 bytes.
            Ok(num(count as f64 * 8.0))
        }
        "metrics.norma_tras_clip" => {
            expect_arity("metrics.norma_tras_clip", args, 2)?;
            let norm = value_to_f64(&args[0], "metrics.norma_tras_clip: la norma")?;
            let clip = value_to_f64(&args[1], "metrics.norma_tras_clip: el clip")?;
            if norm < 0.0 || clip < 0.0 {
                return Err(
                    "metrics.norma_tras_clip: norma y clip deben ser mayores o iguales que cero"
                        .to_string(),
                );
            }
            Ok(num(norm.min(clip)))
        }
        "metrics.porcentaje_clip" => {
            expect_arity("metrics.porcentaje_clip", args, 2)?;
            let norms = expect_num_list(&args[0], "metrics.porcentaje_clip: las normas")?;
            let clip = value_to_f64(&args[1], "metrics.porcentaje_clip: el clip")?;
            if norms.is_empty() {
                return Err("metrics.porcentaje_clip: la lista esta vacia".to_string());
            }
            let clipped = norms.iter().filter(|&&n| n > clip).count();
            Ok(num(clipped as f64 / norms.len() as f64))
        }
        "metrics.ratio_actualizacion" => {
            expect_arity("metrics.ratio_actualizacion", args, 2)?;
            let (count_d, sumsq_d) = params_stats(
                &args[0],
                false,
                "metrics.ratio_actualizacion: las actualizaciones",
            )?;
            let (count_w, sumsq_w) =
                params_stats(&args[1], false, "metrics.ratio_actualizacion: los pesos")?;
            if count_d != count_w {
                return Err(format!(
                    "metrics.ratio_actualizacion: actualizaciones y pesos deben tener el mismo tamanio ({} y {})",
                    count_d, count_w
                ));
            }
            if sumsq_w <= 0.0 {
                return Err(
                    "metrics.ratio_actualizacion: la norma de los pesos es cero".to_string()
                );
            }
            Ok(num(sumsq_d.sqrt() / sumsq_w.sqrt()))
        }
        "metrics.contar_explosiones" => {
            expect_arity("metrics.contar_explosiones", args, 1)?;
            let values = expect_num_list_any(&args[0], "metrics.contar_explosiones")?;
            let bad = values.iter().filter(|v| !v.is_finite()).count();
            Ok(Value::Number(bad as i64))
        }
        "metrics.varianza" => {
            expect_arity("metrics.varianza", args, 1)?;
            let values = expect_num_list(&args[0], "metrics.varianza")?;
            if values.is_empty() {
                return Err("metrics.varianza: la lista esta vacia".to_string());
            }
            let mean = mean_of(&values);
            let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
            Ok(num(var))
        }
        "metrics.desviacion" => {
            expect_arity("metrics.desviacion", args, 1)?;
            let values = expect_num_list(&args[0], "metrics.desviacion")?;
            if values.is_empty() {
                return Err("metrics.desviacion: la lista esta vacia".to_string());
            }
            let mean = mean_of(&values);
            let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
            Ok(num(var.sqrt()))
        }
        "metrics.pendiente" => {
            expect_arity("metrics.pendiente", args, 1)?;
            let values = expect_num_list(&args[0], "metrics.pendiente")?;
            if values.len() < 2 {
                return Ok(num(0.0));
            }
            let n = values.len() as f64;
            let mean_x = (n - 1.0) / 2.0;
            let mean_y = mean_of(&values);
            let mut numerador = 0.0f64;
            let mut den = 0.0f64;
            for (i, &y) in values.iter().enumerate() {
                let dx = i as f64 - mean_x;
                numerador += dx * (y - mean_y);
                den += dx * dx;
            }
            Ok(num(if den == 0.0 { 0.0 } else { numerador / den }))
        }
        "metrics.lr_cosine" => {
            expect_arity("metrics.lr_cosine", args, 3)?;
            let lr0 = value_to_f64(&args[0], "metrics.lr_cosine: el lr inicial")?;
            let paso = value_to_f64(&args[1], "metrics.lr_cosine: el paso")?;
            let total = value_to_f64(&args[2], "metrics.lr_cosine: el total de pasos")?;
            if total <= 0.0 || paso < 0.0 {
                return Err("metrics.lr_cosine: el total debe ser mayor que cero y el paso mayor o igual que cero".to_string());
            }
            let t = (paso / total).clamp(0.0, 1.0);
            Ok(num(lr0 * 0.5 * (1.0 + (std::f64::consts::PI * t).cos())))
        }
        "metrics.lr_exponencial" => {
            expect_arity("metrics.lr_exponencial", args, 3)?;
            let lr0 = value_to_f64(&args[0], "metrics.lr_exponencial: el lr inicial")?;
            let paso = value_to_f64(&args[1], "metrics.lr_exponencial: el paso")?;
            let factor = value_to_f64(&args[2], "metrics.lr_exponencial: el factor")?;
            if paso < 0.0 || factor <= 0.0 {
                return Err("metrics.lr_exponencial: el paso debe ser mayor o igual que cero y el factor mayor que cero".to_string());
            }
            Ok(num(lr0 * factor.powf(paso)))
        }
        "metrics.lr_escalones" => {
            expect_arity("metrics.lr_escalones", args, 4)?;
            let lr0 = value_to_f64(&args[0], "metrics.lr_escalones: el lr inicial")?;
            let paso = value_to_f64(&args[1], "metrics.lr_escalones: el paso")?;
            let cada = value_to_f64(&args[2], "metrics.lr_escalones: cada cuántos pasos baja")?;
            let factor = value_to_f64(&args[3], "metrics.lr_escalones: el factor")?;
            if paso < 0.0 || cada < 1.0 || factor <= 0.0 {
                return Err("metrics.lr_escalones: paso >= 0, cada >= 1 y factor > 0".to_string());
            }
            let drops = (paso / cada).floor();
            let result = lr0 * factor.powf(drops);
            if !result.is_finite() {
                return Err("metrics.lr_escalones: el resultado desborda".to_string());
            }
            Ok(num(result))
        }
        "metrics.eval" => {
            expect_arity("metrics.eval", args, 2)?;
            let logits = match &args[0] {
                Value::Tensor(tensor) => tensor.clone(),
                Value::Var(handle) => handle.borrow().data.clone(),
                other => {
                    return Err(format!(
                        "metrics.eval: los logits deben ser un tensor, pero se obtuvo {}",
                        other.type_name()
                    ))
                }
            };
            if logits.ndim() != 2 {
                return Err(format!(
                    "metrics.eval: los logits deben ser 2D [ejemplos, vocab], pero la forma es {}",
                    crate::tensor::format_shape(logits.shape())
                ));
            }
            let (rows, vocab) = (logits.shape()[0], logits.shape()[1]);
            if rows == 0 || vocab == 0 {
                return Err("metrics.eval: los logits no pueden estar vacíos".to_string());
            }
            let targets = expect_num_list(&args[1], "metrics.eval: los targets")?;
            if targets.len() != rows {
                return Err(format!(
                    "metrics.eval: hay {} targets para {} ejemplos",
                    targets.len(),
                    rows
                ));
            }
            let mut total_loss = 0.0;
            let mut correct = 0usize;
            for (row, &target_f) in targets.iter().enumerate() {
                if target_f.fract() != 0.0 || target_f < 0.0 || target_f >= vocab as f64 {
                    return Err(format!(
                        "metrics.eval: el target {} ({}) está fuera del rango 0..{}",
                        row, target_f, vocab
                    ));
                }
                let target = target_f as usize;
                let slice = &logits.data()[row * vocab..(row + 1) * vocab];
                let max = slice.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let log_sum_exp = max + slice.iter().map(|v| (v - max).exp()).sum::<f64>().ln();
                total_loss += log_sum_exp - slice[target];
                let best = slice
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(index, _)| index)
                    .unwrap_or(0);
                if best == target {
                    correct += 1;
                }
            }
            let loss = total_loss / rows as f64;
            let perplexity = loss.exp();
            if !perplexity.is_finite() {
                return Err("metrics.eval: la perplejidad desborda".to_string());
            }
            Ok(Value::Model(vec![
                ("loss".to_string(), Value::Decimal(loss)),
                (
                    "accuracy".to_string(),
                    Value::Decimal(correct as f64 / rows as f64),
                ),
                ("perplejidad".to_string(), Value::Decimal(perplexity)),
                ("ppl".to_string(), Value::Decimal(perplexity)),
                ("n".to_string(), Value::Number(rows as i64)),
                ("vocab".to_string(), Value::Number(vocab as i64)),
            ]))
        }
        "metrics.split" => {
            if args.len() != 2 && args.len() != 3 {
                return Err(format!(
                    "'metrics.split' espera 2 o 3 argumentos (datos, fraccion[, semilla]), pero recibió {}",
                    args.len()
                ));
            }
            let items = match &args[0] {
                Value::List(items) => items.clone(),
                // Un literal numérico como [0, 1, 2] es un tensor 1D en
                // TensorLang: también se reparte (como decimales).
                Value::Tensor(tensor) if tensor.ndim() == 1 => tensor
                    .data()
                    .iter()
                    .map(|v| {
                        if v.fract() == 0.0 && *v >= i64::MIN as f64 && *v <= i64::MAX as f64 {
                            Value::Number(*v as i64)
                        } else {
                            Value::Decimal(*v)
                        }
                    })
                    .collect(),
                Value::Var(handle) => {
                    let data = handle.borrow().data.clone();
                    if data.ndim() != 1 {
                        return Err(format!(
                            "metrics.split: los datos deben ser una lista o un tensor 1D, pero la forma es {}",
                            crate::tensor::format_shape(data.shape())
                        ));
                    }
                    data.data()
                        .iter()
                        .map(|v| {
                            if v.fract() == 0.0 && *v >= i64::MIN as f64 && *v <= i64::MAX as f64 {
                                Value::Number(*v as i64)
                            } else {
                                Value::Decimal(*v)
                            }
                        })
                        .collect()
                }
                other => {
                    return Err(format!(
                        "metrics.split: los datos deben ser una lista o un tensor 1D, pero se obtuvo {}",
                        other.type_name()
                    ))
                }
            };
            let fraction = value_to_f64(&args[1], "metrics.split: la fracción de validación")?;
            if fraction <= 0.0 || fraction >= 1.0 {
                return Err(format!(
                    "metrics.split: la fracción debe estar entre 0 y 1 (se obtuvo {})",
                    fraction
                ));
            }
            let seed = if args.len() == 3 {
                expect_count(&args[2], "metrics.split: la semilla")? as u64
            } else {
                42
            };
            let n = items.len();
            if n < 2 {
                return Err("metrics.split: hacen falta al menos 2 elementos".to_string());
            }
            let val_len = ((fraction * n as f64).round() as usize).clamp(1, n - 1);
            // Fisher-Yates determinista con LCG (misma semilla = mismo reparto).
            let mut order: Vec<usize> = (0..n).collect();
            let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            for i in (1..n).rev() {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let j = ((state >> 33) as usize) % (i + 1);
                order.swap(i, j);
            }
            let pick = |indices: &[usize]| -> Vec<Value> {
                indices.iter().map(|&i| items[i].clone()).collect()
            };
            Ok(Value::Model(vec![
                (
                    "train".to_string(),
                    Value::List(pick(&order[..n - val_len])),
                ),
                ("val".to_string(), Value::List(pick(&order[n - val_len..]))),
                ("total".to_string(), Value::Number(n as i64)),
                ("val_frac".to_string(), Value::Decimal(fraction)),
            ]))
        }
        "metrics.pasos_por_segundo" => {
            expect_arity("metrics.pasos_por_segundo", args, 2)?;
            let pasos = value_to_f64(&args[0], "metrics.pasos_por_segundo: los pasos")?;
            let segundos = value_to_f64(&args[1], "metrics.pasos_por_segundo: los segundos")?;
            if segundos <= 0.0 {
                return Err(
                    "metrics.pasos_por_segundo: los segundos deben ser mayores que cero"
                        .to_string(),
                );
            }
            Ok(num(pasos / segundos))
        }
        "metrics.tokens_por_segundo" => {
            expect_arity("metrics.tokens_por_segundo", args, 2)?;
            let tokens = value_to_f64(&args[0], "metrics.tokens_por_segundo: los tokens")?;
            let segundos = value_to_f64(&args[1], "metrics.tokens_por_segundo: los segundos")?;
            if segundos <= 0.0 {
                return Err(
                    "metrics.tokens_por_segundo: los segundos deben ser mayores que cero"
                        .to_string(),
                );
            }
            Ok(num(tokens / segundos))
        }
        "metrics.eta" => {
            expect_arity("metrics.eta", args, 3)?;
            let elapsed = value_to_f64(&args[0], "metrics.eta: el tiempo transcurrido")?;
            let paso = value_to_f64(&args[1], "metrics.eta: el paso actual")?;
            let total = value_to_f64(&args[2], "metrics.eta: el total de pasos")?;
            if paso <= 0.0 || total < paso {
                return Err(
                    "metrics.eta: el paso debe ser mayor que cero y no superar el total"
                        .to_string(),
                );
            }
            Ok(num(elapsed * (total - paso) / paso))
        }
        "metrics.flops" => {
            expect_arity("metrics.flops", args, 2)?;
            let params = value_to_f64(&args[0], "metrics.flops: los parametros")?;
            let tokens = value_to_f64(&args[1], "metrics.flops: los tokens")?;
            if params < 0.0 || tokens < 0.0 {
                return Err(
                    "metrics.flops: parametros y tokens deben ser mayores o iguales que cero"
                        .to_string(),
                );
            }
            Ok(num(6.0 * params * tokens))
        }
        "metrics.epocas" => {
            expect_arity("metrics.epocas", args, 3)?;
            let pasos = value_to_f64(&args[0], "metrics.epocas: los pasos")?;
            let batch = value_to_f64(&args[1], "metrics.epocas: el batch")?;
            let ejemplos = value_to_f64(&args[2], "metrics.epocas: los ejemplos")?;
            if ejemplos <= 0.0 {
                return Err("metrics.epocas: los ejemplos deben ser mayores que cero".to_string());
            }
            Ok(num(pasos * batch / ejemplos))
        }
        "metrics.tokens_vistos" => {
            expect_arity("metrics.tokens_vistos", args, 3)?;
            let pasos = value_to_f64(&args[0], "metrics.tokens_vistos: los pasos")?;
            let batch = value_to_f64(&args[1], "metrics.tokens_vistos: el batch")?;
            let largo = value_to_f64(&args[2], "metrics.tokens_vistos: el largo de secuencia")?;
            Ok(num(pasos * batch * largo))
        }
        "metrics.exact_match" => {
            expect_arity("metrics.exact_match", args, 2)?;
            let preds = expect_str_list(&args[0], "metrics.exact_match: las predicciones")?;
            let reals = expect_str_list(&args[1], "metrics.exact_match: las esperadas")?;
            check_same_len(preds.len(), reals.len(), "metrics.exact_match")?;
            if preds.is_empty() {
                return Err("metrics.exact_match: las listas estan vacias".to_string());
            }
            let hits = preds
                .iter()
                .zip(reals.iter())
                .filter(|(p, r)| p.trim() == r.trim())
                .count();
            Ok(num(hits as f64 / preds.len() as f64))
        }
        "metrics.accuracy_por_categoria" => {
            expect_arity("metrics.accuracy_por_categoria", args, 2)?;
            let cats = expect_str_list(&args[0], "metrics.accuracy_por_categoria: las categorias")?;
            let correct =
                expect_bool_list(&args[1], "metrics.accuracy_por_categoria: los aciertos")?;
            check_same_len(cats.len(), correct.len(), "metrics.accuracy_por_categoria")?;
            if cats.is_empty() {
                return Err("metrics.accuracy_por_categoria: las listas estan vacias".to_string());
            }
            let mut order: Vec<String> = Vec::new();
            let mut stats: HashMap<String, (usize, usize)> = HashMap::new();
            for (cat, ok) in cats.iter().zip(correct.iter()) {
                if !stats.contains_key(cat) {
                    order.push(cat.clone());
                }
                let entry = stats.entry(cat.clone()).or_default();
                entry.1 += 1;
                if *ok {
                    entry.0 += 1;
                }
            }
            let fields = order
                .iter()
                .map(|cat| {
                    let (hits, total) = stats[cat];
                    (cat.as_str(), num(hits as f64 / total as f64))
                })
                .collect();
            Ok(model(fields))
        }
        "metrics.accuracy_por_longitud" => {
            expect_arity("metrics.accuracy_por_longitud", args, 2)?;
            let lengths =
                expect_num_list(&args[0], "metrics.accuracy_por_longitud: las longitudes")?;
            let correct =
                expect_bool_list(&args[1], "metrics.accuracy_por_longitud: los aciertos")?;
            check_same_len(
                lengths.len(),
                correct.len(),
                "metrics.accuracy_por_longitud",
            )?;
            let bucket = |len: f64| -> usize {
                if len <= 10.0 {
                    0
                } else if len <= 30.0 {
                    1
                } else {
                    2
                }
            };
            let mut hits = [0usize; 3];
            let mut totals = [0usize; 3];
            for (len, ok) in lengths.iter().zip(correct.iter()) {
                let b = bucket(*len);
                totals[b] += 1;
                if *ok {
                    hits[b] += 1;
                }
            }
            let acc = |b: usize| -> f64 {
                if totals[b] == 0 {
                    0.0
                } else {
                    hits[b] as f64 / totals[b] as f64
                }
            };
            Ok(model(vec![
                ("corta", num(acc(0))),
                ("media", num(acc(1))),
                ("larga", num(acc(2))),
            ]))
        }
        "metrics.cer" | "metrics.wer" => {
            expect_arity(id, args, 2)?;
            let pred = expect_str(&args[0], id)?;
            let real = expect_str(&args[1], id)?;
            let rate = if id == "metrics.cer" {
                let pred_chars: Vec<char> = pred.chars().collect();
                let real_chars: Vec<char> = real.chars().collect();
                if real_chars.is_empty() {
                    if pred_chars.is_empty() {
                        0.0
                    } else {
                        1.0
                    }
                } else {
                    edit_distance(&pred_chars, &real_chars) as f64 / real_chars.len() as f64
                }
            } else {
                let pred_words = tokenize_words(&pred);
                let real_words = tokenize_words(&real);
                if real_words.is_empty() {
                    if pred_words.is_empty() {
                        0.0
                    } else {
                        1.0
                    }
                } else {
                    edit_distance(&pred_words, &real_words) as f64 / real_words.len() as f64
                }
            };
            Ok(num(rate))
        }
        "metrics.bleu" => {
            expect_arity("metrics.bleu", args, 2)?;
            let preds = expect_str_list(&args[0], "metrics.bleu: las predicciones")?;
            let refs = expect_str_list(&args[1], "metrics.bleu: las referencias")?;
            check_same_len(preds.len(), refs.len(), "metrics.bleu")?;
            if preds.is_empty() {
                return Err("metrics.bleu: las listas estan vacias".to_string());
            }
            let mut correct = [0usize; 4];
            let mut total = [0usize; 4];
            let mut pred_len = 0usize;
            let mut ref_len = 0usize;
            for (pred, real) in preds.iter().zip(refs.iter()) {
                let pw = tokenize_words(pred);
                let rw = tokenize_words(real);
                pred_len += pw.len();
                ref_len += rw.len();
                for n in 1..=4 {
                    let pred_ng = ngrams(&pw, n);
                    let ref_ng = ngrams(&rw, n);
                    total[n - 1] += pred_ng.len();
                    let mut ref_counts: HashMap<Vec<String>, usize> = HashMap::new();
                    for g in &ref_ng {
                        *ref_counts.entry(g.clone()).or_default() += 1;
                    }
                    let mut pred_counts: HashMap<Vec<String>, usize> = HashMap::new();
                    for g in &pred_ng {
                        *pred_counts.entry(g.clone()).or_default() += 1;
                    }
                    for (gram, count) in &pred_counts {
                        let allowed = ref_counts.get(gram).copied().unwrap_or(0);
                        correct[n - 1] += (*count).min(allowed);
                    }
                }
            }
            if pred_len == 0 {
                return Ok(num(0.0));
            }
            let mut log_sum = 0.0f64;
            for n in 0..4 {
                if total[n] == 0 || correct[n] == 0 {
                    return Ok(num(0.0));
                }
                log_sum += (correct[n] as f64 / total[n] as f64).ln();
            }
            let bp = if pred_len > ref_len {
                1.0
            } else {
                (1.0 - ref_len as f64 / pred_len as f64).exp()
            };
            Ok(num(bp * (log_sum / 4.0).exp()))
        }
        "metrics.rouge1" | "metrics.rouge_l" => {
            expect_arity(id, args, 2)?;
            let preds = expect_str_list(&args[0], id)?;
            let refs = expect_str_list(&args[1], id)?;
            check_same_len(preds.len(), refs.len(), id)?;
            if preds.is_empty() {
                return Err(format!("{}: las listas estan vacias", id));
            }
            let mut sum = 0.0f64;
            for (pred, real) in preds.iter().zip(refs.iter()) {
                let pw = tokenize_words(pred);
                let rw = tokenize_words(real);
                let overlap = if id == "metrics.rouge1" {
                    let mut ref_counts: HashMap<String, usize> = HashMap::new();
                    for w in &rw {
                        *ref_counts.entry(w.clone()).or_default() += 1;
                    }
                    let mut overlap = 0usize;
                    for w in &pw {
                        if let Some(count) = ref_counts.get_mut(w) {
                            if *count > 0 {
                                *count -= 1;
                                overlap += 1;
                            }
                        }
                    }
                    overlap
                } else {
                    lcs_len(&pw, &rw)
                };
                let f1 = if pw.is_empty() && rw.is_empty() {
                    1.0
                } else if pw.is_empty() || rw.is_empty() {
                    0.0
                } else {
                    let precision = overlap as f64 / pw.len() as f64;
                    let recall = overlap as f64 / rw.len() as f64;
                    if precision + recall == 0.0 {
                        0.0
                    } else {
                        2.0 * precision * recall / (precision + recall)
                    }
                };
                sum += f1;
            }
            Ok(num(sum / preds.len() as f64))
        }
        "metrics.palabras_validas" => {
            expect_arity("metrics.palabras_validas", args, 2)?;
            let text = expect_str(&args[0], "metrics.palabras_validas: el texto")?;
            let vocab = expect_str_list(&args[1], "metrics.palabras_validas: el vocabulario")?;
            let valid: HashSet<String> = vocab.iter().map(|w| w.to_lowercase()).collect();
            let words = tokenize_words(&text);
            if words.is_empty() {
                return Ok(num(0.0));
            }
            let hits = words
                .iter()
                .filter(|w| {
                    let clean = w
                        .trim_matches(|c: char| c.is_ascii_punctuation())
                        .to_lowercase();
                    valid.contains(&clean)
                })
                .count();
            Ok(num(hits as f64 / words.len() as f64))
        }
        "metrics.formato_correcto" => {
            expect_arity("metrics.formato_correcto", args, 2)?;
            let texts = expect_str_list(&args[0], "metrics.formato_correcto: las respuestas")?;
            let prefix = expect_str(&args[1], "metrics.formato_correcto: el prefijo")?;
            if texts.is_empty() {
                return Err("metrics.formato_correcto: la lista esta vacia".to_string());
            }
            let hits = texts
                .iter()
                .filter(|t| t.trim().starts_with(prefix.as_str()))
                .count();
            Ok(num(hits as f64 / texts.len() as f64))
        }
        "metrics.longitud_promedio" => {
            expect_arity("metrics.longitud_promedio", args, 1)?;
            let texts = expect_str_list(&args[0], "metrics.longitud_promedio")?;
            if texts.is_empty() {
                return Err("metrics.longitud_promedio: la lista esta vacia".to_string());
            }
            let total: usize = texts.iter().map(|t| t.chars().count()).sum();
            Ok(num(total as f64 / texts.len() as f64))
        }
        "metrics.porcentaje_al_limite" => {
            expect_arity("metrics.porcentaje_al_limite", args, 2)?;
            let texts = expect_str_list(&args[0], "metrics.porcentaje_al_limite: las respuestas")?;
            let limit = value_to_f64(&args[1], "metrics.porcentaje_al_limite: el limite")?;
            if texts.is_empty() {
                return Err("metrics.porcentaje_al_limite: la lista esta vacia".to_string());
            }
            let hits = texts
                .iter()
                .filter(|t| t.chars().count() as f64 >= limit)
                .count();
            Ok(num(hits as f64 / texts.len() as f64))
        }
        "metrics.tasa_repeticion" | "metrics.distinct1" | "metrics.distinct2" => {
            expect_arity(id, args, 1)?;
            let text = expect_str(&args[0], id)?;
            let words = tokenize_words(&text);
            let distinct_ratio = |n: usize| -> f64 {
                let grams = ngrams(&words, n);
                if grams.is_empty() {
                    return 0.0;
                }
                let unique: HashSet<Vec<String>> = grams.iter().cloned().collect();
                unique.len() as f64 / grams.len() as f64
            };
            let result = match id {
                "metrics.distinct1" => distinct_ratio(1),
                "metrics.distinct2" => distinct_ratio(2),
                _ => 1.0 - distinct_ratio(2),
            };
            Ok(num(result))
        }
        "metrics.tokens_por_caracter" => {
            expect_arity("metrics.tokens_por_caracter", args, 2)?;
            let tokens = value_to_f64(&args[0], "metrics.tokens_por_caracter: los tokens")?;
            let chars = value_to_f64(&args[1], "metrics.tokens_por_caracter: los caracteres")?;
            if chars <= 0.0 {
                return Err(
                    "metrics.tokens_por_caracter: los caracteres deben ser mayores que cero"
                        .to_string(),
                );
            }
            Ok(num(tokens / chars))
        }
        "metrics.porcentaje_desconocidos" => {
            expect_arity("metrics.porcentaje_desconocidos", args, 2)?;
            let ids = expect_num_list(&args[0], "metrics.porcentaje_desconocidos: los ids")?;
            let vocab = value_to_f64(&args[1], "metrics.porcentaje_desconocidos: el vocab_size")?;
            if ids.is_empty() {
                return Ok(num(0.0));
            }
            let unknown = ids.iter().filter(|&&id| id < 0.0 || id >= vocab).count();
            Ok(num(unknown as f64 / ids.len() as f64))
        }
        "metrics.tokens_por_ejemplo" => {
            expect_arity("metrics.tokens_por_ejemplo", args, 1)?;
            let lengths = expect_num_list(&args[0], "metrics.tokens_por_ejemplo")?;
            if lengths.is_empty() {
                return Err("metrics.tokens_por_ejemplo: la lista esta vacia".to_string());
            }
            let min = lengths.iter().cloned().fold(f64::INFINITY, f64::min);
            let max = lengths.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            Ok(model(vec![
                ("min", num(min)),
                ("max", num(max)),
                ("promedio", num(mean_of(&lengths))),
            ]))
        }
        "metrics.duplicados" => {
            expect_arity("metrics.duplicados", args, 1)?;
            let texts = expect_str_list(&args[0], "metrics.duplicados")?;
            let unique: HashSet<&String> = texts.iter().collect();
            Ok(model(vec![
                ("total", Value::Number(texts.len() as i64)),
                ("unicos", Value::Number(unique.len() as i64)),
                (
                    "duplicados",
                    Value::Number((texts.len() - unique.len()) as i64),
                ),
            ]))
        }
        "metrics.fuga" => {
            expect_arity("metrics.fuga", args, 2)?;
            let train = expect_str_list(&args[0], "metrics.fuga: train")?;
            let val = expect_str_list(&args[1], "metrics.fuga: val")?;
            let train_set: HashSet<&String> = train.iter().collect();
            let mut shared: HashSet<&String> = HashSet::new();
            let mut leaked = 0usize;
            for text in &val {
                if train_set.contains(text) {
                    leaked += 1;
                    shared.insert(text);
                }
            }
            let frac = if val.is_empty() {
                0.0
            } else {
                leaked as f64 / val.len() as f64
            };
            Ok(model(vec![
                ("en_ambos", Value::Number(shared.len() as i64)),
                ("fraccion_val", num(frac)),
            ]))
        }
        "metrics.distribucion_tokens" => {
            expect_arity("metrics.distribucion_tokens", args, 2)?;
            let ids = expect_num_list(&args[0], "metrics.distribucion_tokens: los ids")?;
            let vocab = expect_count(&args[1], "metrics.distribucion_tokens: el vocab_size")?;
            if vocab == 0 || vocab > 1_000_000 {
                return Err(
                    "metrics.distribucion_tokens: el vocab_size debe estar entre 1 y 1000000"
                        .to_string(),
                );
            }
            let mut counts = vec![0.0f64; vocab];
            for &id in &ids {
                if id < 0.0 || id >= vocab as f64 || id.fract() != 0.0 {
                    return Err(format!(
                        "metrics.distribucion_tokens: el id {} esta fuera del rango 0..{}",
                        id, vocab
                    ));
                }
                counts[id as usize] += 1.0;
            }
            let tensor = Tensor::new(counts, vec![vocab])
                .map_err(|e| format!("metrics.distribucion_tokens: {}", e))?;
            Ok(Value::Tensor(tensor))
        }
        "metrics.vocab_usado" => {
            expect_arity("metrics.vocab_usado", args, 1)?;
            let ids = expect_num_list(&args[0], "metrics.vocab_usado")?;
            let unique: HashSet<i64> = ids
                .iter()
                .map(|&id| {
                    if id.is_finite() && id.fract() == 0.0 && id.abs() < 9.0e15 {
                        id as i64
                    } else {
                        i64::MIN
                    }
                })
                .collect();
            Ok(Value::Number(unique.len() as i64))
        }
        "metrics.error_absoluto_medio" => {
            expect_arity("metrics.error_absoluto_medio", args, 2)?;
            let preds =
                expect_num_list(&args[0], "metrics.error_absoluto_medio: las predicciones")?;
            let reals =
                expect_num_list(&args[1], "metrics.error_absoluto_medio: los valores reales")?;
            check_same_len(preds.len(), reals.len(), "metrics.error_absoluto_medio")?;
            if preds.is_empty() {
                return Err("metrics.error_absoluto_medio: las listas estan vacias".to_string());
            }
            let mae: f64 = preds
                .iter()
                .zip(reals.iter())
                .map(|(p, r)| (p - r).abs())
                .sum::<f64>()
                / preds.len() as f64;
            Ok(num(mae))
        }
        "metrics.error_relativo_medio" => {
            expect_arity("metrics.error_relativo_medio", args, 2)?;
            let preds =
                expect_num_list(&args[0], "metrics.error_relativo_medio: las predicciones")?;
            let reals =
                expect_num_list(&args[1], "metrics.error_relativo_medio: los valores reales")?;
            check_same_len(preds.len(), reals.len(), "metrics.error_relativo_medio")?;
            if preds.is_empty() {
                return Err("metrics.error_relativo_medio: las listas estan vacias".to_string());
            }
            if reals.contains(&0.0) {
                return Err("metrics.error_relativo_medio: hay valores reales iguales a cero (division por cero)".to_string());
            }
            let mape: f64 = preds
                .iter()
                .zip(reals.iter())
                .map(|(p, r)| (p - r).abs() / r.abs())
                .sum::<f64>()
                / preds.len() as f64;
            Ok(num(mape))
        }
        "metrics.precision" => {
            expect_arity("metrics.precision", args, 2)?;
            let tp = value_to_f64(&args[0], "metrics.precision: tp")?;
            let fp = value_to_f64(&args[1], "metrics.precision: fp")?;
            if tp < 0.0 || fp < 0.0 {
                return Err(
                    "metrics.precision: tp y fp deben ser mayores o iguales que cero".to_string(),
                );
            }
            if tp + fp == 0.0 {
                return Ok(num(0.0));
            }
            Ok(num(tp / (tp + fp)))
        }
        "metrics.recall" => {
            expect_arity("metrics.recall", args, 2)?;
            let tp = value_to_f64(&args[0], "metrics.recall: tp")?;
            let fn_ = value_to_f64(&args[1], "metrics.recall: fn")?;
            if tp < 0.0 || fn_ < 0.0 {
                return Err(
                    "metrics.recall: tp y fn deben ser mayores o iguales que cero".to_string(),
                );
            }
            if tp + fn_ == 0.0 {
                return Ok(num(0.0));
            }
            Ok(num(tp / (tp + fn_)))
        }
        "metrics.f1" => {
            expect_arity("metrics.f1", args, 2)?;
            let p = value_to_f64(&args[0], "metrics.f1: la precision")?;
            let r = value_to_f64(&args[1], "metrics.f1: el recall")?;
            if p < 0.0 || r < 0.0 {
                return Err(
                    "metrics.f1: precision y recall deben ser mayores o iguales que cero"
                        .to_string(),
                );
            }
            if p + r == 0.0 {
                return Ok(num(0.0));
            }
            Ok(num(2.0 * p * r / (p + r)))
        }
        "metrics.metricas_clasificacion" => {
            expect_arity("metrics.metricas_clasificacion", args, 3)?;
            let preds =
                expect_value_list(&args[0], "metrics.metricas_clasificacion: las predicciones")?;
            let reals = expect_value_list(
                &args[1],
                "metrics.metricas_clasificacion: los valores reales",
            )?;
            check_same_len(preds.len(), reals.len(), "metrics.metricas_clasificacion")?;
            if preds.is_empty() {
                return Err("metrics.metricas_clasificacion: las listas estan vacias".to_string());
            }
            let positive = key_of(&args[2]);
            let (mut tp, mut fp, mut fn_, mut tn) = (0i64, 0i64, 0i64, 0i64);
            for (p, r) in preds.iter().zip(reals.iter()) {
                let pred_pos = key_of(p) == positive;
                let real_pos = key_of(r) == positive;
                match (pred_pos, real_pos) {
                    (true, true) => tp += 1,
                    (true, false) => fp += 1,
                    (false, true) => fn_ += 1,
                    (false, false) => tn += 1,
                }
            }
            let precision = if tp + fp == 0 {
                0.0
            } else {
                tp as f64 / (tp + fp) as f64
            };
            let recall = if tp + fn_ == 0 {
                0.0
            } else {
                tp as f64 / (tp + fn_) as f64
            };
            let f1 = if precision + recall == 0.0 {
                0.0
            } else {
                2.0 * precision * recall / (precision + recall)
            };
            let accuracy = (tp + tn) as f64 / preds.len() as f64;
            Ok(model(vec![
                ("precision", num(precision)),
                ("recall", num(recall)),
                ("f1", num(f1)),
                ("accuracy", num(accuracy)),
                ("tp", Value::Number(tp)),
                ("fp", Value::Number(fp)),
                ("fn", Value::Number(fn_)),
                ("tn", Value::Number(tn)),
            ]))
        }
        "metrics.matriz_confusion" => {
            expect_arity("metrics.matriz_confusion", args, 3)?;
            let preds = expect_value_list(&args[0], "metrics.matriz_confusion: las predicciones")?;
            let reals =
                expect_value_list(&args[1], "metrics.matriz_confusion: los valores reales")?;
            let labels_raw =
                expect_value_list(&args[2], "metrics.matriz_confusion: las etiquetas")?;
            check_same_len(preds.len(), reals.len(), "metrics.matriz_confusion")?;
            if labels_raw.is_empty() {
                return Err(
                    "metrics.matriz_confusion: la lista de etiquetas esta vacia".to_string()
                );
            }
            let labels: Vec<String> = labels_raw.iter().map(key_of).collect();
            let index_of = |key: &str| labels.iter().position(|l| l == key);
            let n = labels.len();
            let mut counts = vec![0.0f64; n * n];
            for (p, r) in preds.iter().zip(reals.iter()) {
                let (row, col) = match (index_of(&key_of(r)), index_of(&key_of(p))) {
                    (Some(row), Some(col)) => (row, col),
                    _ => {
                        return Err(format!(
                            "metrics.matriz_confusion: etiqueta fuera de la lista de etiquetas (real {}, predicho {})",
                            key_of(r),
                            key_of(p)
                        ))
                    }
                };
                counts[row * n + col] += 1.0;
            }
            let tensor = Tensor::new(counts, vec![n, n])
                .map_err(|e| format!("metrics.matriz_confusion: {}", e))?;
            Ok(Value::Tensor(tensor))
        }
        "metrics.precision_macro"
        | "metrics.recall_macro"
        | "metrics.f1_macro"
        | "metrics.metricas_macro" => {
            expect_arity(id, args, 1)?;
            let rows = expect_ranked(&args[0], id)?;
            let macro_row = macro_metrics(&rows).map_err(|e| format!("{}: {}", id, e))?;
            match id {
                "metrics.precision_macro" => Ok(num(row_of(&macro_row, "precision"))),
                "metrics.recall_macro" => Ok(num(row_of(&macro_row, "recall"))),
                "metrics.f1_macro" => Ok(num(row_of(&macro_row, "f1"))),
                _ => Ok(model(macro_row)),
            }
        }
        "metrics.f1_palabras" => {
            expect_arity("metrics.f1_palabras", args, 2)?;
            let pred = expect_str(&args[0], "metrics.f1_palabras: la prediccion")?;
            let real = expect_str(&args[1], "metrics.f1_palabras: la esperada")?;
            Ok(num(word_f1(&tokenize_words(&pred), &tokenize_words(&real))))
        }
        "metrics.f1_qa" => {
            expect_arity("metrics.f1_qa", args, 2)?;
            let preds = expect_str_list(&args[0], "metrics.f1_qa: las predicciones")?;
            let reals = expect_str_list(&args[1], "metrics.f1_qa: las esperadas")?;
            check_same_len(preds.len(), reals.len(), "metrics.f1_qa")?;
            if preds.is_empty() {
                return Err("metrics.f1_qa: las listas estan vacias".to_string());
            }
            let total: f64 = preds
                .iter()
                .zip(reals.iter())
                .map(|(p, r)| word_f1(&tokenize_words(p), &tokenize_words(r)))
                .sum();
            Ok(num(total / preds.len() as f64))
        }
        _ => Err(format!("Función de librería no encontrada: '{}'", id)),
    }
}

/// Promedios macro (media simple entre clases) desde una matriz de
/// confusión cuadrada (filas = clase real, columnas = predicha),
/// como la que devuelve `matriz_confusion`. Cada clase se trata
/// como positiva contra el resto (one-vs-rest): precisión de la
/// clase c = M[c][c] / suma de la columna c; recall = M[c][c] /
/// suma de la fila c; F1 armónico. Clase sin soporte ni predicción
/// cuenta 0 en precisión/recall (queda incluida en el promedio).
fn macro_metrics(rows: &[Vec<f64>]) -> Result<Vec<(&'static str, Value)>, String> {
    let n = rows.len();
    if n == 0 {
        return Err("la matriz esta vacia".to_string());
    }
    if rows.iter().any(|row| row.len() != n) {
        return Err(format!(
            "la matriz debe ser cuadrada ({} filas, pero alguna fila tiene otro largo)",
            n
        ));
    }
    if rows.iter().flatten().any(|v| !v.is_finite() || *v < 0.0) {
        return Err("la matriz no puede tener valores negativos ni no finitos".to_string());
    }
    let (mut sp, mut sr, mut sf) = (0.0f64, 0.0f64, 0.0f64);
    for c in 0..n {
        let tp = rows[c][c];
        let col_sum: f64 = (0..n).map(|r| rows[r][c]).sum();
        let row_sum: f64 = rows[c].iter().sum();
        let precision = if col_sum == 0.0 { 0.0 } else { tp / col_sum };
        let recall = if row_sum == 0.0 { 0.0 } else { tp / row_sum };
        let f1 = if precision + recall == 0.0 {
            0.0
        } else {
            2.0 * precision * recall / (precision + recall)
        };
        sp += precision;
        sr += recall;
        sf += f1;
    }
    let n_f = n as f64;
    Ok(vec![
        ("precision", num(sp / n_f)),
        ("recall", num(sr / n_f)),
        ("f1", num(sf / n_f)),
        ("clases", Value::Number(n as i64)),
    ])
}

fn row_of(fields: &[(&str, Value)], name: &str) -> f64 {
    fields
        .iter()
        .find(|(key, _)| *key == name)
        .map(|(_, value)| match value {
            Value::Decimal(d) => *d,
            Value::Number(n) => *n as f64,
            _ => 0.0,
        })
        .unwrap_or(0.0)
}

fn word_f1(pred: &[String], real: &[String]) -> f64 {
    if pred.is_empty() && real.is_empty() {
        return 1.0;
    }
    if pred.is_empty() || real.is_empty() {
        return 0.0;
    }
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for w in real {
        *counts.entry(w.as_str()).or_default() += 1;
    }
    let mut overlap = 0usize;
    for w in pred {
        if let Some(count) = counts.get_mut(w.as_str()) {
            if *count > 0 {
                *count -= 1;
                overlap += 1;
            }
        }
    }
    let precision = overlap as f64 / pred.len() as f64;
    let recall = overlap as f64 / real.len() as f64;
    if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    fn nums(list: &[f64]) -> Value {
        Value::List(list.iter().map(|&n| Value::Decimal(n)).collect())
    }

    fn strs(list: &[&str]) -> Value {
        Value::List(list.iter().map(|s| Value::Str(s.to_string())).collect())
    }

    fn call_num(id: &str, args: &[Value]) -> f64 {
        match call(id, args).unwrap() {
            Value::Decimal(d) => d,
            Value::Number(n) => n as f64,
            other => panic!("se esperaba numero, se obtuvo {}", other.type_name()),
        }
    }

    #[test]
    fn perdidas_y_aciertos() {
        // perplejidad y bits con loss = ln 2
        assert!(approx(
            call_num("metrics.perplejidad", &[num(std::f64::consts::LN_2)]),
            2.0
        ));
        assert!(approx(
            call_num("metrics.bits_por_caracter", &[num(std::f64::consts::LN_2)]),
            1.0
        ));
        assert!(approx(
            call_num(
                "metrics.bits_por_byte",
                &[
                    num(std::f64::consts::LN_2),
                    Value::Number(100),
                    Value::Number(50)
                ]
            ),
            2.0
        ));
        assert!(approx(call_num("metrics.gap", &[num(1.5), num(1.2)]), 0.3));
        assert!(approx(
            call_num("metrics.media", &[nums(&[1.0, 2.0, 3.0, 4.0])]),
            2.5
        ));
        assert!(approx(
            call_num(
                "metrics.promedio_ventana",
                &[nums(&[1.0, 2.0, 3.0, 4.0]), Value::Number(2)]
            ),
            3.5
        ));
        // accuracy y top-k
        assert!(approx(
            call_num(
                "metrics.accuracy",
                &[nums(&[1.0, 2.0, 3.0]), nums(&[1.0, 9.0, 3.0])]
            ),
            2.0 / 3.0
        ));
        let ranked = Value::List(vec![nums(&[5.0, 1.0, 2.0]), nums(&[7.0, 9.0, 8.0])]);
        assert!(approx(
            call_num(
                "metrics.accuracy_topk",
                &[ranked, nums(&[1.0, 9.0]), Value::Number(2)]
            ),
            1.0
        ));
        // entropía de [0.5, 0.5] = ln 2; de [1, 0] = 0
        assert!(approx(
            call_num("metrics.entropia", &[nums(&[0.5, 0.5])]),
            std::f64::consts::LN_2
        ));
        assert!(approx(
            call_num("metrics.entropia", &[nums(&[1.0, 0.0])]),
            0.0
        ));
        // mejor_val: mínimo en el paso (1-based) 3
        match call("metrics.mejor_val", &[nums(&[2.0, 1.5, 1.2, 1.8])]).unwrap() {
            Value::Model(fields) => {
                let get = |k: &str| fields.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
                assert!(approx(
                    value_to_f64(&get("valor").unwrap(), "t").unwrap(),
                    1.2
                ));
                assert_eq!(get("paso").unwrap(), Value::Number(3));
            }
            other => panic!("se esperaba Model, se obtuvo {}", other.type_name()),
        }
        assert!(call("metrics.perplejidad", &[num(1000.0)]).is_err());
        assert!(call("metrics.entropia", &[nums(&[1.5])]).is_err());
    }

    #[test]
    fn salud_y_rendimiento() {
        // varianza de [2,4,6] (media 4): (4+0+4)/3
        assert!(approx(
            call_num("metrics.varianza", &[nums(&[2.0, 4.0, 6.0])]),
            8.0 / 3.0
        ));
        assert!(approx(
            call_num("metrics.desviacion", &[nums(&[2.0, 4.0, 6.0])]),
            (8.0f64 / 3.0).sqrt()
        ));
        // pendiente de la recta y = 2x + 1
        assert!(approx(
            call_num("metrics.pendiente", &[nums(&[1.0, 3.0, 5.0, 7.0])]),
            2.0
        ));
        // explosiones: NaN e inf cuentan, el resto no
        let with_nan = Value::List(vec![
            Value::Decimal(1.0),
            Value::Decimal(f64::NAN),
            Value::Decimal(f64::INFINITY),
            Value::Decimal(2.0),
        ]);
        match call("metrics.contar_explosiones", &[with_nan]).unwrap() {
            Value::Number(n) => assert_eq!(n, 2),
            other => panic!("se esperaba Number, se obtuvo {}", other.type_name()),
        }
        // grad_norm sobre tensores planos [3,4] y [0,0] = 5
        let grads = || {
            Value::List(vec![
                Value::Tensor(Tensor::new(vec![3.0, 4.0], vec![2]).unwrap()),
                Value::Tensor(Tensor::new(vec![0.0], vec![1]).unwrap()),
            ])
        };
        assert!(approx(call_num("metrics.grad_norm", &[grads()]), 5.0));
        assert!(approx(call_num("metrics.norma_pesos", &[grads()]), 5.0));
        assert!(approx(
            call_num("metrics.norma_tras_clip", &[num(10.0), num(1.0)]),
            1.0
        ));
        assert!(approx(
            call_num(
                "metrics.porcentaje_clip",
                &[nums(&[0.5, 1.0, 2.0]), num(1.0)]
            ),
            1.0 / 3.0
        ));
        assert!(approx(
            call_num(
                "metrics.ratio_actualizacion",
                &[nums(&[0.3, 0.4]), nums(&[3.0, 4.0])]
            ),
            0.1
        ));
        // lr coseno en los extremos
        assert!(approx(
            call_num(
                "metrics.lr_cosine",
                &[num(0.1), Value::Number(0), Value::Number(100)]
            ),
            0.1
        ));
        assert!(approx(
            call_num(
                "metrics.lr_cosine",
                &[num(0.1), Value::Number(100), Value::Number(100)]
            ),
            0.0
        ));
        // lr por escalones: baja a la mitad cada 100 pasos
        assert!(approx(
            call_num(
                "metrics.lr_escalones",
                &[num(0.1), Value::Number(99), Value::Number(100), num(0.5)]
            ),
            0.1
        ));
        assert!(approx(
            call_num(
                "metrics.lr_escalones",
                &[num(0.1), Value::Number(100), Value::Number(100), num(0.5)]
            ),
            0.05
        ));
        assert!(approx(
            call_num(
                "metrics.lr_escalones",
                &[num(0.1), Value::Number(250), Value::Number(100), num(0.5)]
            ),
            0.025
        ));
        assert!(call(
            "metrics.lr_escalones",
            &[num(0.1), Value::Number(0), Value::Number(0), num(0.5)]
        )
        .is_err());
        // rendimiento
        assert!(approx(
            call_num(
                "metrics.eta",
                &[num(60.0), Value::Number(3), Value::Number(4)]
            ),
            20.0
        ));
        assert!(approx(
            call_num("metrics.flops", &[Value::Number(1000), Value::Number(10)]),
            60000.0
        ));
        assert!(approx(
            call_num(
                "metrics.epocas",
                &[Value::Number(100), Value::Number(8), Value::Number(200)]
            ),
            4.0
        ));
        assert!(approx(
            call_num(
                "metrics.tokens_vistos",
                &[Value::Number(10), Value::Number(8), Value::Number(64)]
            ),
            5120.0
        ));
        assert!(approx(
            call_num(
                "metrics.tokens_por_segundo",
                &[Value::Number(1000), num(2.5)]
            ),
            400.0
        ));
        // num_params y memoria de [[1,2],[3]] = 3 params, 24 bytes
        let params = || {
            Value::List(vec![
                Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2]).unwrap()),
                Value::Tensor(Tensor::new(vec![3.0], vec![1]).unwrap()),
            ])
        };
        match call("metrics.num_params", &[params()]).unwrap() {
            Value::Number(n) => assert_eq!(n, 3),
            other => panic!("se esperaba Number, se obtuvo {}", other.type_name()),
        }
        assert!(approx(
            call_num("metrics.memoria_params", &[params()]),
            24.0
        ));
    }

    #[test]
    fn eval_y_split() {
        // eval: logits perfectos [2,0]/[0,2] con targets [0,1]
        let logits = Value::Tensor(Tensor::new(vec![2.0, 0.0, 0.0, 2.0], vec![2, 2]).unwrap());
        let targets = Value::List(vec![Value::Number(0), Value::Number(1)]);
        match call("metrics.eval", &[logits, targets]).unwrap() {
            Value::Model(fields) => {
                let get = |key: &str| -> f64 {
                    fields
                        .iter()
                        .find(|(k, _)| k == key)
                        .and_then(|(_, v)| match v {
                            Value::Decimal(d) => Some(*d),
                            Value::Number(n) => Some(*n as f64),
                            _ => None,
                        })
                        .unwrap_or(f64::NAN)
                };
                // loss = -ln(e^2/(e^2+1)) ≈ 0.1269; accuracy 1; ppl = e^loss
                assert!(
                    approx(get("loss"), 0.1269280110429725),
                    "loss={}",
                    get("loss")
                );
                assert!(approx(get("accuracy"), 1.0));
                assert!(approx(get("perplejidad"), 1.1353352832366127));
                assert_eq!(get("n"), 2.0);
            }
            other => panic!("se esperaba Model, se obtuvo {}", other.type_name()),
        }
        // eval con target fuera de rango y con forma inválida: error claro
        let logits2 = Value::Tensor(Tensor::new(vec![1.0, 0.0], vec![1, 2]).unwrap());
        let bad = Value::List(vec![Value::Number(5)]);
        assert!(call("metrics.eval", &[logits2, bad]).is_err());
        let flat = Value::Tensor(Tensor::new(vec![1.0, 0.0], vec![2]).unwrap());
        let ok = Value::List(vec![Value::Number(0)]);
        assert!(call("metrics.eval", &[flat, ok]).is_err());

        // split: 10 elementos, 30% validación -> 7 train + 3 val, sin repetir
        let datos = Value::List((0i64..10).map(Value::Number).collect());
        let run_split = |seed: i64| -> (Vec<i64>, Vec<i64>) {
            match call(
                "metrics.split",
                &[datos.clone(), num(0.3), Value::Number(seed)],
            )
            .unwrap()
            {
                Value::Model(fields) => {
                    let list_of = |key: &str| -> Vec<i64> {
                        fields
                            .iter()
                            .find(|(k, _)| k == key)
                            .and_then(|(_, v)| match v {
                                Value::List(items) => Some(
                                    items
                                        .iter()
                                        .filter_map(|item| match item {
                                            Value::Number(n) => Some(*n),
                                            _ => None,
                                        })
                                        .collect(),
                                ),
                                _ => None,
                            })
                            .unwrap_or_default()
                    };
                    (list_of("train"), list_of("val"))
                }
                other => panic!("se esperaba Model, se obtuvo {}", other.type_name()),
            }
        };
        let (train, val) = run_split(42);
        assert_eq!(train.len(), 7);
        assert_eq!(val.len(), 3);
        let mut all: Vec<i64> = train.iter().chain(val.iter()).copied().collect();
        all.sort_unstable();
        assert_eq!(all, (0i64..10).collect::<Vec<_>>());
        // Misma semilla = mismo reparto
        assert_eq!(run_split(42), (train.clone(), val.clone()));
        // Un literal numérico es un tensor 1D en TensorLang: también reparte
        let datos_t =
            Value::Tensor(Tensor::new((0..10).map(|v| v as f64).collect(), vec![10]).unwrap());
        match call("metrics.split", &[datos_t, num(0.3), Value::Number(42)]).unwrap() {
            Value::Model(fields) => {
                let len_of = |key: &str| -> usize {
                    fields
                        .iter()
                        .find(|(k, _)| k == key)
                        .and_then(|(_, v)| match v {
                            Value::List(items) => Some(items.len()),
                            _ => None,
                        })
                        .unwrap_or(usize::MAX)
                };
                assert_eq!((len_of("train"), len_of("val")), (7, 3));
            }
            other => panic!("se esperaba Model, se obtuvo {}", other.type_name()),
        }
        // Fracción inválida y lista de 1: error claro
        assert!(call("metrics.split", &[datos, num(1.5)]).is_err());
        let uno = Value::List(vec![Value::Number(1)]);
        assert!(call("metrics.split", &[uno, num(0.5)]).is_err());
    }

    #[test]
    fn generacion_calidad() {
        // exact match con trim
        assert!(approx(
            call_num(
                "metrics.exact_match",
                &[strs(&["hola", " chau "]), strs(&["hola", "chau"])]
            ),
            1.0
        ));
        // CER: casa -> caza es 1 edición sobre 4 caracteres
        assert!(approx(
            call_num(
                "metrics.cer",
                &[
                    Value::Str("caza".to_string()),
                    Value::Str("casa".to_string())
                ]
            ),
            0.25
        ));
        // WER: "el gato" vs "el perro" = 1 de 2 (sobre la esperada)
        assert!(approx(
            call_num(
                "metrics.wer",
                &[
                    Value::Str("el perro".to_string()),
                    Value::Str("el gato".to_string())
                ]
            ),
            0.5
        ));
        // BLEU idéntico = 1; disjunto = 0
        assert!(approx(
            call_num(
                "metrics.bleu",
                &[
                    strs(&["el gato come pescado"]),
                    strs(&["el gato come pescado"])
                ]
            ),
            1.0
        ));
        assert!(approx(
            call_num(
                "metrics.bleu",
                &[strs(&["sol luna"]), strs(&["mar rio fin"])]
            ),
            0.0
        ));
        // ROUGE-1 y ROUGE-L idénticos = 1
        assert!(approx(
            call_num(
                "metrics.rouge1",
                &[strs(&["el gato duerme"]), strs(&["el gato duerme"])]
            ),
            1.0
        ));
        assert!(approx(
            call_num("metrics.rouge_l", &[strs(&["a b c d"]), strs(&["a b c d"])]),
            1.0
        ));
        // palabras válidas: 2 de 3 están en el vocabulario
        assert!(approx(
            call_num(
                "metrics.palabras_validas",
                &[
                    Value::Str("el gato vuela".to_string()),
                    strs(&["el", "gato", "corre"])
                ]
            ),
            2.0 / 3.0
        ));
        // formato correcto: 1 de 2 empieza con el prefijo
        assert!(approx(
            call_num(
                "metrics.formato_correcto",
                &[
                    strs(&["Asistente: hola", "hola"]),
                    Value::Str("Asistente:".to_string())
                ]
            ),
            0.5
        ));
        // repetición y diversidad
        assert!(approx(
            call_num(
                "metrics.tasa_repeticion",
                &[Value::Str("la la la".to_string())]
            ),
            0.5
        ));
        assert!(approx(
            call_num("metrics.distinct1", &[Value::Str("a b a c".to_string())]),
            0.75
        ));
        assert!(approx(
            call_num("metrics.distinct2", &[Value::Str("a b a b".to_string())]),
            2.0 / 3.0
        ));
        // accuracy por categoría y por longitud
        match call(
            "metrics.accuracy_por_categoria",
            &[
                strs(&["mates", "mates", "habla"]),
                expect_bool_list(
                    &Value::List(vec![
                        Value::Bool(true),
                        Value::Bool(false),
                        Value::Bool(true),
                    ]),
                    "t",
                )
                .map(|v| Value::List(v.into_iter().map(Value::Bool).collect()))
                .unwrap(),
            ],
        )
        .unwrap()
        {
            Value::Model(fields) => {
                let get = |k: &str| fields.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
                assert!(approx(
                    value_to_f64(&get("mates").unwrap(), "t").unwrap(),
                    0.5
                ));
                assert!(approx(
                    value_to_f64(&get("habla").unwrap(), "t").unwrap(),
                    1.0
                ));
            }
            other => panic!("se esperaba Model, se obtuvo {}", other.type_name()),
        }
        match call(
            "metrics.accuracy_por_longitud",
            &[
                nums(&[5.0, 20.0, 40.0]),
                Value::List(vec![
                    Value::Bool(true),
                    Value::Bool(false),
                    Value::Bool(true),
                ]),
            ],
        )
        .unwrap()
        {
            Value::Model(fields) => {
                let get = |k: &str| fields.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
                assert!(approx(
                    value_to_f64(&get("corta").unwrap(), "t").unwrap(),
                    1.0
                ));
                assert!(approx(
                    value_to_f64(&get("media").unwrap(), "t").unwrap(),
                    0.0
                ));
                assert!(approx(
                    value_to_f64(&get("larga").unwrap(), "t").unwrap(),
                    1.0
                ));
            }
            other => panic!("se esperaba Model, se obtuvo {}", other.type_name()),
        }
    }

    #[test]
    fn datos_y_clasificacion() {
        // tokens por ejemplo
        match call("metrics.tokens_por_ejemplo", &[nums(&[10.0, 20.0, 30.0])]).unwrap() {
            Value::Model(fields) => {
                let get = |k: &str| fields.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
                assert!(approx(
                    value_to_f64(&get("min").unwrap(), "t").unwrap(),
                    10.0
                ));
                assert!(approx(
                    value_to_f64(&get("max").unwrap(), "t").unwrap(),
                    30.0
                ));
                assert!(approx(
                    value_to_f64(&get("promedio").unwrap(), "t").unwrap(),
                    20.0
                ));
            }
            other => panic!("se esperaba Model, se obtuvo {}", other.type_name()),
        }
        // duplicados y fuga
        match call("metrics.duplicados", &[strs(&["a", "b", "a", "a"])]).unwrap() {
            Value::Model(fields) => {
                let get = |k: &str| fields.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
                assert_eq!(get("total").unwrap(), Value::Number(4));
                assert_eq!(get("unicos").unwrap(), Value::Number(2));
                assert_eq!(get("duplicados").unwrap(), Value::Number(2));
            }
            other => panic!("se esperaba Model, se obtuvo {}", other.type_name()),
        }
        match call("metrics.fuga", &[strs(&["a", "b"]), strs(&["a", "c", "b"])]).unwrap() {
            Value::Model(fields) => {
                let get = |k: &str| fields.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
                assert_eq!(get("en_ambos").unwrap(), Value::Number(2));
                assert!(approx(
                    value_to_f64(&get("fraccion_val").unwrap(), "t").unwrap(),
                    2.0 / 3.0
                ));
            }
            other => panic!("se esperaba Model, se obtuvo {}", other.type_name()),
        }
        // desconocidos con vocab 3: ids 0,1,5,2 -> 1/4
        assert!(approx(
            call_num(
                "metrics.porcentaje_desconocidos",
                &[nums(&[0.0, 1.0, 5.0, 2.0]), Value::Number(3)]
            ),
            0.25
        ));
        // clasificación binaria: tp=2, fp=1, fn=1, tn=1
        match call(
            "metrics.metricas_clasificacion",
            &[
                nums(&[1.0, 1.0, 0.0, 1.0, 0.0]),
                nums(&[1.0, 0.0, 1.0, 1.0, 0.0]),
                Value::Number(1),
            ],
        )
        .unwrap()
        {
            Value::Model(fields) => {
                let get = |k: &str| fields.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
                let num_of = |k: &str| match get(k).unwrap() {
                    Value::Decimal(d) => d,
                    Value::Number(n) => n as f64,
                    _ => panic!("campo {}", k),
                };
                assert!(approx(num_of("tp"), 2.0));
                assert!(approx(num_of("precision"), 2.0 / 3.0));
                assert!(approx(num_of("recall"), 2.0 / 3.0));
                assert!(approx(num_of("f1"), 2.0 / 3.0));
                assert!(approx(num_of("accuracy"), 0.6));
            }
            other => panic!("se esperaba Model, se obtuvo {}", other.type_name()),
        }
        // matriz de confusión 2x2: filas real, columnas predicho
        match call(
            "metrics.matriz_confusion",
            &[
                nums(&[0.0, 1.0, 1.0, 0.0]),
                nums(&[0.0, 1.0, 0.0, 0.0]),
                nums(&[0.0, 1.0]),
            ],
        )
        .unwrap()
        {
            Value::Tensor(tensor) => {
                assert_eq!(tensor.shape(), [2, 2]);
                // real 0: pred 0 dos veces, pred 1 una -> [2, 1]
                // real 1: pred 0 cero veces, pred 1 una -> [0, 1]
                assert_eq!(tensor.data(), &[2.0, 1.0, 0.0, 1.0]);
            }
            other => panic!("se esperaba Tensor, se obtuvo {}", other.type_name()),
        }
        // MAE y F1 de palabras
        assert!(approx(
            call_num(
                "metrics.error_absoluto_medio",
                &[nums(&[1.0, 2.0, 4.0]), nums(&[1.0, 1.0, 1.0])]
            ),
            4.0 / 3.0
        ));
        assert!(approx(
            call_num(
                "metrics.f1_palabras",
                &[
                    Value::Str("el gato duerme".to_string()),
                    Value::Str("el gato corre".to_string())
                ]
            ),
            2.0 / 3.0
        ));
        // errores
        assert!(call("metrics.accuracy", &[nums(&[1.0]), nums(&[1.0, 2.0])]).is_err());
        assert!(call("metrics.acosh", &[num(0.5)]).is_err());
        assert!(call(
            "metrics.distribucion_tokens",
            &[nums(&[9.0]), Value::Number(3)]
        )
        .is_err());
    }

    #[test]
    fn resolve_y_errores() {
        assert!(matches!(
            resolve_member("metrics", "perplejidad").unwrap(),
            Value::NativeFn(_)
        ));
        assert!(matches!(
            resolve_member("metrics", "bleu").unwrap(),
            Value::NativeFn(_)
        ));
        let error = resolve_member("metrics", "noexiste").unwrap_err();
        assert!(error.contains("no tiene 'noexiste'"), "{}", error);
        assert!(error.contains("perplejidad"), "{}", error);
    }
}
