//! Matemática pura de transformer sobre `Tensor` (sin `Value`).
//!
//! Todas las funciones trabajan con la API pública de `Tensor` y
//! devuelven errores en español con las formas involucradas.

use crate::tensor::{cast_vec, check_shape_limit, format_shape, ElemOp, Tensor, UnaryKind};

fn make(data: Vec<f64>, shape: Vec<usize>) -> Tensor {
    // Por construcción, `data.len()` siempre es el producto de `shape`.
    // Si esa invariante se rompiera, en debug lo caza el assert y en
    // release se degrada a un tensor valido en vez de crashear el proceso.
    let expected: usize = shape.iter().product();
    debug_assert_eq!(data.len(), expected, "forma del tensor inconsistente");
    let mut data = data;
    if data.len() != expected {
        data.resize(expected, 0.0);
    }
    Tensor::new(data, shape).unwrap_or_else(|_| Tensor::scalar(0.0))
}

/// Tabla de embeddings aleatoria, centrada y chica. Forma `[vocab, d]`.
pub fn embedding_table(vocab: usize, d: usize) -> Tensor {
    Tensor::rand(vec![vocab, d]).map(|v| (v - 0.5) * 0.1)
}

/// Codificación posicional sinusoidal clásica. Forma `[max_len, d]`.
pub fn positional_table(max_len: usize, d: usize) -> Tensor {
    let mut data = Vec::with_capacity(max_len * d);
    for pos in 0..max_len {
        for i in 0..d {
            let exponent = (2.0 * (i / 2) as f64) / d.max(1) as f64;
            let angle = pos as f64 / 10000f64.powf(exponent);
            if i % 2 == 0 {
                data.push(angle.sin());
            } else {
                data.push(angle.cos());
            }
        }
    }
    make(data, vec![max_len, d])
}

/// Busca las filas de `table` indicadas por `ids`.
/// `table` 2D `[vocab, d]`, `ids` 1D de enteros en rango -> `[len(ids), d]`.
pub fn embed(table: &Tensor, ids: &Tensor) -> Result<Tensor, String> {
    if table.ndim() != 2 {
        return Err(format!(
            "embed: la tabla debe ser 2D, pero se obtuvo la forma {}",
            format_shape(table.shape())
        ));
    }
    if ids.ndim() != 1 {
        return Err(format!(
            "embed: los ids deben ser 1D, pero se obtuvo la forma {}",
            format_shape(ids.shape())
        ));
    }
    let vocab = table.shape()[0];
    let d = table.shape()[1];
    check_shape_limit("embed", &[ids.data().len(), d])?;
    let table_data = table.data();
    let mut data = Vec::with_capacity(ids.data().len() * d);
    for value in ids.data() {
        if !value.is_finite() || value.fract() != 0.0 {
            return Err(format!(
                "embed: cada id debe ser un entero, pero se obtuvo {}",
                value
            ));
        }
        if *value < 0.0 || *value >= vocab as f64 {
            return Err(format!(
                "embed: id {} fuera de rango para la tabla de forma {}",
                *value as i64,
                format_shape(table.shape())
            ));
        }
        let row = *value as usize;
        data.extend_from_slice(&table_data[row * d..(row + 1) * d]);
    }
    Ok(make(data, vec![ids.data().len(), d]))
}

/// Peso de una capa lineal, forma `[out_features, in_features]`,
/// aleatorio centrado escalado ~ `sqrt(2 / (in + out))`.
pub fn linear_layer(in_features: usize, out_features: usize) -> Tensor {
    let scale = if in_features + out_features == 0 {
        0.0
    } else {
        (2.0 / (in_features + out_features) as f64).sqrt()
    };
    Tensor::rand(vec![out_features, in_features]).map(|v| (v - 0.5) * 2.0 * scale)
}

/// `x @ W.T (+ bias)` donde `W` es 2D `[out, in]`.
/// `x` puede ser 1D `[in]` o ND (la última dimensión es `in`); en ese
/// caso se aplica la lineal a cada vector del último eje y se restaura
/// la forma prefijo. `bias`, si está, se suma con broadcasting.
pub fn linear(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor, String> {
    if weight.ndim() != 2 {
        return Err(format!(
            "linear: el peso debe ser 2D, pero se obtuvo la forma {}",
            format_shape(weight.shape())
        ));
    }
    if x.ndim() == 0 {
        return Err(
            "linear: x debe tener al menos 1 dimensión, pero se obtuvo un escalar".to_string(),
        );
    }
    let in_features = weight.shape()[1];
    let x_last = x.shape()[x.ndim() - 1];
    if x_last != in_features {
        return Err(format!(
            "linear: las dimensiones no coinciden: x tiene forma {} y el peso forma {} (se esperaba un último eje de {} en x)",
            format_shape(x.shape()),
            format_shape(weight.shape()),
            in_features
        ));
    }
    let prefix: Vec<usize> = x.shape()[..x.ndim() - 1].to_vec();
    let rows: usize = prefix.iter().product();
    let x2d = x.reshape(&[rows as i64, in_features as i64])?;
    let mut y2d = x2d.matmul(&weight.transpose())?;
    if let Some(bias_tensor) = bias {
        y2d = y2d
            .elementwise(bias_tensor, ElemOp::Add)
            .map_err(|e| format!("linear: no se pudo sumar el bias: {}", e))?;
    }
    let mut out_shape = prefix;
    out_shape.push(weight.shape()[0]);
    let spec: Vec<i64> = out_shape.iter().map(|d| *d as i64).collect();
    // Si alguna dimensión es 0, `reshape` valida contra el producto;
    // la cantidad de elementos ya coincide por construcción.
    y2d.reshape(&spec)
}

/// Softmax estable (resta el máximo de cada fila) sobre el último eje.
pub fn softmax_last(x: &Tensor) -> Tensor {
    if x.ndim() == 0 {
        return Tensor::scalar(1.0).with_meta(
            x.dtype(),
            x.device(),
            crate::tensor::next_tensor_id(),
        );
    }
    let last = x.shape()[x.ndim() - 1];
    if last == 0 {
        return x.clone();
    }
    let rows = x.numel() / last;
    let result_id = crate::tensor::next_tensor_id();
    let result_key = if x.device() == crate::tensor::Device::Cuda {
        Some((result_id, 0))
    } else {
        None
    };
    if let Some(data) = crate::cuda::try_softmax(
        x.data(),
        rows,
        last,
        x.dtype(),
        x.device(),
        x.gpu_key(),
        result_key,
    ) {
        return make(cast_vec(data, x.dtype()), x.shape().to_vec()).with_meta(
            x.dtype(),
            x.device(),
            result_id,
        );
    }
    let mut data = Vec::with_capacity(x.numel());
    for chunk in x.data().chunks_exact(last) {
        let max = chunk
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, |a, b| a.max(b));
        let mut sum = 0.0f64;
        let mut exps = Vec::with_capacity(last);
        for v in chunk {
            let e = (v - max).exp();
            exps.push(e);
            sum += e;
        }
        for e in exps {
            data.push(e / sum);
        }
    }
    make(cast_vec(data, x.dtype()), x.shape().to_vec()).with_meta(x.dtype(), x.device(), result_id)
}

/// LayerNorm sobre el último eje, `eps = 1e-5`, sin parámetros afines.
pub const DEFAULT_LAYERNORM_EPS: f64 = 1e-5;

pub fn layernorm_last(x: &Tensor) -> Result<Tensor, String> {
    layernorm_last_eps(x, DEFAULT_LAYERNORM_EPS)
}

/// LayerNorm sobre el último eje con épsilon configurable:
/// `(x - media) / sqrt(varianza + eps)`, sin parámetros afines.
pub fn layernorm_last_eps(x: &Tensor, eps: f64) -> Result<Tensor, String> {
    if !eps.is_finite() || eps <= 0.0 {
        return Err(format!(
            "layernorm: eps debe ser un número positivo y finito, pero se recibió {}",
            eps
        ));
    }
    if x.ndim() == 0 {
        return Err(
            "layernorm: se esperaba un tensor con al menos 1 dimensión, pero se obtuvo un escalar"
                .to_string(),
        );
    }
    let last = x.shape()[x.ndim() - 1];
    if last == 0 {
        return Err(format!(
            "layernorm: el último eje no puede ser vacío en la forma {}",
            format_shape(x.shape())
        ));
    }
    let rows = x.numel() / last;
    let result_id = crate::tensor::next_tensor_id();
    let result_key = if x.device() == crate::tensor::Device::Cuda {
        Some((result_id, 0))
    } else {
        None
    };
    if let Some(data) = crate::cuda::try_layernorm(
        x.data(),
        rows,
        last,
        eps,
        x.dtype(),
        x.device(),
        x.gpu_key(),
        result_key,
    ) {
        return Ok(
            make(cast_vec(data, x.dtype()), x.shape().to_vec()).with_meta(
                x.dtype(),
                x.device(),
                result_id,
            ),
        );
    }
    let mut data = Vec::with_capacity(x.numel());
    for chunk in x.data().chunks_exact(last) {
        let mean = chunk.iter().sum::<f64>() / last as f64;
        let variance = chunk.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / last as f64;
        let denom = (variance + eps).sqrt();
        for v in chunk {
            data.push((v - mean) / denom);
        }
    }
    Ok(
        make(cast_vec(data, x.dtype()), x.shape().to_vec()).with_meta(
            x.dtype(),
            x.device(),
            result_id,
        ),
    )
}

/// LayerNorm afín sobre el último eje:
/// `gamma ⊙ LN(x) + beta`, con broadcast del último eje.
/// `gamma`/`beta` deben ser 1D del tamaño del último eje.
pub fn layernorm_affine(
    x: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    eps: f64,
) -> Result<Tensor, String> {
    let normalized = layernorm_last_eps(x, eps)?;
    let last = normalized.shape()[normalized.ndim() - 1];
    if gamma.ndim() != 1 || gamma.shape()[0] != last {
        return Err(format!(
            "layernorm_var: gamma debe ser 1D de {} elementos, pero la forma es {}",
            last,
            format_shape(gamma.shape())
        ));
    }
    if beta.ndim() != 1 || beta.shape()[0] != last {
        return Err(format!(
            "layernorm_var: beta debe ser 1D de {} elementos, pero la forma es {}",
            last,
            format_shape(beta.shape())
        ));
    }
    let mut data = Vec::with_capacity(normalized.numel());
    for (i, chunk) in normalized.data().chunks_exact(last).enumerate() {
        let _ = i;
        for (j, &v) in chunk.iter().enumerate() {
            data.push(v * gamma.data()[j] + beta.data()[j]);
        }
    }
    let mut shape = normalized.shape().to_vec();
    // chunks_exact cubre todo el tensor (numel es múltiplo de last).
    let _ = &mut shape;
    Ok(make(data, normalized.shape().to_vec()).with_meta(
        normalized.dtype(),
        normalized.device(),
        crate::tensor::next_tensor_id(),
    ))
}

/// Estadística por columna de un tensor 2D+ (reduce el eje 0):
/// devuelve (media, varianza poblacional) por columna del último eje.
pub fn batch_stats_columns(x: &Tensor) -> Result<(Vec<f64>, Vec<f64>), String> {
    if x.ndim() < 2 {
        return Err(format!(
            "batchnorm: se esperaba un tensor con al menos 2 dimensiones, pero la forma es {}",
            format_shape(x.shape())
        ));
    }
    let rows = x.shape()[0];
    let cols = x.shape()[1];
    if cols == 0 {
        return Err(format!(
            "batchnorm: el eje de columnas no puede ser vacío en la forma {}",
            format_shape(x.shape())
        ));
    }
    // Media/var por columna con strides reales (forma [filas, cols, ...]).
    let inner: usize = x.shape()[2..].iter().product();
    let mut mean = vec![0.0; cols];
    let mut sums = vec![0.0; cols];
    for r in 0..rows {
        for (c, sum) in sums.iter_mut().enumerate() {
            let base = (r * cols + c) * inner;
            for k in 0..inner {
                *sum += x.data()[base + k];
            }
        }
    }
    let denom = (rows * inner.max(1)) as f64;
    for s in sums.iter_mut() {
        *s /= denom;
    }
    mean = sums;
    let mut var = vec![0.0; cols];
    for r in 0..rows {
        for (c, acc) in var.iter_mut().enumerate() {
            let base = (r * cols + c) * inner;
            for k in 0..inner {
                let diff = x.data()[base + k] - mean[c];
                *acc += diff * diff;
            }
        }
    }
    for v in var.iter_mut() {
        *v /= denom;
    }
    Ok((mean, var))
}

/// BatchNorm (forward puro): normaliza por columna y aplica afín.
/// En entrenamiento usa la estadística del lote; en evaluación, las
/// estadísticas corridas dadas. `gamma`/`beta`/`media`/`var` son 1D
/// del tamaño del eje de columnas (shape[1]).
pub fn batchnorm_forward(
    x: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    run_mean: &Tensor,
    run_var: &Tensor,
    training: bool,
    eps: f64,
) -> Result<Tensor, String> {
    if !eps.is_finite() || eps <= 0.0 {
        return Err(format!(
            "batchnorm: eps debe ser un número positivo y finito, pero se recibió {}",
            eps
        ));
    }
    if x.ndim() < 2 {
        return Err(format!(
            "batchnorm: se esperaba un tensor con al menos 2 dimensiones, pero la forma es {}",
            format_shape(x.shape())
        ));
    }
    let cols = x.shape()[1];
    for (name, tensor) in [
        ("gamma", gamma),
        ("beta", beta),
        ("media_run", run_mean),
        ("var_run", run_var),
    ] {
        if tensor.ndim() != 1 || tensor.shape()[0] != cols {
            return Err(format!(
                "batchnorm: {} debe ser 1D de {} elementos, pero la forma es {}",
                name,
                cols,
                format_shape(tensor.shape())
            ));
        }
    }
    let (mean, var) = if training {
        batch_stats_columns(x)?
    } else {
        (run_mean.data().to_vec(), run_var.data().to_vec())
    };
    let inner: usize = x.shape()[2..].iter().product();
    let rows = x.shape()[0];
    let mut data = Vec::with_capacity(x.numel());
    for r in 0..rows {
        for c in 0..cols {
            let denom = (var[c] + eps).sqrt();
            let base = (r * cols + c) * inner;
            for k in 0..inner {
                let xn = (x.data()[base + k] - mean[c]) / denom;
                data.push(xn * gamma.data()[c] + beta.data()[c]);
            }
        }
    }
    Ok(make(data, x.shape().to_vec()).with_meta(
        x.dtype(),
        x.device(),
        crate::tensor::next_tensor_id(),
    ))
}

/// Máscara causal aditiva `[n, n]`: `0` en la diagonal y debajo,
/// `-1e9` arriba (posiciones futuras). Se suma a los scores antes del
/// softmax.
pub fn causal_mask(n: usize) -> Tensor {
    causal_mask_rect(n, n)
}

/// Máscara causal aditiva `[filas, columnas]`: la posición `i` puede
/// mirar `j <= i`; el resto queda en `-1e9`. Útil cuando q y k tienen
/// largos distintos.
pub fn causal_mask_rect(rows: usize, columns: usize) -> Tensor {
    const MASKED: f64 = -1.0e9;
    let mut data = Vec::with_capacity(rows * columns);
    for row in 0..rows {
        for col in 0..columns {
            data.push(if col <= row { 0.0 } else { MASKED });
        }
    }
    make(data, vec![rows, columns])
}

/// GELU con la aproximación tanh.
pub fn gelu(x: &Tensor) -> Tensor {
    x.unary_op(UnaryKind::Gelu)
}

/// ReLU elemento a elemento.
pub fn relu(x: &Tensor) -> Tensor {
    x.unary_op(UnaryKind::Relu)
}

/// Dropout clásico: apaga cada valor con probabilidad `p` (debe estar
/// en `[0, 1)`, validado por la librería) y reescala los que quedan
/// por `1/(1-p)` para conservar la esperanza. El azar sale de
/// `Tensor::rand`, así respeta la semilla global (`semilla(n)`).
pub fn dropout(x: &Tensor, p: f64) -> Tensor {
    debug_assert!((0.0..1.0).contains(&p), "dropout: p fuera de rango");
    if p <= 0.0 {
        return x.clone();
    }
    let mask = Tensor::rand(x.shape().to_vec());
    let scale = 1.0 / (1.0 - p);
    let data: Vec<f64> = x
        .data()
        .iter()
        .zip(mask.data())
        .map(|(v, u)| if *u >= p { v * scale } else { 0.0 })
        .collect();
    make(data, x.shape().to_vec()).to_dtype_device(x.dtype(), x.device())
}

/// Sigmoide elemento a elemento: `1 / (1 + exp(-x))`, estable.
pub fn sigmoid(x: &Tensor) -> Tensor {
    x.unary_op(UnaryKind::Sigmoid)
}

/// Valida formas de `attention`/`attention_causal` y devuelve `d_k`.
fn validate_attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<f64, String> {
    if q.ndim() != 2 || k.ndim() != 2 || v.ndim() != 2 {
        return Err(format!(
            "attention: q, k y v deben ser 2D, pero se obtuvo {}, {}, {}",
            format_shape(q.shape()),
            format_shape(k.shape()),
            format_shape(v.shape())
        ));
    }
    let d = q.shape()[1];
    if k.shape()[1] != d {
        return Err(format!(
            "attention: las dimensiones no coinciden: q tiene forma {} y k forma {} (el último eje debe coincidir)",
            format_shape(q.shape()),
            format_shape(k.shape())
        ));
    }
    if v.shape()[0] != k.shape()[0] {
        return Err(format!(
            "attention: las dimensiones no coinciden: k tiene forma {} y v forma {} (las filas de k y v deben coincidir)",
            format_shape(k.shape()),
            format_shape(v.shape())
        ));
    }
    if d == 0 {
        return Err(format!(
            "attention: la dimensión interna no puede ser 0 en q de forma {}",
            format_shape(q.shape())
        ));
    }
    Ok(d as f64)
}

/// Atención single-head 2D: `softmax(q @ k.T / sqrt(d)) @ v`.
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor, String> {
    let d = validate_attention(q, k, v)?;
    let scores = q.matmul(&k.transpose())?;
    let scale = d.sqrt();
    let scaled = scores.map(|s| s / scale);
    let weights = softmax_last(&scaled);
    weights.matmul(v)
}

/// Atención single-head causal 2D: como `attention`, pero cada fila `i`
/// solo puede atender columnas `j <= i` (máscara causal aditiva).
pub fn attention_causal(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor, String> {
    let d = validate_attention(q, k, v)?;
    let scores = q.matmul(&k.transpose())?;
    let scale = d.sqrt();
    let scaled = scores.map(|s| s / scale);
    let mask = causal_mask_rect(q.shape()[0], k.shape()[0]);
    let masked = scaled.elementwise(&mask, ElemOp::Add)?;
    let weights = softmax_last(&masked);
    weights.matmul(v)
}

/// Valida formas de `multihead_attention` y devuelve `(d_head, d_model)`.
fn validate_multihead(q: &Tensor, k: &Tensor, v: &Tensor, heads: usize) -> Result<usize, String> {
    if q.ndim() != 2 || k.ndim() != 2 || v.ndim() != 2 {
        return Err(format!(
            "multihead_attention: q, k y v deben ser 2D, pero se obtuvo {}, {}, {}",
            format_shape(q.shape()),
            format_shape(k.shape()),
            format_shape(v.shape())
        ));
    }
    let d_model = q.shape()[1];
    if k.shape()[1] != d_model || v.shape()[1] != d_model {
        return Err(format!(
            "multihead_attention: las dimensiones no coinciden: q {}, k {} y v {} (el último eje debe ser igual en los tres)",
            format_shape(q.shape()),
            format_shape(k.shape()),
            format_shape(v.shape())
        ));
    }
    if v.shape()[0] != k.shape()[0] {
        return Err(format!(
            "multihead_attention: las filas de k y v deben coincidir (k {} y v {})",
            format_shape(k.shape()),
            format_shape(v.shape())
        ));
    }
    if heads == 0 {
        return Err("multihead_attention: heads debe ser >= 1".to_string());
    }
    if d_model == 0 {
        return Err(format!(
            "multihead_attention: la dimensión del modelo no puede ser 0 (forma {})",
            format_shape(q.shape())
        ));
    }
    if !d_model.is_multiple_of(heads) {
        return Err(format!(
            "multihead_attention: d_model ({}) debe ser divisible por heads ({})",
            d_model, heads
        ));
    }
    check_shape_limit("multihead_attention", &[q.shape()[0], d_model])?;
    check_shape_limit("multihead_attention", &[heads, q.shape()[0], k.shape()[0]])?;
    Ok(d_model / heads)
}

/// Reordena `[seq, heads*d_head]` a `[heads, seq, d_head]` usando solo
/// reshape y transpose_last2 (operaciones ya diferenciables).
fn split_heads(x: &Tensor, heads: usize) -> Result<Tensor, String> {
    let seq = x.shape()[0];
    let d_model = x.shape()[1];
    let d_head = d_model / heads;
    let x3 = x.reshape(&[seq as i64, heads as i64, d_head as i64])?;
    let a = x3.transpose_last2()?; // [seq, d_head, heads]
    let b = a.reshape(&[(seq * d_head) as i64, heads as i64])?;
    let c = b.transpose_last2()?; // [heads, seq*d_head]
    c.reshape(&[heads as i64, seq as i64, d_head as i64])
}

/// Reordena `[heads, seq, d_head]` de vuelta a `[seq, heads*d_head]`.
fn merge_heads(y: &Tensor, heads: usize) -> Result<Tensor, String> {
    let seq = y.shape()[1];
    let d_head = y.shape()[2];
    let a = y.transpose_last2()?; // [heads, d_head, seq]
    let b = a.reshape(&[(heads * d_head) as i64, seq as i64])?;
    b.transpose_last2() // [seq, heads*d_head]
}

/// Atención multi-head 2D: `q, k, v` de forma `[seq, d_model]`,
/// `heads >= 1` y `d_model` divisible por `heads`.
/// Cada cabeza atiende en `d_head = d_model / heads` dimensiones y las
/// salidas se concatenan de nuevo a `[seq, d_model]`.
/// Con `causal = true` aplica la máscara causal sobre las posiciones.
pub fn multihead_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    heads: usize,
    causal: bool,
) -> Result<Tensor, String> {
    let d_head = validate_multihead(q, k, v, heads)?;
    let qh = split_heads(q, heads)?;
    let kh = split_heads(k, heads)?;
    let vh = split_heads(v, heads)?;
    let kh_t = kh.transpose_last2()?;
    let scores = qh.matmul(&kh_t)?;
    let scale = (d_head as f64).sqrt();
    let mut scaled = scores.map(|s| s / scale);
    if causal {
        let mask = causal_mask_rect(q.shape()[0], k.shape()[0]);
        scaled = scaled.elementwise(&mask, ElemOp::Add)?;
    }
    let weights = softmax_last(&scaled);
    let out = weights.matmul(&vh)?;
    merge_heads(&out, heads)
}

/// Bloque transformer con atención multi-head. Misma estructura post-norm
/// que `block`/`block_causal`: lineal q/k/v, atención multi-head, proyección
/// de salida, residual + layernorm, MLP gelu y residual + layernorm.
#[allow(clippy::too_many_arguments)]
pub fn block_multihead(
    x: &Tensor,
    wq: &Tensor,
    wk: &Tensor,
    wv: &Tensor,
    wo: &Tensor,
    w1: &Tensor,
    w2: &Tensor,
    heads: usize,
    causal: bool,
) -> Result<Tensor, String> {
    let q = linear(x, wq, None)?;
    let k = linear(x, wk, None)?;
    let v = linear(x, wv, None)?;
    let a = multihead_attention(&q, &k, &v, heads, causal)?;
    let attended = linear(&a, wo, None)?;
    let h = layernorm_last(&x.elementwise(&attended, ElemOp::Add)?)?;
    let hidden = gelu(&linear(&h, w1, None)?);
    let m = linear(&hidden, w2, None)?;
    layernorm_last(&h.elementwise(&m, ElemOp::Add)?)
}

/// Bloque transformer post-norm, sin biases:
/// `a = attention(x@wq.T, x@wk.T, x@wv.T)`;
/// `h = layernorm(x + a@wo.T)`;
/// `m = gelu(h@w1.T) @ w2.T`; `layernorm(h + m)`.
pub fn block(
    x: &Tensor,
    wq: &Tensor,
    wk: &Tensor,
    wv: &Tensor,
    wo: &Tensor,
    w1: &Tensor,
    w2: &Tensor,
) -> Result<Tensor, String> {
    block_impl(x, wq, wk, wv, wo, w1, w2, false)
}

/// Igual que `block`, pero con atención causal (cada posición solo ve
/// posiciones anteriores o iguales).
pub fn block_causal(
    x: &Tensor,
    wq: &Tensor,
    wk: &Tensor,
    wv: &Tensor,
    wo: &Tensor,
    w1: &Tensor,
    w2: &Tensor,
) -> Result<Tensor, String> {
    block_impl(x, wq, wk, wv, wo, w1, w2, true)
}

#[allow(clippy::too_many_arguments)]
fn block_impl(
    x: &Tensor,
    wq: &Tensor,
    wk: &Tensor,
    wv: &Tensor,
    wo: &Tensor,
    w1: &Tensor,
    w2: &Tensor,
    causal: bool,
) -> Result<Tensor, String> {
    let q = linear(x, wq, None)?;
    let k = linear(x, wk, None)?;
    let v = linear(x, wv, None)?;
    let a = if causal {
        attention_causal(&q, &k, &v)?
    } else {
        attention(&q, &k, &v)?
    };
    let attended = linear(&a, wo, None)?;
    let h = layernorm_last(&x.elementwise(&attended, ElemOp::Add)?)?;
    let hidden = gelu(&linear(&h, w1, None)?);
    let m = linear(&hidden, w2, None)?;
    layernorm_last(&h.elementwise(&m, ElemOp::Add)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_fila_suma_uno() {
        let x = Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap();
        let y = softmax_last(&x);
        assert_eq!(y.shape(), &[1, 3]);
        let sum: f64 = y.data().iter().sum();
        assert!((sum - 1.0).abs() < 1e-12, "suma = {}", sum);
    }

    #[test]
    fn positional_primera_fila() {
        let p = positional_table(4, 6);
        assert_eq!(p.shape(), &[4, 6]);
        let expected = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        for (got, want) in p.data()[..6].iter().zip(expected.iter()) {
            assert_eq!(got, want);
        }
    }

    #[test]
    fn attention_ceros_forma_de_v() {
        let q = Tensor::zeros(vec![2, 3]);
        let k = Tensor::zeros(vec![2, 3]);
        let v = Tensor::zeros(vec![2, 3]);
        let out = attention(&q, &k, &v).unwrap();
        assert_eq!(out.shape(), v.shape());
    }

    #[test]
    fn gelu_cero_y_relu() {
        let x = Tensor::new(vec![-1.0, 0.0, 2.0], vec![3]).unwrap();
        let g = gelu(&x);
        assert_eq!(g.data()[1], 0.0);
        let r = relu(&x);
        assert_eq!(r.data(), [0.0f64, 0.0, 2.0].as_slice());
    }

    #[test]
    fn attention_causal_ignora_el_futuro() {
        // Fila 0 solo se atiende a sí misma: su salida debe ser v[0].
        let q = Tensor::new(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]).unwrap();
        let k = q.clone();
        let v = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        let out = attention_causal(&q, &k, &v).unwrap();
        assert_eq!(out.shape(), &[2, 2]);
        assert!((out.data()[0] - 1.0).abs() < 1e-12);
        assert!((out.data()[1] - 2.0).abs() < 1e-12);
        // La segunda fila sí mezcla ambas posiciones (no es igual a v[1]).
        assert!((out.data()[2] - 3.0).abs() > 1e-6);
        let normal = attention(&q, &k, &v).unwrap();
        assert!((normal.data()[0] - out.data()[0]).abs() > 1e-6);
    }

    #[test]
    fn causal_mask_tiene_cero_abajo_y_castigo_arriba() {
        let mask = causal_mask(3);
        assert_eq!(mask.shape(), &[3, 3]);
        let rows = 3usize;
        for i in 0..rows {
            for j in 0..rows {
                let value = mask.data()[i * rows + j];
                if j <= i {
                    assert_eq!(value, 0.0, "({}, {})", i, j);
                } else {
                    assert!(value < -1e8, "({}, {}) = {}", i, j, value);
                }
            }
        }
        let rect = causal_mask_rect(2, 4);
        assert_eq!(rect.shape(), &[2, 4]);
        assert_eq!(rect.data()[0], 0.0);
        assert!(rect.data()[1] < -1e8);
    }

    #[test]
    fn layernorm_eps_configurable() {
        let x = Tensor::new(vec![1.0, 3.0], vec![2]).unwrap();
        let out = layernorm_last_eps(&x, 4.0).unwrap();
        // media = 2, varianza = 1, denom = sqrt(5)
        let expected = 1.0 / 5f64.sqrt();
        assert!((out.data()[0] + expected).abs() < 1e-12);
        assert!((out.data()[1] - expected).abs() < 1e-12);
        assert!(layernorm_last_eps(&x, 0.0).is_err());
        assert!(layernorm_last_eps(&x, f64::NAN).is_err());
    }

    #[test]
    fn block_causal_conserva_forma() {
        let x = Tensor::new(vec![0.2, -0.1, 0.5, 0.3, -0.4, 0.1, 0.0, 0.2], vec![2, 4]).unwrap();
        let wq = linear_layer(4, 4);
        let wk = linear_layer(4, 4);
        let wv = linear_layer(4, 4);
        let wo = linear_layer(4, 4);
        let w1 = linear_layer(4, 8);
        let w2 = linear_layer(8, 4);
        let out = block_causal(&x, &wq, &wk, &wv, &wo, &w1, &w2).unwrap();
        assert_eq!(out.shape(), &[2, 4]);
        let normal = block(&x, &wq, &wk, &wv, &wo, &w1, &w2).unwrap();
        assert_eq!(normal.shape(), &[2, 4]);
    }

    #[test]
    fn embed_y_linear_formas() {
        let table = positional_table(5, 4);
        let ids = Tensor::new(vec![0.0, 2.0], vec![2]).unwrap();
        let e = embed(&table, &ids).unwrap();
        assert_eq!(e.shape(), &[2, 4]);
        assert_eq!(e.data()[..4], table.data()[..4]);

        let w = linear_layer(4, 3);
        assert_eq!(w.shape(), &[3, 4]);
        let y = linear(&e, &w, None).unwrap();
        assert_eq!(y.shape(), &[2, 3]);
    }

    #[test]
    fn multihead_heads_uno_equivale_a_attention() {
        let q = Tensor::new(vec![1.0, 0.2, -0.3, 0.5, 0.4, -0.6, 0.1, 0.7], vec![2, 4]).unwrap();
        let k = Tensor::new(vec![0.3, -0.1, 0.2, 0.4, -0.5, 0.6, 0.1, -0.2], vec![2, 4]).unwrap();
        let v = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![2, 4]).unwrap();
        let single = multihead_attention(&q, &k, &v, 1, false).unwrap();
        let plain = attention(&q, &k, &v).unwrap();
        assert_eq!(single.shape(), plain.shape());
        for (a, b) in single.data().iter().zip(plain.data()) {
            assert!((a - b).abs() < 1e-12, "{} vs {}", a, b);
        }
        let single_causal = multihead_attention(&q, &k, &v, 1, true).unwrap();
        let plain_causal = attention_causal(&q, &k, &v).unwrap();
        for (a, b) in single_causal.data().iter().zip(plain_causal.data()) {
            assert!((a - b).abs() < 1e-12, "{} vs {}", a, b);
        }
        assert!(multihead_attention(&q, &k, &v, 0, false).is_err());
        assert!(multihead_attention(&q, &k, &v, 3, false).is_err());
    }

    #[test]
    fn multihead_dos_cabezas_valores_conocidos() {
        let q = Tensor::zeros(vec![2, 4]);
        let v = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![2, 4]).unwrap();
        let out = multihead_attention(&q, &q, &v, 2, false).unwrap();
        assert_eq!(out.shape(), &[2, 4]);
        assert_eq!(
            out.data(),
            [3.0, 4.0, 5.0, 6.0, 3.0, 4.0, 5.0, 6.0].as_slice()
        );
        let causal = multihead_attention(&q, &q, &v, 2, true).unwrap();
        assert_eq!(
            causal.data(),
            [1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 5.0, 6.0].as_slice()
        );
    }

    #[test]
    fn block_multihead_heads_uno_equivale_a_block() {
        let x = Tensor::new(vec![0.2, -0.1, 0.5, 0.3, -0.4, 0.1, 0.0, 0.2], vec![2, 4]).unwrap();
        let wq = linear_layer(4, 4);
        let wk = linear_layer(4, 4);
        let wv = linear_layer(4, 4);
        let wo = linear_layer(4, 4);
        let w1 = linear_layer(4, 8);
        let w2 = linear_layer(8, 4);
        let plain = block(&x, &wq, &wk, &wv, &wo, &w1, &w2).unwrap();
        let multi = block_multihead(&x, &wq, &wk, &wv, &wo, &w1, &w2, 1, false).unwrap();
        assert_eq!(plain.shape(), multi.shape());
        for (a, b) in plain.data().iter().zip(multi.data()) {
            assert!((a - b).abs() < 1e-10, "{} vs {}", a, b);
        }
        let plain_causal = block_causal(&x, &wq, &wk, &wv, &wo, &w1, &w2).unwrap();
        let multi_causal = block_multihead(&x, &wq, &wk, &wv, &wo, &w1, &w2, 1, true).unwrap();
        for (a, b) in plain_causal.data().iter().zip(multi_causal.data()) {
            assert!((a - b).abs() < 1e-10, "{} vs {}", a, b);
        }
        let two_heads = block_multihead(&x, &wq, &wk, &wv, &wo, &w1, &w2, 2, false).unwrap();
        assert_eq!(two_heads.shape(), &[2, 4]);
    }
}
