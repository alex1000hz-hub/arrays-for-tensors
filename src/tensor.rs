use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Precisión de los valores de un tensor. Los datos se guardan siempre
/// como f64 en el host; un tensor `F32` tiene cada valor redondeado a
/// precisión simple (lo que calcula el kernel f32 en GPU, y lo que
/// calcula la CPU si no hay GPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F64,
    F32,
}

impl DType {
    pub fn name(self) -> &'static str {
        match self {
            DType::F64 => "f64",
            DType::F32 => "f32",
        }
    }

    pub fn cast(self, value: f64) -> f64 {
        match self {
            DType::F64 => value,
            DType::F32 => value as f32 as f64,
        }
    }
}

/// Dónde "vive" un tensor a efectos de despacho: `Cuda` fuerza las ops
/// en GPU (y habilita la caché de buffers del backend); `Cpu` usa el
/// umbral de tamaño de siempre. Mezclar dispositivos en una op es
/// error claro. Los datos del host siempre están (la caché de GPU
/// evita re-subirlos entre ops cuando se usa `.to("cuda")`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Cuda,
}

impl Device {
    pub fn name(self) -> &'static str {
        match self {
            Device::Cpu => "cpu",
            Device::Cuda => "cuda",
        }
    }
}

static NEXT_TENSOR_ID: AtomicU64 = AtomicU64::new(1);

/// Id único de tensor (0 = sin identidad, sin caché de GPU).
pub fn next_tensor_id() -> u64 {
    NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed)
}

#[derive(Debug, Clone)]
pub struct Tensor {
    data: Vec<f64>,
    shape: Vec<usize>,
    dtype: DType,
    device: Device,
    id: u64,
    version: u32,
}

/// La igualdad compara valores + forma + dtype + dispositivo, no la
/// identidad interna (id/version): dos tensores recién creados con los
/// mismos datos sí son iguales.
impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        self.data == other.data
            && self.shape == other.shape
            && self.dtype == other.dtype
            && self.device == other.device
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ElemOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

/// Operaciones unarias con kernel en GPU (`tl_unary`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UnaryKind {
    Neg,
    Abs,
    Relu,
    Gelu,
    Sqrt,
    Exp,
    Log,
    Sigmoid,
}

/// Sigmoide estable: para x muy negativo `exp(-x)` desborda a inf.
pub fn sigmoid_scalar(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let e = value.exp();
        e / (1.0 + e)
    }
}

fn apply_unary(kind: UnaryKind, value: f64) -> f64 {
    match kind {
        UnaryKind::Neg => -value,
        UnaryKind::Abs => value.abs(),
        UnaryKind::Relu => {
            if value > 0.0 {
                value
            } else {
                0.0
            }
        }
        UnaryKind::Gelu => {
            let c = (2.0 / std::f64::consts::PI).sqrt();
            0.5 * value * (1.0 + (c * (value + 0.044715 * value * value * value)).tanh())
        }
        UnaryKind::Sqrt => value.sqrt(),
        UnaryKind::Exp => value.exp(),
        UnaryKind::Log => value.ln(),
        UnaryKind::Sigmoid => sigmoid_scalar(value),
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReduceKind {
    Sum,
    Mean,
    Min,
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Selection {
    Index(usize),
    Slice { start: usize, len: usize, step: i64 },
}

/// Dtype resultante de una operación binaria: f32 si algún operando
/// es f32 (así alcanza con convertir los tensores que van a la GPU).
pub fn promote_dtype(a: DType, b: DType) -> DType {
    if a == DType::F32 || b == DType::F32 {
        DType::F32
    } else {
        DType::F64
    }
}

pub(crate) fn cast_vec(data: Vec<f64>, dtype: DType) -> Vec<f64> {
    if dtype == DType::F64 {
        return data;
    }
    data.into_iter().map(|v| dtype.cast(v)).collect()
}

fn device_mix_error() -> String {
    "No se pueden mezclar tensores en CPU y CUDA en una operación: \
     igualá los dispositivos con .to(\"cuda\") o .cpu()"
        .to_string()
}

fn apply_elem(op: ElemOp, left: f64, right: f64) -> Result<f64, String> {
    match op {
        ElemOp::Add => Ok(left + right),
        ElemOp::Sub => Ok(left - right),
        ElemOp::Mul => Ok(left * right),
        ElemOp::Div => {
            if right == 0.0 {
                return Err("División por cero en un tensor".to_string());
            }
            Ok(left / right)
        }
        ElemOp::Pow => {
            if left == 0.0 && right < 0.0 {
                return Err("No se puede elevar 0 a una potencia negativa".to_string());
            }
            let v = left.powf(right);
            if v.is_nan() {
                return Err("Potencia inválida (resultado no numérico)".to_string());
            }
            Ok(v)
        }
    }
}

pub fn format_shape(shape: &[usize]) -> String {
    let parts: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    format!("[{}]", parts.join(", "))
}

/// Máximo de elementos que un tensor puede tener (10 millones, ~80 MB en
/// f64). Evita que una entrada pequeña como `zeros(5000, 5000)` intente
/// reservar memoria sin control.
pub const MAX_TENSOR_ELEMENTS: usize = 10_000_000;

/// Máximo de dimensiones de un tensor (mismo criterio que la
/// profundidad máxima de lista, 100): evita formas absurdas como
/// un tensor de 1000 dimensiones construido anidando literales.
pub const MAX_TENSOR_DIMS: usize = 100;

/// Valida que el producto de `shape` no desborde ni supere
/// [`MAX_TENSOR_ELEMENTS`], y que la cantidad de dimensiones no supere
/// [`MAX_TENSOR_DIMS`]. El mensaje empieza con `func` para que el
/// usuario sepa qué llamada falló.
pub fn check_shape_limit(func: &str, shape: &[usize]) -> Result<(), String> {
    if shape.len() > MAX_TENSOR_DIMS {
        return Err(format!(
            "{}: demasiadas dimensiones ({}; máximo {})",
            func,
            shape.len(),
            MAX_TENSOR_DIMS
        ));
    }
    let mut total: usize = 1;
    for &dim in shape {
        // Una dimensión individual también se acota: `[0, enormes]` tiene
        // producto 0, pero luego rompería productos/índices en otras ops.
        if dim > MAX_TENSOR_ELEMENTS {
            return Err(format!(
                "{}: dimensiones demasiado grandes (una dimensión es {}; máximo {})",
                func, dim, MAX_TENSOR_ELEMENTS
            ));
        }
        total = total.checked_mul(dim).ok_or_else(|| {
            format!(
                "{}: las dimensiones se desbordan; usá tamaños más chicos",
                func
            )
        })?;
    }
    if total > MAX_TENSOR_ELEMENTS {
        return Err(format!(
            "{}: dimensiones demasiado grandes ({} elementos, máximo {})",
            func, total, MAX_TENSOR_ELEMENTS
        ));
    }
    Ok(())
}

fn product(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut result = vec![0usize; shape.len()];
    let mut acc = 1usize;
    for i in (0..shape.len()).rev() {
        result[i] = acc;
        acc *= shape[i];
    }
    result
}

fn unravel(mut flat: usize, shape: &[usize]) -> Vec<usize> {
    let mut index = vec![0usize; shape.len()];
    for i in (0..shape.len()).rev() {
        if shape[i] == 0 {
            index[i] = 0;
        } else {
            index[i] = flat % shape[i];
            flat /= shape[i];
        }
    }
    index
}

/// Modo de broadcasting acelerable por GPU, si aplica (ver `cuda::ElemMode`).
fn elem_mode(a: &Tensor, b: &Tensor) -> Option<(crate::cuda::ElemMode, usize)> {
    use crate::cuda::ElemMode;
    if a.shape == b.shape {
        return Some((ElemMode::Same, 0));
    }
    if a.data.len() == 1 {
        return Some((ElemMode::LeftScalar, 0));
    }
    if b.data.len() == 1 {
        return Some((ElemMode::RightScalar, 0));
    }
    if let Some(&last) = a.shape.last() {
        if last > 0 && b.data.len() == last {
            return Some((ElemMode::RightRow, last));
        }
    }
    if let Some(&last) = b.shape.last() {
        if last > 0 && a.data.len() == last {
            return Some((ElemMode::LeftRow, last));
        }
    }
    None
}

fn flat_index(index: &[usize], strides: &[usize]) -> usize {
    index.iter().zip(strides.iter()).map(|(i, s)| i * s).sum()
}

/// Estado del generador global cuando el programa fija una semilla
/// (`semilla(n)` / `seed(n)` en el lenguaje). Sin semilla, cada
/// llamada a `rand`/`randn` siembra desde el reloj, como hasta 1.5.x.
static RNG_STATE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static RNG_SEEDED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Fija la semilla del generador global: misma semilla => misma
/// secuencia de `rand`/`randn` (y de todo lo que cuelga de
/// `Tensor::rand`: dropout, pesos de capas). Los bits del entero se
/// mezclan con una constante para que semillas chicas (0, 1, 42...)
/// no arranquen el xorshift en un estado pobre.
pub fn seed_rng(seed: u64) {
    use std::sync::atomic::Ordering;
    let mut state = seed ^ 0x9E3779B97F4A7C15;
    if state == 0 {
        state = 0x2545F4914F6CDD1D;
    }
    RNG_STATE.store(state, Ordering::SeqCst);
    RNG_SEEDED.store(true, Ordering::SeqCst);
}

fn xorshift64star(state: &mut u64) -> u64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(0x2545F4914F6CDD1D)
}

fn rand_values(count: usize) -> Vec<f64> {
    use std::sync::atomic::Ordering;
    let mut data = Vec::with_capacity(count);
    if RNG_SEEDED.load(Ordering::SeqCst) {
        // Secuencia global compartida: las llamadas avanzan el mismo
        // estado (el CAS lo hace seguro en cualquier contexto).
        for _ in 0..count {
            let mut prev = RNG_STATE.load(Ordering::SeqCst);
            loop {
                let mut state = prev;
                let x = xorshift64star(&mut state);
                match RNG_STATE.compare_exchange_weak(
                    prev,
                    state,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) => {
                        data.push(((x >> 11) as f64) / ((1u64 << 53) as f64));
                        break;
                    }
                    Err(actual) => prev = actual,
                }
            }
        }
        return data;
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut state = nanos ^ ((std::process::id() as u64) << 32) ^ 0x9E3779B97F4A7C15;
    if state == 0 {
        state = 0x2545F4914F6CDD1D;
    }
    for _ in 0..count {
        let x = xorshift64star(&mut state);
        data.push(((x >> 11) as f64) / ((1u64 << 53) as f64));
    }
    data
}

impl Tensor {
    pub fn new(data: Vec<f64>, shape: Vec<usize>) -> Result<Tensor, String> {
        if data.len() > MAX_TENSOR_ELEMENTS {
            return Err(format!(
                "tensor: demasiados elementos ({}; máximo {})",
                data.len(),
                MAX_TENSOR_ELEMENTS
            ));
        }
        check_shape_limit("tensor", &shape)?;
        let expected = product(&shape);
        if expected != data.len() {
            return Err(format!(
                "Los datos ({} valores) no coinciden con la forma {} ({} valores)",
                data.len(),
                format_shape(&shape),
                expected
            ));
        }
        Ok(Tensor {
            dtype: crate::tensor::DType::F64,
            device: crate::tensor::Device::Cpu,
            id: next_tensor_id(),
            version: 0,
            data,
            shape,
        })
    }

    pub fn scalar(value: f64) -> Tensor {
        Tensor {
            dtype: crate::tensor::DType::F64,
            device: crate::tensor::Device::Cpu,
            id: next_tensor_id(),
            version: 0,

            data: vec![value],
            shape: Vec::new(),
        }
    }

    pub fn zeros(shape: Vec<usize>) -> Tensor {
        let n = product(&shape);
        Tensor {
            dtype: crate::tensor::DType::F64,
            device: crate::tensor::Device::Cpu,
            id: next_tensor_id(),
            version: 0,

            data: vec![0.0; n],
            shape,
        }
    }

    pub fn ones(shape: Vec<usize>) -> Tensor {
        let n = product(&shape);
        Tensor {
            dtype: crate::tensor::DType::F64,
            device: crate::tensor::Device::Cpu,
            id: next_tensor_id(),
            version: 0,

            data: vec![1.0; n],
            shape,
        }
    }

    pub fn eye(n: usize) -> Tensor {
        let mut data = vec![0.0; n * n];
        for i in 0..n {
            data[i * n + i] = 1.0;
        }
        Tensor {
            dtype: crate::tensor::DType::F64,
            device: crate::tensor::Device::Cpu,
            id: next_tensor_id(),
            version: 0,

            data,
            shape: vec![n, n],
        }
    }

    pub fn rand(shape: Vec<usize>) -> Tensor {
        let n = product(&shape);
        Tensor {
            dtype: crate::tensor::DType::F64,
            device: crate::tensor::Device::Cpu,
            id: next_tensor_id(),
            version: 0,

            data: rand_values(n),
            shape,
        }
    }

    /// Normales (0, 1) por Box-Muller sobre el mismo generador.
    pub fn randn(shape: Vec<usize>) -> Tensor {
        let n = product(&shape);
        let uniforms = rand_values(2 * n.div_ceil(2));
        let mut data = Vec::with_capacity(n);
        let mut i = 0;
        while data.len() < n {
            let u1 = 1.0 - uniforms[i]; // (0, 1]
            let u2 = uniforms[i + 1];
            i += 2;
            let radius = (-2.0 * u1.ln()).sqrt();
            let angle = 2.0 * std::f64::consts::PI * u2;
            data.push(radius * angle.cos());
            if data.len() < n {
                data.push(radius * angle.sin());
            }
        }
        Tensor {
            dtype: crate::tensor::DType::F64,
            device: crate::tensor::Device::Cpu,
            id: next_tensor_id(),
            version: 0,
            data,
            shape,
        }
    }

    pub fn arange(start: f64, end: f64, step: f64) -> Result<Tensor, String> {
        if step == 0.0 {
            return Err("arange: el paso no puede ser 0".to_string());
        }
        let mut data = Vec::new();
        let mut value = start;
        let mut guard = 0usize;
        while (step > 0.0 && value < end) || (step < 0.0 && value > end) {
            if data.len() >= MAX_TENSOR_ELEMENTS {
                return Err(format!(
                    "arange: demasiados elementos (máximo {})",
                    MAX_TENSOR_ELEMENTS
                ));
            }
            data.push(value);
            value += step;
            guard += 1;
            if guard > MAX_TENSOR_ELEMENTS {
                return Err("arange: demasiados elementos".to_string());
            }
        }
        let len = data.len();
        Ok(Tensor {
            dtype: crate::tensor::DType::F64,
            device: crate::tensor::Device::Cpu,
            id: next_tensor_id(),
            version: 0,

            data,
            shape: vec![len],
        })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn data(&self) -> &[f64] {
        &self.data
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Identidad + versión para la caché de buffers de GPU
    /// (la versión cambia cuando el tensor se muta in-place).
    pub(crate) fn cache_key(&self) -> Option<(u64, u32)> {
        if self.id == 0 {
            None
        } else {
            Some((self.id, self.version))
        }
    }

    /// Clave de caché de GPU solo si el tensor vive en CUDA.
    pub(crate) fn gpu_key(&self) -> Option<(u64, u32)> {
        if self.device == Device::Cuda {
            self.cache_key()
        } else {
            None
        }
    }

    /// Sella dtype/dispositivo/id sobre un tensor recién calculado
    /// (resultados de ops en otros módulos, p. ej. transformer).
    pub fn with_meta(mut self, dtype: DType, device: Device, id: u64) -> Tensor {
        self.dtype = dtype;
        self.device = device;
        self.id = id;
        self.version = 0;
        self
    }

    /// Copia con otro dtype y/o dispositivo (`.to(f32)`, `.to("cuda")`,
    /// `.cpu()`): los valores se redondean a f32 si el destino es F32.
    pub fn to_dtype_device(&self, dtype: DType, device: Device) -> Tensor {
        Tensor {
            data: self.data.iter().map(|v| dtype.cast(*v)).collect(),
            shape: self.shape.clone(),
            dtype,
            device,
            id: self.id,
            version: self.version,
        }
    }

    /// Operación unaria con despacho a GPU cuando aplica (kernel
    /// `tl_unary`); si no, el mismo cálculo en CPU. Conserva
    /// dtype/dispositivo del origen.
    pub fn unary_op(&self, kind: UnaryKind) -> Tensor {
        let result_id = next_tensor_id();
        let result_key = if self.device == Device::Cuda {
            Some((result_id, 0))
        } else {
            None
        };
        if let Some(data) = crate::cuda::try_unary(
            &self.data,
            kind,
            self.dtype,
            self.device,
            self.cache_key(),
            result_key,
        ) {
            return Tensor {
                data,
                shape: self.shape.clone(),
                dtype: self.dtype,
                device: self.device,
                id: result_id,
                version: 0,
            };
        }
        let mut data: Vec<f64> = self.data.iter().map(|v| apply_unary(kind, *v)).collect();
        if self.dtype == DType::F32 {
            for value in &mut data {
                *value = DType::F32.cast(*value);
            }
        }
        Tensor {
            data,
            shape: self.shape.clone(),
            dtype: self.dtype,
            device: self.device,
            id: result_id,
            version: 0,
        }
    }

    pub fn sigmoid(&self) -> Tensor {
        self.unary_op(UnaryKind::Sigmoid)
    }

    fn get(&self, index: &[usize]) -> f64 {
        self.data[flat_index(index, &strides(&self.shape))]
    }

    pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, String> {
        let ndim = a.len().max(b.len());
        let mut result = vec![0usize; ndim];
        for i in 0..ndim {
            let da = if i + a.len() >= ndim {
                a[i + a.len() - ndim]
            } else {
                1
            };
            let db = if i + b.len() >= ndim {
                b[i + b.len() - ndim]
            } else {
                1
            };
            result[i] = if da == db {
                da
            } else if da == 1 {
                db
            } else if db == 1 {
                da
            } else {
                return Err(format!(
                    "No se puede aplicar broadcasting entre formas {} y {}",
                    format_shape(a),
                    format_shape(b)
                ));
            };
        }
        Ok(result)
    }

    pub fn elementwise(&self, other: &Tensor, op: ElemOp) -> Result<Tensor, String> {
        if self.device != other.device {
            return Err(device_mix_error());
        }
        let result_dtype = promote_dtype(self.dtype, other.dtype);
        let result_device = self.device;
        let result_id = next_tensor_id();
        let result_key = if result_device == Device::Cuda {
            Some((result_id, 0))
        } else {
            None
        };
        let out_shape = Self::broadcast_shape(&self.shape, &other.shape)?;
        check_shape_limit("operación entre tensores", &out_shape)?;
        let n = product(&out_shape);
        if n == 0 {
            return Ok(Tensor {
                data: Vec::new(),
                shape: out_shape,
                dtype: result_dtype,
                device: result_device,
                id: result_id,
                version: 0,
            });
        }
        if let Some((mode, cols)) = elem_mode(self, other) {
            if let Some(data) = crate::cuda::try_elementwise(
                &self.data,
                &other.data,
                n,
                cols,
                mode,
                op,
                result_dtype,
                result_device,
                self.gpu_key(),
                other.gpu_key(),
                result_key,
            ) {
                return Ok(Tensor {
                    data,
                    shape: out_shape,
                    dtype: result_dtype,
                    device: result_device,
                    id: result_id,
                    version: 0,
                });
            }
        }
        if self.shape == other.shape {
            let mut data = Vec::with_capacity(n);
            for (&left, &right) in self.data.iter().zip(other.data.iter()) {
                data.push(apply_elem(op, left, right)?);
            }
            return Ok(Tensor {
                data: cast_vec(data, result_dtype),
                shape: out_shape,
                dtype: result_dtype,
                device: result_device,
                id: result_id,
                version: 0,
            });
        }
        if self.data.len() == 1 {
            let left = self.data[0];
            let mut data = Vec::with_capacity(n);
            for &right in &other.data {
                data.push(apply_elem(op, left, right)?);
            }
            return Ok(Tensor {
                data: cast_vec(data, result_dtype),
                shape: out_shape,
                dtype: result_dtype,
                device: result_device,
                id: result_id,
                version: 0,
            });
        }
        if other.data.len() == 1 {
            let right = other.data[0];
            let mut data = Vec::with_capacity(n);
            for &left in &self.data {
                data.push(apply_elem(op, left, right)?);
            }
            return Ok(Tensor {
                data: cast_vec(data, result_dtype),
                shape: out_shape,
                dtype: result_dtype,
                device: result_device,
                id: result_id,
                version: 0,
            });
        }
        // Broadcasting general: strides alineados a out_shape, sin
        // reservar memoria por elemento.
        let ndim = out_shape.len();
        let mut a_strides = vec![0usize; ndim];
        let mut b_strides = vec![0usize; ndim];
        let a_native = strides(&self.shape);
        let b_native = strides(&other.shape);
        for d in 0..ndim {
            let a_pos = d as isize + self.ndim() as isize - ndim as isize;
            if a_pos >= 0 && self.shape[a_pos as usize] != 1 {
                a_strides[d] = a_native[a_pos as usize];
            }
            let b_pos = d as isize + other.ndim() as isize - ndim as isize;
            if b_pos >= 0 && other.shape[b_pos as usize] != 1 {
                b_strides[d] = b_native[b_pos as usize];
            }
        }
        let mut data = Vec::with_capacity(n);
        let mut index = vec![0usize; ndim];
        let mut ia = 0usize;
        let mut ib = 0usize;
        for _ in 0..n {
            data.push(apply_elem(op, self.data[ia], other.data[ib])?);
            for d in (0..ndim).rev() {
                index[d] += 1;
                ia += a_strides[d];
                ib += b_strides[d];
                if index[d] < out_shape[d] {
                    break;
                }
                index[d] = 0;
                ia -= a_strides[d] * out_shape[d];
                ib -= b_strides[d] * out_shape[d];
            }
        }
        Ok(Tensor {
            data: cast_vec(data, result_dtype),
            shape: out_shape,
            dtype: result_dtype,
            device: result_device,
            id: result_id,
            version: 0,
        })
    }

    pub fn matmul(&self, other: &Tensor) -> Result<Tensor, String> {
        if self.device != other.device {
            return Err(device_mix_error());
        }
        let result_dtype = promote_dtype(self.dtype, other.dtype);
        let result_device = self.device;
        let result_id = next_tensor_id();
        let result_key = if result_device == Device::Cuda {
            Some((result_id, 0))
        } else {
            None
        };
        // 1D @ 1D -> escalar (producto punto).
        if self.ndim() == 1 && other.ndim() == 1 {
            if self.shape[0] != other.shape[0] {
                return Err(format!(
                    "No se puede multiplicar {} @ {}: longitudes distintas ({} y {})",
                    format_shape(&self.shape),
                    format_shape(&other.shape),
                    self.shape[0],
                    other.shape[0]
                ));
            }
            if let Some(data) = crate::cuda::try_matmul(
                &self.data,
                &other.data,
                &[(0, 0, 0)],
                1,
                self.shape[0],
                1,
                result_dtype,
                result_device,
                self.gpu_key(),
                other.gpu_key(),
                result_key,
            ) {
                return Ok(Tensor::scalar(data[0]).with_meta(
                    result_dtype,
                    result_device,
                    result_id,
                ));
            }
            let dot: f64 = self
                .data
                .iter()
                .zip(other.data.iter())
                .map(|(a, b)| a * b)
                .sum();
            return Ok(Tensor::scalar(result_dtype.cast(dot)).with_meta(
                result_dtype,
                result_device,
                result_id,
            ));
        }
        if self.ndim() == 0 || other.ndim() == 0 {
            return Err(format!(
                "El operador '@' (matmul) requiere tensores de al menos 1D, pero se obtuvo {} y {}",
                format_shape(&self.shape),
                format_shape(&other.shape)
            ));
        }

        // Padding logico 1D -> 2D (estilo PyTorch/numpy), batch = resto.
        let a_was_1d = self.ndim() == 1;
        let b_was_1d = other.ndim() == 1;
        let a_shape_full: Vec<usize> = if a_was_1d {
            vec![1, self.shape[0]]
        } else {
            self.shape.clone()
        };
        let b_shape_full: Vec<usize> = if b_was_1d {
            vec![other.shape[0], 1]
        } else {
            other.shape.clone()
        };
        let a_batch = &a_shape_full[..a_shape_full.len() - 2];
        let b_batch = &b_shape_full[..b_shape_full.len() - 2];
        let batch_shape = Self::broadcast_shape(a_batch, b_batch).map_err(|e| {
            format!(
                "No se puede multiplicar {} @ {}: {}",
                format_shape(&self.shape),
                format_shape(&other.shape),
                e
            )
        })?;
        let (rows, inner) = (
            a_shape_full[a_shape_full.len() - 2],
            a_shape_full[a_shape_full.len() - 1],
        );
        let (inner2, cols) = (
            b_shape_full[b_shape_full.len() - 2],
            b_shape_full[b_shape_full.len() - 1],
        );
        if inner != inner2 {
            return Err(format!(
                "No se puede multiplicar {} @ {}: las dimensiones internas no coinciden ({} y {})",
                format_shape(&self.shape),
                format_shape(&other.shape),
                inner,
                inner2
            ));
        }

        let batch_offset = |batch: &[usize], flat_batch: usize, matrix_numel: usize| -> usize {
            if batch.is_empty() {
                return 0;
            }
            let idx = unravel(flat_batch, &batch_shape);
            let offset = batch_shape.len() - batch.len();
            let local: Vec<usize> = batch
                .iter()
                .enumerate()
                .map(|(i, dim)| if *dim == 1 { 0 } else { idx[offset + i] })
                .collect();
            flat_index(&local, &strides(batch)) * matrix_numel
        };

        let batches = product(&batch_shape);
        let mut out_shape = batch_shape.clone();
        out_shape.push(rows);
        out_shape.push(cols);
        check_shape_limit("matmul", &out_shape)?;
        let total = product(&out_shape);
        let mut data = vec![0.0; total];
        let gpu_data = {
            let work = (batches as u128) * (rows as u128) * (inner as u128) * (cols as u128);
            // Un tensor en CUDA fuerza el despacho sin umbral; en CPU
            // manda el umbral de siempre (lo rechequea try_matmul).
            if result_device == Device::Cuda || work >= crate::cuda::config().min_matmul as u128 {
                let mut offsets: Vec<(usize, usize, usize)> = Vec::with_capacity(batches);
                for bflat in 0..batches {
                    offsets.push((
                        batch_offset(a_batch, bflat, rows * inner),
                        batch_offset(b_batch, bflat, inner * cols),
                        bflat * rows * cols,
                    ));
                }
                crate::cuda::try_matmul(
                    &self.data,
                    &other.data,
                    &offsets,
                    rows,
                    inner,
                    cols,
                    result_dtype,
                    result_device,
                    self.gpu_key(),
                    other.gpu_key(),
                    result_key,
                )
            } else {
                None
            }
        };
        if let Some(gpu) = gpu_data {
            data = gpu;
        } else {
            for bflat in 0..batches {
                let a_off = batch_offset(a_batch, bflat, rows * inner);
                let b_off = batch_offset(b_batch, bflat, inner * cols);
                let o_off = bflat * rows * cols;
                for i in 0..rows {
                    for k in 0..inner {
                        let a = self.data[a_off + i * inner + k];
                        for j in 0..cols {
                            data[o_off + i * cols + j] += a * other.data[b_off + k * cols + j];
                        }
                    }
                }
            }
        }
        let mut result = Tensor {
            data: cast_vec(data, result_dtype),
            shape: out_shape,
            dtype: result_dtype,
            device: result_device,
            id: result_id,
            version: 0,
        };
        if a_was_1d {
            let mut shape = result.shape.clone();
            shape.remove(shape.len() - 2);
            let spec: Vec<i64> = shape.iter().map(|d| *d as i64).collect();
            result = result.reshape(&spec)?;
        }
        if b_was_1d {
            let mut shape = result.shape.clone();
            shape.pop();
            let spec: Vec<i64> = shape.iter().map(|d| *d as i64).collect();
            result = result.reshape(&spec)?;
        }
        Ok(result)
    }

    /// Transpone solo los dos últimos ejes (para atención batched).
    pub fn transpose_last2(&self) -> Result<Tensor, String> {
        if self.ndim() < 2 {
            return Err(format!(
                "transpose_last2 requiere al menos 2D, pero la forma es {}",
                format_shape(&self.shape)
            ));
        }
        let mut out_shape = self.shape.clone();
        let last = out_shape.len() - 1;
        out_shape.swap(last - 1, last);
        let rows = self.shape[self.ndim() - 2];
        let cols = self.shape[self.ndim() - 1];
        let batch: usize = self.shape[..self.ndim() - 2].iter().product();
        let mut data = vec![0.0; self.data.len()];
        for b in 0..batch {
            let base = b * rows * cols;
            for r in 0..rows {
                for c in 0..cols {
                    data[base + c * rows + r] = self.data[base + r * cols + c];
                }
            }
        }
        Ok(Tensor {
            data,
            shape: out_shape,
            dtype: self.dtype,
            device: self.device,
            id: next_tensor_id(),
            version: 0,
        })
    }

    pub fn map<F: FnMut(f64) -> f64>(&self, mut f: F) -> Tensor {
        let data: Vec<f64> = self.data.iter().map(|v| f(*v)).collect();
        Tensor {
            data: cast_vec(data, self.dtype),
            shape: self.shape.clone(),
            dtype: self.dtype,
            device: self.device,
            id: next_tensor_id(),
            version: 0,
        }
    }

    /// Reemplaza cada valor in-place aplicando `f` (lo usan poda y EMA
    /// de la librería `optimizers` sobre variables `var(...)`).
    pub fn apply_in_place<F: FnMut(f64) -> f64>(&mut self, mut f: F) {
        self.version = self.version.saturating_add(1);
        for value in &mut self.data {
            *value = f(*value);
        }
        if self.dtype == DType::F32 {
            for value in &mut self.data {
                *value = DType::F32.cast(*value);
            }
        }
    }

    /// `self -= scale * grad` (paso de SGD del autograd).
    pub fn sub_scaled(&mut self, grad: &Tensor, scale: f64) {
        self.version = self.version.saturating_add(1);
        for (d, g) in self.data.iter_mut().zip(grad.data.iter()) {
            *d -= scale * *g;
        }
        if self.dtype == DType::F32 {
            for value in &mut self.data {
                *value = DType::F32.cast(*value);
            }
        }
    }

    /// Un paso de Adam sobre `self` (actualiza `m`/`v` en el lugar).
    #[allow(clippy::too_many_arguments)]
    pub fn adam_update(
        &mut self,
        grad: &Tensor,
        m: &mut Tensor,
        v: &mut Tensor,
        lr: f64,
        weight_decay: f64,
        beta1: f64,
        beta2: f64,
        step: i64,
    ) {
        let bias1 = 1.0 - beta1.powi(step as i32);
        let bias2 = 1.0 - beta2.powi(step as i32);
        self.version = self.version.saturating_add(1);
        m.version = m.version.saturating_add(1);
        v.version = v.version.saturating_add(1);
        // Camino GPU (kernel tl_adam) cuando el parámetro vive en CUDA
        // o el tamaño supera el umbral; si no, el loop de siempre.
        if let Some((p, mn, vn)) = crate::cuda::try_adam(
            &self.data,
            &grad.data,
            &m.data,
            &v.data,
            lr,
            weight_decay,
            beta1,
            beta2,
            bias1,
            bias2,
            self.dtype,
            self.device,
        ) {
            self.data = cast_vec(p, self.dtype);
            m.data = cast_vec(mn, m.dtype);
            v.data = cast_vec(vn, v.dtype);
            return;
        }
        for i in 0..self.data.len() {
            // AdamW: decay desacoplado antes del paso adaptativo.
            self.data[i] -= lr * weight_decay * self.data[i];
            let g = grad.data[i];
            m.data[i] = beta1 * m.data[i] + (1.0 - beta1) * g;
            v.data[i] = beta2 * v.data[i] + (1.0 - beta2) * g * g;
            let m_hat = m.data[i] / bias1;
            let v_hat = v.data[i] / bias2;
            self.data[i] -= lr * m_hat / (v_hat.sqrt() + 1e-8);
        }
        if self.dtype == DType::F32 {
            for value in &mut self.data {
                *value = DType::F32.cast(*value);
            }
        }
    }

    /// Un paso de RMSprop: `v = alpha·v + (1−alpha)·g²`,
    /// `w -= lr·g/(√v + ε)` con decay desacoplado (`wd·w`).
    pub fn rmsprop_update(
        &mut self,
        grad: &Tensor,
        v: &mut Tensor,
        lr: f64,
        weight_decay: f64,
        alpha: f64,
        epsilon: f64,
    ) {
        self.version = self.version.saturating_add(1);
        v.version = v.version.saturating_add(1);
        for i in 0..self.data.len() {
            self.data[i] -= lr * weight_decay * self.data[i];
            let g = grad.data[i];
            v.data[i] = alpha * v.data[i] + (1.0 - alpha) * g * g;
            self.data[i] -= lr * g / (v.data[i].sqrt() + epsilon);
        }
        if self.dtype == DType::F32 {
            for value in &mut self.data {
                *value = DType::F32.cast(*value);
            }
        }
        if v.dtype == DType::F32 {
            for value in &mut v.data {
                *value = DType::F32.cast(*value);
            }
        }
    }

    /// Un paso de Lion (EvoLved Sign Momentum): solo signo del momentum,
    /// sin segundo momento que guardar. `c = β1·m + (1−β1)·g`,
    /// `w -= lr·(sign(c) + wd·w)` (decay desacoplado),
    /// `m = β2·m + (1−β2)·g`.
    pub fn lion_update(
        &mut self,
        grad: &Tensor,
        m: &mut Tensor,
        lr: f64,
        weight_decay: f64,
        beta1: f64,
        beta2: f64,
    ) {
        self.version = self.version.saturating_add(1);
        m.version = m.version.saturating_add(1);
        for i in 0..self.data.len() {
            let g = grad.data[i];
            let c = beta1 * m.data[i] + (1.0 - beta1) * g;
            self.data[i] -= lr * (c.signum() + weight_decay * self.data[i]);
            m.data[i] = beta2 * m.data[i] + (1.0 - beta2) * g;
        }
        if self.dtype == DType::F32 {
            for value in &mut self.data {
                *value = DType::F32.cast(*value);
            }
        }
        if m.dtype == DType::F32 {
            for value in &mut m.data {
                *value = DType::F32.cast(*value);
            }
        }
    }

    /// Un paso de SGD con momentum clásico: `vel = momentum·vel + g +
    /// wd·w`, `w -= lr·vel` (decay sobre el gradiente, estilo PyTorch).
    pub fn sgd_momentum_update(
        &mut self,
        grad: &Tensor,
        velocity: &mut Tensor,
        lr: f64,
        weight_decay: f64,
        momentum: f64,
    ) {
        self.version = self.version.saturating_add(1);
        velocity.version = velocity.version.saturating_add(1);
        for i in 0..self.data.len() {
            let g = grad.data[i] + weight_decay * self.data[i];
            velocity.data[i] = momentum * velocity.data[i] + g;
            self.data[i] -= lr * velocity.data[i];
        }
        if self.dtype == DType::F32 {
            for value in &mut self.data {
                *value = DType::F32.cast(*value);
            }
        }
        if velocity.dtype == DType::F32 {
            for value in &mut velocity.data {
                *value = DType::F32.cast(*value);
            }
        }
    }

    pub fn sqrt(&self) -> Result<Tensor, String> {
        if self.data.iter().any(|v| *v < 0.0) {
            return Err("sqrt de un número negativo".to_string());
        }
        Ok(self.unary_op(UnaryKind::Sqrt))
    }

    pub fn transpose(&self) -> Tensor {
        if self.ndim() <= 1 {
            return Tensor {
                data: self.data.clone(),
                shape: self.shape.clone(),
                dtype: self.dtype,
                device: self.device,
                id: next_tensor_id(),
                version: 0,
            };
        }
        if self.ndim() == 2 {
            let rows = self.shape[0];
            let cols = self.shape[1];
            let mut data = Vec::with_capacity(self.data.len());
            for c in 0..cols {
                for r in 0..rows {
                    data.push(self.data[r * cols + c]);
                }
            }
            return Tensor {
                data,
                shape: vec![cols, rows],
                dtype: self.dtype,
                device: self.device,
                id: next_tensor_id(),
                version: 0,
            };
        }
        let mut out_shape = self.shape.clone();
        out_shape.reverse();
        let n = self.data.len();
        let mut data = Vec::with_capacity(n);
        for flat in 0..n {
            let mut index = unravel(flat, &out_shape);
            index.reverse();
            data.push(self.get(&index));
        }
        Tensor {
            data,
            shape: out_shape,
            dtype: self.dtype,
            device: self.device,
            id: next_tensor_id(),
            version: 0,
        }
    }

    pub fn reshape(&self, spec: &[i64]) -> Result<Tensor, String> {
        if spec.is_empty() {
            return Err("reshape: la nueva forma no puede ser vacía".to_string());
        }
        let mut infer_at: Option<usize> = None;
        let mut known_product: i128 = 1;
        for (i, dim) in spec.iter().enumerate() {
            if *dim == -1 {
                if infer_at.is_some() {
                    return Err("reshape: solo se puede inferir una dimensión con -1".to_string());
                }
                infer_at = Some(i);
            } else if *dim < 0 {
                return Err(format!("reshape: dimensión inválida {}", dim));
            } else {
                known_product = known_product.checked_mul(*dim as i128).ok_or_else(|| {
                    "reshape: las dimensiones se desbordan; usá tamaños más chicos".to_string()
                })?;
            }
        }
        let total = self.data.len() as i128;
        let mut shape: Vec<usize> = spec
            .iter()
            .map(|d| if *d < 0 { 0 } else { *d as usize })
            .collect();
        if let Some(at) = infer_at {
            if known_product == 0 || total % known_product != 0 {
                return Err(format!(
                    "No se puede convertir la forma {} a {:?} con -1",
                    format_shape(&self.shape),
                    spec
                ));
            }
            shape[at] = (total / known_product) as usize;
        }
        check_shape_limit("reshape", &shape)?;
        if product(&shape) != self.data.len() {
            return Err(format!(
                "No se puede convertir la forma {} a {}: cambian la cantidad de elementos ({} a {})",
                format_shape(&self.shape),
                format_shape(&shape),
                self.data.len(),
                product(&shape)
            ));
        }
        Ok(Tensor {
            data: self.data.clone(),
            shape,
            dtype: self.dtype,
            device: self.device,
            id: next_tensor_id(),
            version: 0,
        })
    }

    pub fn reduce(&self, axis: Option<usize>, kind: ReduceKind) -> Result<Tensor, String> {
        match axis {
            None => {
                if self.data.is_empty() {
                    return Err("Reducción sobre un tensor vacío".to_string());
                }
                if let Some(value) = crate::cuda::try_reduce_all(
                    &self.data,
                    kind,
                    self.dtype,
                    self.device,
                    self.gpu_key(),
                ) {
                    return Ok(Tensor::scalar(self.dtype.cast(value)).with_meta(
                        self.dtype,
                        self.device,
                        next_tensor_id(),
                    ));
                }
                let value = reduce_values(&self.data, kind)?;
                Ok(Tensor::scalar(self.dtype.cast(value)).with_meta(
                    self.dtype,
                    self.device,
                    next_tensor_id(),
                ))
            }
            Some(axis) => {
                if axis >= self.ndim() {
                    return Err(format!(
                        "Eje {} fuera de rango para la forma {}",
                        axis,
                        format_shape(&self.shape)
                    ));
                }
                if self.shape[axis] == 0 {
                    return Err("Reducción sobre un tensor vacío".to_string());
                }
                let mut out_shape = self.shape.clone();
                out_shape.remove(axis);
                let n = self.shape[axis];
                let inner: usize = self.shape[axis + 1..].iter().product();
                let outer: usize = self.shape[..axis].iter().product();
                let block = n * inner;
                let n_out = product(&out_shape);
                if let Some(gpu) = crate::cuda::try_reduce_axis(
                    &self.data,
                    outer,
                    n,
                    inner,
                    kind,
                    self.dtype,
                    self.device,
                    self.gpu_key(),
                ) {
                    return Ok(Tensor {
                        data: gpu,
                        shape: out_shape,
                        dtype: self.dtype,
                        device: self.device,
                        id: next_tensor_id(),
                        version: 0,
                    });
                }
                let mut data = Vec::with_capacity(n_out);
                for o in 0..outer {
                    let base = o * block;
                    for i in 0..inner {
                        let value = match kind {
                            ReduceKind::Sum | ReduceKind::Mean => {
                                let mut sum = 0.0;
                                for j in 0..n {
                                    sum += self.data[base + j * inner + i];
                                }
                                if matches!(kind, ReduceKind::Mean) {
                                    sum / n as f64
                                } else {
                                    sum
                                }
                            }
                            ReduceKind::Min => {
                                let mut best = self.data[base + i];
                                for j in 1..n {
                                    let candidate = self.data[base + j * inner + i];
                                    if candidate < best {
                                        best = candidate;
                                    }
                                }
                                best
                            }
                            ReduceKind::Max => {
                                let mut best = self.data[base + i];
                                for j in 1..n {
                                    let candidate = self.data[base + j * inner + i];
                                    if candidate > best {
                                        best = candidate;
                                    }
                                }
                                best
                            }
                        };
                        data.push(value);
                    }
                }
                Ok(Tensor {
                    data: cast_vec(data, self.dtype),
                    shape: out_shape,
                    dtype: self.dtype,
                    device: self.device,
                    id: next_tensor_id(),
                    version: 0,
                })
            }
        }
    }

    pub fn select(&self, selections: &[Selection]) -> Result<Tensor, String> {
        if selections.len() > self.ndim() {
            return Err(format!(
                "Demasiados índices para la forma {}",
                format_shape(&self.shape)
            ));
        }
        let mut out_shape: Vec<usize> = Vec::new();
        for (dim, selection) in selections.iter().enumerate() {
            match selection {
                Selection::Index(_) => {}
                Selection::Slice { len, .. } => out_shape.push(*len),
            }
            let _ = dim;
        }
        out_shape.extend_from_slice(&self.shape[selections.len()..]);
        let n = product(&out_shape);
        let mut data = Vec::with_capacity(n);
        for flat in 0..n {
            let out_index = unravel(flat, &out_shape);
            let mut input_index: Vec<usize> = Vec::with_capacity(self.ndim());
            let mut pos = 0usize;
            for dim in 0..self.ndim() {
                let selection = if dim < selections.len() {
                    Some(selections[dim])
                } else {
                    None
                };
                match selection {
                    Some(Selection::Index(i)) => input_index.push(i),
                    Some(Selection::Slice { start, step, .. }) => {
                        let at = start as i64 + out_index[pos] as i64 * step;
                        if at < 0 || at as usize >= self.shape[dim] {
                            return Err(format!(
                                "Índice de slice {} fuera de rango para la forma {}",
                                at,
                                format_shape(&self.shape)
                            ));
                        }
                        input_index.push(at as usize);
                        pos += 1;
                    }
                    None => {
                        input_index.push(out_index[pos]);
                        pos += 1;
                    }
                }
            }
            data.push(self.get(&input_index));
        }
        Ok(Tensor {
            data,
            shape: out_shape,
            dtype: self.dtype,
            device: self.device,
            id: next_tensor_id(),
            version: 0,
        })
    }
}

fn reduce_values(values: &[f64], kind: ReduceKind) -> Result<f64, String> {
    match kind {
        ReduceKind::Sum => Ok(values.iter().sum()),
        ReduceKind::Mean => Ok(values.iter().sum::<f64>() / values.len() as f64),
        ReduceKind::Min => values
            .iter()
            .cloned()
            .reduce(|a, b| if a < b { a } else { b })
            .ok_or_else(|| "Reducción sobre un tensor vacío".to_string()),
        ReduceKind::Max => values
            .iter()
            .cloned()
            .reduce(|a, b| if a > b { a } else { b })
            .ok_or_else(|| "Reducción sobre un tensor vacío".to_string()),
    }
}

fn format_element(value: f64) -> String {
    if value.is_finite() && value.fract() == 0.0 && value.abs() <= 9.0e15 {
        format!("{}", value as i64)
    } else {
        format!("{}", value)
    }
}

fn write_recursive(
    f: &mut fmt::Formatter<'_>,
    data: &[f64],
    shape: &[usize],
    offset: usize,
) -> fmt::Result {
    if shape.is_empty() {
        return write!(f, "{}", format_element(data[offset]));
    }
    write!(f, "[")?;
    if shape.len() == 1 {
        for i in 0..shape[0] {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{}", format_element(data[offset + i]))?;
        }
    } else {
        let stride = product(&shape[1..]);
        for i in 0..shape[0] {
            if i > 0 {
                write!(f, ", ")?;
            }
            write_recursive(f, data, &shape[1..], offset + i * stride)?;
        }
    }
    write!(f, "]")
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_recursive(f, &self.data, &self.shape, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mezclar_cpu_y_cuda_es_error_claro() {
        let cpu = Tensor::new(vec![1.0, 2.0], vec![2]).unwrap();
        let cuda = Tensor::zeros(vec![2]).with_meta(DType::F64, Device::Cuda, next_tensor_id());
        let err = cpu.elementwise(&cuda, ElemOp::Add).unwrap_err();
        assert!(err.contains("mezclar"), "{}", err);
        let a = Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap();
        let b = Tensor::new(vec![3.0, 4.0], vec![2, 1]).unwrap().with_meta(
            DType::F64,
            Device::Cuda,
            next_tensor_id(),
        );
        let err = a.matmul(&b).unwrap_err();
        assert!(err.contains("mezclar"), "{}", err);
    }

    #[test]
    fn dtype_f32_redondea_y_propaga() {
        let t = Tensor::new(vec![0.1, 1.5], vec![2])
            .unwrap()
            .to_dtype_device(DType::F32, Device::Cpu);
        assert_eq!(t.dtype(), DType::F32);
        assert_eq!(t.data()[0], 0.1f32 as f64);
        let s = t.sigmoid();
        assert_eq!(s.dtype(), DType::F32);
        assert!((s.data()[0] - 0.52497924f32 as f64).abs() < 1e-7);
        let back = t.to_dtype_device(DType::F64, Device::Cpu);
        assert_eq!(back.dtype(), DType::F64);
        assert_eq!(back.data()[0], 0.1f32 as f64);
    }
}
