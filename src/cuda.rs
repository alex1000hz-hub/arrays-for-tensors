//! Backend CUDA opcional (feature `cuda`).
//!
//! Diseño, pensado para máquinas sin GPU (como CI o esta PC de desarrollo)
//! y para Google Colab con una T4:
//!
//! - Es **opt-in**: sin `--features cuda` el binario no depende de nada
//!   externo y todo sigue en CPU. La librería `cuda` de TensorLang
//!   (`collect cuda`) responde `available() == false` en ese caso.
//! - Con la feature, `cudarc` carga el driver en tiempo de ejecución
//!   (`dynamic-loading`): no hace falta el toolkit de CUDA para
//!   compilar, solo una GPU NVIDIA con su driver al correr. Los kernels
//!   se compilan en el momento con NVRTC (también cargado en runtime),
//!   así sirven para cualquier versión de CUDA/driver razonable.
//! - **Fallback silencioso a CPU**: si no hay dispositivo, si algo
//!   falla en el medio, o si la operación es chica, el resultado se
//!   calcula en CPU con el mismo código de siempre. Ningún programa
//!   válido deja de correr por no tener GPU.
//! - **Precisión f64 por defecto** (la misma semántica que el resto de
//!   TensorLang). Con `TENSORLANG_CUDA_F32=1` los kernels corren en
//!   f32: mucho más rápido en GPUs GeForce/T4 (donde el f64 es lento),
//!   pero con error de redondeo de f32. Es opt-in y queda registrado en
//!   [`last_error`]/[`summary`] cuando un valor no entra en f32 (en ese
//!   caso esa operación cae a CPU directo).
//!
//! Variables de entorno (se leen una sola vez, al primer uso):
//!
//! | Variable | Default | Qué hace |
//! |---|---|---|
//! | `TENSORLANG_CUDA` | `1` (solo con la feature) | `0`/`false`/`off` desactiva la GPU |
//! | `TENSORLANG_CUDA_F32` | `0` | `1` usa kernels f32 (aproximado) |
//! | `TENSORLANG_CUDA_DEBUG` | `0` | `1` imprime cada fallback en stderr |
//! | `TENSORLANG_CUDA_MIN_MATMUL` | `262144` | trabajo mínimo (MACs) para usar GPU en `@` |
//! | `TENSORLANG_CUDA_MIN_ELEM` | `65536` | elementos mínimos para elementwise en GPU |
//! | `TENSORLANG_CUDA_MIN_REDUCE` | `65536` | elementos mínimos para reducciones en GPU |
//!
//! Desde el lenguaje, `collect cuda` + `cuda.enable()`/`cuda.disable()`
//! cambian el estado en runtime (útil para comparar CPU vs GPU).

use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::tensor::{ElemOp, ReduceKind};

/// Trabajo mínimo (MACs) por defecto para mandar un matmul a la GPU.
pub const DEFAULT_MIN_MATMUL: u64 = 262_144;
/// Elementos mínimos por defecto para elementwise en GPU.
pub const DEFAULT_MIN_ELEM: u64 = 65_536;
/// Elementos mínimos por defecto para reducciones en GPU.
pub const DEFAULT_MIN_REDUCE: u64 = 65_536;
/// Fallos seguidos tras los cuales el backend se auto-desactiva.
const MAX_FAILURES: usize = 3;

// ---------------------------------------------------------------------------
// Configuración (env) y estado global
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub enabled: bool,
    pub f32_mode: bool,
    pub debug: bool,
    pub min_matmul: u64,
    pub min_elem: u64,
    pub min_reduce: u64,
}

static CONFIG: OnceLock<Config> = OnceLock::new();
/// -1 = sin override de runtime, 0 = desactivado, 1 = activado.
static OVERRIDE: AtomicI32 = AtomicI32::new(-1);
static FAILURES: AtomicUsize = AtomicUsize::new(0);
static LAST_ERROR: Mutex<Option<String>> = Mutex::new(None);
static BACKEND: OnceLock<Option<std::sync::Arc<backend::Backend>>> = OnceLock::new();

fn parse_bool(raw: Option<&str>, default: bool) -> bool {
    match raw {
        None => default,
        Some(text) => {
            matches!(
                text.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "si" | "sí" | "yes"
            )
        }
    }
}

fn parse_positive(raw: Option<&str>, default: u64) -> u64 {
    raw.and_then(|text| text.trim().parse::<u64>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(default)
}

fn env_var(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// Configuración efectiva (parseada una sola vez desde el entorno).
pub fn config() -> &'static Config {
    CONFIG.get_or_init(|| Config {
        enabled: parse_bool(
            env_var("TENSORLANG_CUDA").as_deref(),
            cfg!(feature = "cuda"),
        ),
        f32_mode: parse_bool(env_var("TENSORLANG_CUDA_F32").as_deref(), false),
        debug: parse_bool(env_var("TENSORLANG_CUDA_DEBUG").as_deref(), false),
        min_matmul: parse_positive(
            env_var("TENSORLANG_CUDA_MIN_MATMUL").as_deref(),
            DEFAULT_MIN_MATMUL,
        ),
        min_elem: parse_positive(
            env_var("TENSORLANG_CUDA_MIN_ELEM").as_deref(),
            DEFAULT_MIN_ELEM,
        ),
        min_reduce: parse_positive(
            env_var("TENSORLANG_CUDA_MIN_REDUCE").as_deref(),
            DEFAULT_MIN_REDUCE,
        ),
    })
}

/// ¿El binario se compiló con `--features cuda`?
pub fn is_compiled() -> bool {
    cfg!(feature = "cuda")
}

/// ¿Se usaría la GPU ahora mismo? (feature + env + override de runtime +
/// sin auto-desactivación por fallos). No inicializa el dispositivo.
pub fn enabled() -> bool {
    if FAILURES.load(Ordering::SeqCst) >= MAX_FAILURES {
        return false;
    }
    match OVERRIDE.load(Ordering::SeqCst) {
        0 => false,
        1 => is_compiled(),
        _ => config().enabled,
    }
}

/// Activa/desactiva la GPU en runtime (`cuda.enable()`/`cuda.disable()`).
/// Activar limpia el contador de fallos (reintento explícito del usuario).
pub fn set_enabled(value: bool) {
    OVERRIDE.store(if value { 1 } else { 0 }, Ordering::SeqCst);
    if value {
        FAILURES.store(0, Ordering::SeqCst);
    }
}

/// ¿Los kernels corren en f32? (aproximado; ver doc del módulo).
pub fn f32_mode() -> bool {
    is_compiled() && config().f32_mode
}

fn set_last_error(message: &str) {
    if let Ok(mut guard) = LAST_ERROR.lock() {
        *guard = Some(message.to_string());
    }
}

/// `cudarc` con `dynamic-loading` entra en panic (no devuelve `Err`)
/// si no encuentra la librería compartida (`libcuda`/`libnvrtc`):
/// en una máquina sin driver NVIDIA eso nos daría un panic en vez del
/// fallback a CPU que prometemos. Se instala un hook que silencia
/// solo ese mensaje y se envuelve cada llamada en `catch_unwind`
/// (ver `run_op` y `backend`).
fn silence_cudarc_load_panics() {
    static HOOK: OnceLock<()> = OnceLock::new();
    HOOK.get_or_init(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let payload = info.payload();
            let message = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("");
            if message.contains("Unable to dynamically load") {
                return;
            }
            previous(info);
        }));
    });
}

fn payload_text(payload: Box<dyn std::any::Any + Send>) -> String {
    let text = if let Some(text) = payload.downcast_ref::<String>() {
        text.clone()
    } else if let Some(text) = payload.downcast_ref::<&str>() {
        (*text).to_string()
    } else {
        return "panic sin mensaje".to_string();
    };
    // El panic de `cudarc` al no encontrar una librería trae una lista
    // larguísima de nombres buscados: para el usuario basta esto.
    if text.contains("Unable to dynamically load") {
        if text.contains("nvrtc") {
            return "no se encontró la librería NVRTC (libnvrtc)".to_string();
        }
        return "no se encontró la librería del driver de CUDA (libcuda)".to_string();
    }
    if text.chars().count() > 240 {
        let short: String = text.chars().take(240).collect();
        format!("{short}…")
    } else {
        text
    }
}

/// Ejecuta una operación de GPU atrapando cualquier panic de `cudarc`:
/// ante un panic se registra el fallo y se devuelve `None` (CPU).
fn run_op<R>(what: &str, op: impl FnOnce() -> Result<R, String>) -> Option<R> {
    silence_cudarc_load_panics();
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(op)) {
        Ok(Ok(value)) => Some(value),
        Ok(Err(message)) => {
            record_failure(message);
            None
        }
        Err(payload) => {
            record_failure(format!(
                "cuda: {what} entró en panic ({}); se sigue en CPU",
                payload_text(payload)
            ));
            None
        }
    }
}

fn record_failure(message: String) {
    FAILURES.fetch_add(1, Ordering::SeqCst);
    if config().debug {
        eprintln!("[tensorlang cuda] {message} (se sigue en CPU)");
    }
    set_last_error(&message);
}

/// Último error de CUDA registrado (para `cuda.info()` y diagnóstico).
pub fn last_error() -> Option<String> {
    LAST_ERROR.lock().ok().and_then(|guard| guard.clone())
}

fn backend() -> Option<std::sync::Arc<backend::Backend>> {
    silence_cudarc_load_panics();
    BACKEND
        .get_or_init(|| {
            let message =
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(backend::init)) {
                    Ok(Ok(found)) => return Some(std::sync::Arc::new(found)),
                    Ok(Err(message)) => message,
                    Err(payload) => {
                        format!("cuda: {}; se sigue en CPU", payload_text(payload))
                    }
                };
            set_last_error(&message);
            if config().debug {
                eprintln!("[tensorlang cuda] {message} (se sigue en CPU)");
            }
            None
        })
        .clone()
}

/// ¿Hay un dispositivo CUDA usable? Intenta inicializarlo (una vez).
/// Puede ser `true` aunque la GPU esté desactivada (`enabled() == false`):
/// en ese caso `cuda.enable()` la reactiva sin reinstalar nada.
pub fn available() -> bool {
    backend().is_some()
}

/// Nombre del dispositivo (ej. "Tesla T4") o `""` si no hay ninguno.
pub fn device_name() -> String {
    backend()
        .map(|found| found.device_name())
        .unwrap_or_default()
}

/// Cantidad de dispositivos CUDA detectados (0 si no hay ninguno usable).
pub fn device_count() -> i64 {
    backend()
        .map(|found| found.device_count() as i64)
        .unwrap_or(0)
}

/// Resumen legible para `cuda.info()` y para diagnosticar en Colab.
pub fn summary() -> String {
    let name = device_name();
    let mut text = format!(
        "cuda compilado: {}\ndisponible: {}\ndispositivos: {}\nactivo: {}\nprecision: {}\ndispositivo: {}",
        if is_compiled() { "si" } else { "no" },
        if available() { "si" } else { "no" },
        device_count(),
        if enabled() { "si" } else { "no" },
        if f32_mode() {
            "f32 (aproximado)"
        } else {
            "f64"
        },
        if name.is_empty() { "(ninguno)" } else { &name },
    );
    if let Some(error) = last_error() {
        text.push_str(&format!("\nerror: {error}"));
    }
    text
}

// ---------------------------------------------------------------------------
// Despacho sobre Tensor (lo llama `tensor.rs`)
// ---------------------------------------------------------------------------

/// Modo de broadcasting que el kernel elementwise sabe ejecutar:
/// mismo shape, escalar a un lado, o vector-fila (último eje) contra el
/// tensor grande. Todo lo demás queda en CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElemMode {
    Same,
    LeftScalar,
    RightScalar,
    RightRow,
    LeftRow,
}

impl ElemMode {
    fn code(self) -> i32 {
        match self {
            ElemMode::Same => 0,
            ElemMode::LeftScalar => 1,
            ElemMode::RightScalar => 2,
            ElemMode::RightRow => 3,
            ElemMode::LeftRow => 4,
        }
    }
}

fn elem_op_code(op: ElemOp) -> i32 {
    match op {
        ElemOp::Add => 0,
        ElemOp::Sub => 1,
        ElemOp::Mul => 2,
        ElemOp::Div => 3,
        ElemOp::Pow => 4,
    }
}

fn reduce_kind_code(kind: ReduceKind) -> i32 {
    match kind {
        ReduceKind::Sum => 0,
        ReduceKind::Mean => 1,
        ReduceKind::Min => 2,
        ReduceKind::Max => 3,
    }
}

/// ¿`op` necesita una revisión previa en CPU porque en GPU no puede
/// devolver el error limpio que devuelve la CPU? (división por cero,
/// `0 ** negativo`, `negativo ** fraccionario` → NaN). Ante la duda,
/// `true`: esa operación se calcula en CPU y da el error correcto.
fn elem_risky(op: ElemOp, left: &[f64], right: &[f64]) -> bool {
    match op {
        ElemOp::Div => right.contains(&0.0),
        ElemOp::Pow => {
            let left_has_zero = left.contains(&0.0);
            let right_has_negative = right.iter().any(|value| *value < 0.0);
            let left_has_negative = left.iter().any(|value| *value < 0.0);
            let right_has_fraction = right.iter().any(|value| value.fract() != 0.0);
            (left_has_zero && right_has_negative) || (left_has_negative && right_has_fraction)
        }
        _ => false,
    }
}

/// Matmul en GPU. `batches` son (offset_a, offset_b, offset_out) por
/// lote, ya resueltos por el llamador (incluye broadcasting de batch).
/// Devuelve `None` si no aplica o si algo falló (el llamador sigue en CPU).
pub fn try_matmul(
    a: &[f64],
    b: &[f64],
    batches: &[(usize, usize, usize)],
    rows: usize,
    inner: usize,
    cols: usize,
) -> Option<Vec<f64>> {
    if !enabled() || rows == 0 || inner == 0 || cols == 0 || batches.is_empty() {
        return None;
    }
    // El grid Y de CUDA admite hasta 65535 bloques (bloques de 16 filas).
    if rows.div_ceil(16) > 65_535 {
        return None;
    }
    let work = (batches.len() as u128) * (rows as u128) * (inner as u128) * (cols as u128);
    if work < config().min_matmul as u128 {
        return None;
    }
    let found = backend()?;
    run_op("matmul", || {
        found.matmul(a, b, batches, rows, inner, cols, f32_mode())
    })
}

/// Elementwise binario en GPU si el modo de broadcasting es de los
/// soportados y el tamaño supera el umbral. `cols` solo se usa en los
/// modos `*Row` (largo del vector que se repite).
pub fn try_elementwise(
    a: &[f64],
    b: &[f64],
    numel: usize,
    cols: usize,
    mode: ElemMode,
    op: ElemOp,
) -> Option<Vec<f64>> {
    if !enabled() || numel == 0 || numel < config().min_elem as usize {
        return None;
    }
    if matches!(mode, ElemMode::RightRow | ElemMode::LeftRow) && cols == 0 {
        return None;
    }
    if elem_risky(op, a, b) {
        return None;
    }
    let found = backend()?;
    run_op("elementwise", || {
        found.elementwise(a, b, numel, cols, mode.code(), elem_op_code(op), f32_mode())
    })
}

/// Reducción completa (sum/mean/min/max de todo el tensor) en GPU.
pub fn try_reduce_all(data: &[f64], kind: ReduceKind) -> Option<f64> {
    if !enabled() || data.is_empty() || data.len() < config().min_reduce as usize {
        return None;
    }
    let found = backend()?;
    run_op("reduce_all", || {
        found.reduce_all(data, reduce_kind_code(kind), f32_mode())
    })
    .and_then(|values| values.first().copied())
}

/// Reducción sobre un eje en GPU: `outer` planos de `inner` columnas,
/// reduciendo `n` valores por salida.
pub fn try_reduce_axis(
    data: &[f64],
    outer: usize,
    n: usize,
    inner: usize,
    kind: ReduceKind,
) -> Option<Vec<f64>> {
    if !enabled() || data.is_empty() || data.len() < config().min_reduce as usize {
        return None;
    }
    if outer == 0 || n == 0 || inner == 0 {
        return None;
    }
    let found = backend()?;
    run_op("reduce_axis", || {
        found.reduce_axis(data, outer, n, inner, reduce_kind_code(kind), f32_mode())
    })
}

// ---------------------------------------------------------------------------
// Kernels (NVRTC). Una sola fuente; cambia el typedef según precisión.
// ---------------------------------------------------------------------------

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const KERNEL_SRC: &str = r#"
typedef double tl_scalar;

__device__ tl_scalar tl_apply(int op, tl_scalar a, tl_scalar b) {
    if (op == 0) return a + b;
    if (op == 1) return a - b;
    if (op == 2) return a * b;
    if (op == 3) return a / b;
    return (tl_scalar)pow((double)a, (double)b);
}

extern "C" __global__ void tl_elementwise(const tl_scalar* a, const tl_scalar* b,
                                          tl_scalar* out, int n, int cols,
                                          int mode, int op) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    tl_scalar av, bv;
    if (mode == 0) { av = a[i]; bv = b[i]; }
    else if (mode == 1) { av = a[0]; bv = b[i]; }
    else if (mode == 2) { av = a[i]; bv = b[0]; }
    else if (mode == 3) { av = a[i]; bv = b[i % cols]; }
    else { av = a[i % cols]; bv = b[i]; }
    out[i] = tl_apply(op, av, bv);
}

extern "C" __global__ void tl_matmul(const tl_scalar* a, const tl_scalar* b,
                                     tl_scalar* c, int rows, int inner, int cols) {
    __shared__ tl_scalar tiled_a[16][16];
    __shared__ tl_scalar tiled_b[16][16];
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    tl_scalar sum = (tl_scalar)0;
    int tiles = (inner + 15) / 16;
    for (int tile = 0; tile < tiles; ++tile) {
        int ka = tile * 16 + threadIdx.x;
        int kb = tile * 16 + threadIdx.y;
        tiled_a[threadIdx.y][threadIdx.x] =
            (row < rows && ka < inner) ? a[row * inner + ka] : (tl_scalar)0;
        tiled_b[threadIdx.y][threadIdx.x] =
            (kb < inner && col < cols) ? b[kb * cols + col] : (tl_scalar)0;
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            sum += tiled_a[threadIdx.y][t] * tiled_b[t][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < rows && col < cols) {
        c[row * cols + col] = sum;
    }
}

__device__ tl_scalar tl_combine(int kind, tl_scalar x, tl_scalar y) {
    if (kind == 2) return x < y ? x : y;
    if (kind == 3) return x > y ? x : y;
    return x + y;
}

extern "C" __global__ void tl_reduce_axis(const tl_scalar* in, tl_scalar* out,
                                          int outer, int n, int inner, int kind) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * inner) return;
    int o = idx / inner;
    int i = idx % inner;
    int base = o * n * inner + i;
    tl_scalar acc;
    if (kind == 2) {
        acc = in[base];
        for (int j = 1; j < n; ++j) {
            tl_scalar v = in[base + j * inner + i];
            if (v < acc) acc = v;
        }
    } else if (kind == 3) {
        acc = in[base];
        for (int j = 1; j < n; ++j) {
            tl_scalar v = in[base + j * inner + i];
            if (v > acc) acc = v;
        }
    } else {
        acc = (tl_scalar)0;
        for (int j = 0; j < n; ++j) {
            acc += in[base + j * inner + i];
        }
        if (kind == 1) acc /= (tl_scalar)n;
    }
    out[idx] = acc;
}

extern "C" __global__ void tl_reduce_all(const tl_scalar* in, tl_scalar* out,
                                         int n, int kind) {
    __shared__ tl_scalar shared[256];
    int tid = threadIdx.x;
    tl_scalar acc;
    if (kind == 2) acc = (tl_scalar)1.7976931348623157e308;
    else if (kind == 3) acc = -(tl_scalar)1.7976931348623157e308;
    else acc = (tl_scalar)0;
    for (int idx = tid; idx < n; idx += blockDim.x) {
        acc = tl_combine(kind, acc, in[idx]);
    }
    shared[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] = tl_combine(kind, shared[tid], shared[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        tl_scalar result = shared[0];
        if (kind == 1) result /= (tl_scalar)n;
        out[0] = result;
    }
}
"#;

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn kernel_src(ty: &str) -> String {
    let src = KERNEL_SRC.replace(
        "typedef double tl_scalar;",
        &format!("typedef {ty} tl_scalar;"),
    );
    // El literal de identidad para min/max es el máximo de f64; en f32
    // se usa el máximo finito de float (si no, desborda a inf).
    if ty == "float" {
        src.replace(
            "(tl_scalar)1.7976931348623157e308",
            "(tl_scalar)3.4028235e38",
        )
    } else {
        src
    }
}

// ---------------------------------------------------------------------------
// Backend real / stub según la feature
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
mod backend {
    use std::sync::{Arc, OnceLock};

    use cudarc::driver::{
        CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, LaunchConfig, PushKernelArg,
        ValidAsZeroBits,
    };
    use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

    pub struct Precision {
        matmul: CudaFunction,
        elementwise: CudaFunction,
        reduce_axis: CudaFunction,
        reduce_all: CudaFunction,
    }

    pub struct Backend {
        ctx: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        name: String,
        count: i32,
        precise64: Precision,
        precise32: OnceLock<Option<Precision>>,
    }

    trait Scalar: DeviceRepr + ValidAsZeroBits + Copy {
        fn from_host(value: f64) -> Option<Self>;
        fn to_host(self) -> f64;
    }

    impl Scalar for f64 {
        fn from_host(value: f64) -> Option<Self> {
            Some(value)
        }

        fn to_host(self) -> f64 {
            self
        }
    }

    impl Scalar for f32 {
        fn from_host(value: f64) -> Option<Self> {
            let cast = value as f32;
            if value.is_finite() && !cast.is_finite() {
                None
            } else {
                Some(cast)
            }
        }

        fn to_host(self) -> f64 {
            self as f64
        }
    }

    fn as_i32(value: usize, what: &str) -> Result<i32, String> {
        i32::try_from(value).map_err(|_| format!("cuda: {what} demasiado grande ({value})"))
    }

    fn as_u32(value: usize, what: &str) -> Result<u32, String> {
        u32::try_from(value).map_err(|_| format!("cuda: {what} demasiado grande ({value})"))
    }

    fn load_precision(ctx: &Arc<CudaContext>, ty: &str) -> Result<Precision, String> {
        // Se compila para la arquitectura real (ej. compute_75 en una
        // T4) en vez del default de NVRTC: PTX nativo, sin pasar por el
        // JIT de compatibilidad al cargar el módulo.
        let mut opts = CompileOptions::default();
        if let Ok((major, minor)) = ctx.compute_capability() {
            opts.options
                .push(format!("--gpu-architecture=compute_{major}{minor}"));
        }
        let ptx = compile_ptx_with_opts(super::kernel_src(ty), opts)
            .map_err(|error| format!("cuda: NVRTC no pudo compilar los kernels: {error}"))?;
        let module = ctx
            .load_module(ptx)
            .map_err(|error| format!("cuda: cuModuleLoad falló: {error:?}"))?;
        let load = |name: &str| {
            module
                .load_function(name)
                .map_err(|error| format!("cuda: no se pudo cargar {name}: {error:?}"))
        };
        Ok(Precision {
            matmul: load("tl_matmul")?,
            elementwise: load("tl_elementwise")?,
            reduce_axis: load("tl_reduce_axis")?,
            reduce_all: load("tl_reduce_all")?,
        })
    }

    pub fn init() -> Result<Backend, String> {
        let count = CudaContext::device_count()
            .map_err(|error| format!("cuda: cuDeviceGetCount falló: {error:?}"))?;
        if count <= 0 {
            return Err("cuda: no se encontró ningún dispositivo CUDA".to_string());
        }
        let ctx = CudaContext::new(0)
            .map_err(|error| format!("cuda: no se pudo crear el contexto: {error:?}"))?;
        let name = ctx.name().unwrap_or_else(|_| "GPU desconocida".to_string());
        let stream = ctx.default_stream();
        let precise64 = load_precision(&ctx, "double")?;
        Ok(Backend {
            ctx,
            stream,
            name,
            count,
            precise64,
            precise32: OnceLock::new(),
        })
    }

    fn to_device<T: Scalar>(
        stream: &Arc<CudaStream>,
        data: &[f64],
    ) -> Result<CudaSlice<T>, String> {
        let host: Vec<T> = data
            .iter()
            .map(|value| T::from_host(*value))
            .collect::<Option<Vec<T>>>()
            .ok_or_else(|| "cuda: un valor no entra en f32 (se sigue en CPU)".to_string())?;
        stream
            .clone_htod(&host)
            .map_err(|error| format!("cuda: copia a GPU falló: {error:?}"))
    }

    fn from_device<T: Scalar>(
        stream: &Arc<CudaStream>,
        device: &CudaSlice<T>,
    ) -> Result<Vec<f64>, String> {
        let host: Vec<T> = stream
            .clone_dtoh(device)
            .map_err(|error| format!("cuda: copia desde GPU falló: {error:?}"))?;
        Ok(host.into_iter().map(T::to_host).collect())
    }

    impl Backend {
        pub fn device_name(&self) -> String {
            self.name.clone()
        }

        pub fn device_count(&self) -> i32 {
            self.count
        }

        fn precision(&self, f32_mode: bool) -> Result<&Precision, String> {
            if !f32_mode {
                return Ok(&self.precise64);
            }
            match self
                .precise32
                .get_or_init(|| load_precision(&self.ctx, "float").ok())
            {
                Some(found) => Ok(found),
                None => Err("cuda: no se pudieron compilar los kernels f32".to_string()),
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub fn matmul(
            &self,
            a: &[f64],
            b: &[f64],
            batches: &[(usize, usize, usize)],
            rows: usize,
            inner: usize,
            cols: usize,
            f32_mode: bool,
        ) -> Result<Vec<f64>, String> {
            let precision = self.precision(f32_mode)?;
            if f32_mode {
                self.matmul_typed::<f32>(&precision.matmul, a, b, batches, rows, inner, cols)
            } else {
                self.matmul_typed::<f64>(&precision.matmul, a, b, batches, rows, inner, cols)
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn matmul_typed<T: Scalar>(
            &self,
            func: &CudaFunction,
            a: &[f64],
            b: &[f64],
            batches: &[(usize, usize, usize)],
            rows: usize,
            inner: usize,
            cols: usize,
        ) -> Result<Vec<f64>, String> {
            let a_dev = to_device::<T>(&self.stream, a)?;
            let b_dev = to_device::<T>(&self.stream, b)?;
            let total = batches.len() * rows * cols;
            let mut out_dev = self
                .stream
                .alloc_zeros::<T>(total)
                .map_err(|error| format!("cuda: alloc en GPU falló: {error:?}"))?;
            let (rows_i, inner_i, cols_i) = (
                as_i32(rows, "filas")?,
                as_i32(inner, "dimensión interna")?,
                as_i32(cols, "columnas")?,
            );
            let grid_x = as_u32(cols.div_ceil(16), "el grid")?;
            let grid_y = as_u32(rows.div_ceil(16), "el grid")?;
            let cfg = LaunchConfig {
                grid_dim: (grid_x, grid_y, 1),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            for &(a_off, b_off, o_off) in batches {
                let a_view = a_dev.slice(a_off..a_off + rows * inner);
                let b_view = b_dev.slice(b_off..b_off + inner * cols);
                let mut o_view = out_dev.slice_mut(o_off..o_off + rows * cols);
                let mut builder = self.stream.launch_builder(func);
                builder.arg(&a_view);
                builder.arg(&b_view);
                builder.arg(&mut o_view);
                builder.arg(&rows_i);
                builder.arg(&inner_i);
                builder.arg(&cols_i);
                unsafe { builder.launch(cfg) }
                    .map_err(|error| format!("cuda: el kernel de matmul falló: {error:?}"))?;
            }
            from_device::<T>(&self.stream, &out_dev)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn elementwise(
            &self,
            a: &[f64],
            b: &[f64],
            numel: usize,
            cols: usize,
            mode: i32,
            op: i32,
            f32_mode: bool,
        ) -> Result<Vec<f64>, String> {
            let precision = self.precision(f32_mode)?;
            if f32_mode {
                self.elementwise_typed::<f32>(&precision.elementwise, a, b, numel, cols, mode, op)
            } else {
                self.elementwise_typed::<f64>(&precision.elementwise, a, b, numel, cols, mode, op)
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn elementwise_typed<T: Scalar>(
            &self,
            func: &CudaFunction,
            a: &[f64],
            b: &[f64],
            numel: usize,
            cols: usize,
            mode: i32,
            op: i32,
        ) -> Result<Vec<f64>, String> {
            let a_dev = to_device::<T>(&self.stream, a)?;
            let b_dev = to_device::<T>(&self.stream, b)?;
            let mut out_dev = self
                .stream
                .alloc_zeros::<T>(numel)
                .map_err(|error| format!("cuda: alloc en GPU falló: {error:?}"))?;
            let (n_i, cols_i) = (as_i32(numel, "elementos")?, as_i32(cols, "columnas")?);
            let cfg = LaunchConfig {
                grid_dim: (as_u32(numel.div_ceil(256), "el grid")?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = self.stream.launch_builder(func);
            builder.arg(&a_dev);
            builder.arg(&b_dev);
            builder.arg(&mut out_dev);
            builder.arg(&n_i);
            builder.arg(&cols_i);
            builder.arg(&mode);
            builder.arg(&op);
            unsafe { builder.launch(cfg) }
                .map_err(|error| format!("cuda: el kernel elementwise falló: {error:?}"))?;
            from_device::<T>(&self.stream, &out_dev)
        }

        pub fn reduce_axis(
            &self,
            data: &[f64],
            outer: usize,
            n: usize,
            inner: usize,
            kind: i32,
            f32_mode: bool,
        ) -> Result<Vec<f64>, String> {
            let precision = self.precision(f32_mode)?;
            let total = outer * inner;
            if f32_mode {
                self.reduce_axis_typed::<f32>(
                    &precision.reduce_axis,
                    data,
                    outer,
                    n,
                    inner,
                    kind,
                    total,
                )
            } else {
                self.reduce_axis_typed::<f64>(
                    &precision.reduce_axis,
                    data,
                    outer,
                    n,
                    inner,
                    kind,
                    total,
                )
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn reduce_axis_typed<T: Scalar>(
            &self,
            func: &CudaFunction,
            data: &[f64],
            outer: usize,
            n: usize,
            inner: usize,
            kind: i32,
            total: usize,
        ) -> Result<Vec<f64>, String> {
            let in_dev = to_device::<T>(&self.stream, data)?;
            let mut out_dev = self
                .stream
                .alloc_zeros::<T>(total)
                .map_err(|error| format!("cuda: alloc en GPU falló: {error:?}"))?;
            let (outer_i, n_i, inner_i) = (
                as_i32(outer, "outer")?,
                as_i32(n, "eje")?,
                as_i32(inner, "inner")?,
            );
            let cfg = LaunchConfig {
                grid_dim: (as_u32(total.div_ceil(256), "el grid")?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = self.stream.launch_builder(func);
            builder.arg(&in_dev);
            builder.arg(&mut out_dev);
            builder.arg(&outer_i);
            builder.arg(&n_i);
            builder.arg(&inner_i);
            builder.arg(&kind);
            unsafe { builder.launch(cfg) }
                .map_err(|error| format!("cuda: el kernel de reducción falló: {error:?}"))?;
            from_device::<T>(&self.stream, &out_dev)
        }

        pub fn reduce_all(
            &self,
            data: &[f64],
            kind: i32,
            f32_mode: bool,
        ) -> Result<Vec<f64>, String> {
            let precision = self.precision(f32_mode)?;
            if f32_mode {
                self.reduce_all_typed::<f32>(&precision.reduce_all, data, kind)
            } else {
                self.reduce_all_typed::<f64>(&precision.reduce_all, data, kind)
            }
        }

        fn reduce_all_typed<T: Scalar>(
            &self,
            func: &CudaFunction,
            data: &[f64],
            kind: i32,
        ) -> Result<Vec<f64>, String> {
            let in_dev = to_device::<T>(&self.stream, data)?;
            let mut out_dev = self
                .stream
                .alloc_zeros::<T>(1)
                .map_err(|error| format!("cuda: alloc en GPU falló: {error:?}"))?;
            let n_i = as_i32(data.len(), "elementos")?;
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = self.stream.launch_builder(func);
            builder.arg(&in_dev);
            builder.arg(&mut out_dev);
            builder.arg(&n_i);
            builder.arg(&kind);
            unsafe { builder.launch(cfg) }
                .map_err(|error| format!("cuda: el kernel de reducción falló: {error:?}"))?;
            from_device::<T>(&self.stream, &out_dev)
        }
    }
}

#[cfg(not(feature = "cuda"))]
mod backend {
    pub struct Backend;

    pub fn init() -> Result<Backend, String> {
        Err("cuda: este binario se compiló sin --features cuda".to_string())
    }

    impl Backend {
        pub fn device_name(&self) -> String {
            String::new()
        }

        pub fn device_count(&self) -> i32 {
            0
        }

        #[allow(clippy::too_many_arguments)]
        pub fn matmul(
            &self,
            _a: &[f64],
            _b: &[f64],
            _batches: &[(usize, usize, usize)],
            _rows: usize,
            _inner: usize,
            _cols: usize,
            _f32_mode: bool,
        ) -> Result<Vec<f64>, String> {
            Err("cuda: sin feature cuda".to_string())
        }

        #[allow(clippy::too_many_arguments)]
        pub fn elementwise(
            &self,
            _a: &[f64],
            _b: &[f64],
            _numel: usize,
            _cols: usize,
            _mode: i32,
            _op: i32,
            _f32_mode: bool,
        ) -> Result<Vec<f64>, String> {
            Err("cuda: sin feature cuda".to_string())
        }

        #[allow(clippy::too_many_arguments)]
        pub fn reduce_axis(
            &self,
            _data: &[f64],
            _outer: usize,
            _n: usize,
            _inner: usize,
            _kind: i32,
            _f32_mode: bool,
        ) -> Result<Vec<f64>, String> {
            Err("cuda: sin feature cuda".to_string())
        }

        pub fn reduce_all(
            &self,
            _data: &[f64],
            _kind: i32,
            _f32_mode: bool,
        ) -> Result<Vec<f64>, String> {
            Err("cuda: sin feature cuda".to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bool_acepta_variantes() {
        assert!(parse_bool(None, true));
        assert!(!parse_bool(None, false));
        assert!(parse_bool(Some("1"), false));
        assert!(parse_bool(Some(" TRUE "), false));
        assert!(!parse_bool(Some("0"), true));
        assert!(!parse_bool(Some("off"), true));
        assert!(!parse_bool(Some("cualquier cosa"), true));
    }

    #[test]
    fn parse_positive_exige_mayor_que_cero() {
        assert_eq!(parse_positive(Some("1024"), 9), 1024);
        assert_eq!(parse_positive(Some("0"), 9), 9);
        assert_eq!(parse_positive(Some("-5"), 9), 9);
        assert_eq!(parse_positive(Some("abc"), 9), 9);
        assert_eq!(parse_positive(None, 9), 9);
    }

    #[test]
    fn codigos_de_ops_y_modos() {
        assert_eq!(elem_op_code(ElemOp::Add), 0);
        assert_eq!(elem_op_code(ElemOp::Pow), 4);
        assert_eq!(ElemMode::Same.code(), 0);
        assert_eq!(ElemMode::LeftRow.code(), 4);
        assert_eq!(reduce_kind_code(ReduceKind::Mean), 1);
        assert_eq!(reduce_kind_code(ReduceKind::Max), 3);
    }

    #[test]
    fn elem_risky_marca_div_y_pow() {
        assert!(elem_risky(ElemOp::Div, &[1.0], &[0.0]));
        assert!(!elem_risky(ElemOp::Div, &[1.0], &[2.0]));
        assert!(elem_risky(ElemOp::Pow, &[0.0], &[-1.0]));
        assert!(elem_risky(ElemOp::Pow, &[-2.0], &[0.5]));
        assert!(!elem_risky(ElemOp::Pow, &[-2.0], &[2.0]));
        assert!(!elem_risky(ElemOp::Mul, &[0.0], &[-1.0]));
    }

    #[test]
    fn kernel_src_solo_cambia_el_typedef() {
        let double_src = kernel_src("double");
        let float_src = kernel_src("float");
        assert!(double_src.contains("typedef double tl_scalar;"));
        assert!(float_src.contains("typedef float tl_scalar;"));
        assert!(float_src.contains("3.4028235e38"), "identidad f32");
        let normalize = |text: &str| {
            text.replace("typedef double tl_scalar;", "X")
                .replace("typedef float tl_scalar;", "X")
                .replace("(tl_scalar)1.7976931348623157e308", "MAX")
                .replace("(tl_scalar)3.4028235e38", "MAX")
        };
        assert_eq!(normalize(&double_src), normalize(&float_src));
        for name in [
            "tl_matmul",
            "tl_elementwise",
            "tl_reduce_axis",
            "tl_reduce_all",
        ] {
            assert!(double_src.contains(name), "{name}");
        }
    }

    #[test]
    fn payload_de_cudarc_se_resume() {
        let payload: Box<dyn std::any::Any + Send> =
            Box::new("Unable to dynamically load the \"cuda\" shared library - searched for library names: [todo esto sobra]".to_string());
        let text = payload_text(payload);
        assert!(text.contains("libcuda"), "texto: {}", text);
        assert!(text.len() < 120, "texto: {}", text);
    }

    #[test]
    fn sin_gpu_o_sin_feature_no_hay_backend() {
        // En esta máquina no hay GPU (y CI tampoco): available() debe dar
        // false sin panic, y las ops deben caer a CPU (None).
        if available() {
            return;
        }
        assert_eq!(device_name(), "");
        assert_eq!(try_matmul(&[1.0], &[1.0], &[(0, 0, 0)], 1, 1, 1), None);
        let big = vec![1.0; 300_000];
        assert_eq!(try_reduce_all(&big, ReduceKind::Sum), None);
        set_enabled(false);
        assert!(!enabled());
        set_enabled(true);
        // Con la feature pero sin GPU, enabled() puede ser true; sin
        // feature debe ser false siempre.
        if !is_compiled() {
            assert!(!enabled());
        }
    }
}
