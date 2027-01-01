pub mod bpe;
pub mod computer;
pub mod constructors;
pub mod cuda;
pub mod datos;
pub mod formats;
pub mod geometry;
pub mod hiperbolic;
pub mod hugging_face;
pub mod metrics;
pub mod notebooks;
pub mod optimizers;
pub mod paths;
pub mod processing;
pub mod python;
pub mod time;
pub mod tokenizer;
pub mod transformer;
pub mod vision;
pub mod zipper;

use crate::value::Value;

/// Registro de librerías importables con `collect`.
///
/// Importar es liviano y perezoso: `import` solo devuelve proxies
/// (nombres sin resolver). Nada de la librería se carga/e ejecuta
/// hasta que el código accede a un miembro y lo llama.
pub fn import(name: &str) -> Result<Vec<(String, Value)>, String> {
    match name {
        "computer" => Ok(computer::bindings()),
        "cuda" => Ok(cuda::bindings()),
        "bpe" => Ok(bpe::bindings()),
        "tokenizer" => Ok(tokenizer::bindings()),
        "transformer" => Ok(transformer::bindings()),
        "paths" => Ok(paths::bindings()),
        "processing" => Ok(processing::bindings()),
        "notebooks" => Ok(notebooks::bindings()),
        "python" => Ok(python::bindings()),
        "time" => Ok(time::bindings()),
        "hugging_face" | "huggingface" | "hf" | "HuggingFace" | "charge" | "Charge" => {
            Ok(hugging_face::bindings())
        }
        "data" | "datos" => Ok(datos::bindings()),
        "formats" | "formatos" => Ok(formats::bindings()),
        "constructors" | "constructores" => Ok(constructors::bindings()),
        "vision" => Ok(vision::bindings()),
        "geometry" => Ok(geometry::bindings()),
        "hiperbolic" | "hiperbolica" => Ok(hiperbolic::bindings()),
        "metrics" | "metricas" => Ok(metrics::bindings()),
        "optimizers" | "optimizadores" | "optimizar" => Ok(optimizers::bindings()),
        "zipper" => Ok(zipper::bindings()),
        _ => Err(format!(
            "Librería no encontrada: '{}'. Librerías disponibles: computer, cuda, bpe, tokenizer, transformer, paths, processing, notebooks, python, time, hugging_face, data/datos, formats/formatos, constructors/constructores, vision, geometry, hiperbolic, metrics, optimizers/optimizadores, zipper",
            name
        )),
    }
}

/// Resuelve un acceso a miembro sobre un proxy (`computer.gpu`, etc.).
/// Marcar la resolución como "carga" queda en el intérprete.
pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    if path == "computer" || path.starts_with("computer.") {
        computer::resolve_member(path, member)
    } else if path == "cuda" || path.starts_with("cuda.") {
        cuda::resolve_member(path, member)
    } else if path == "bpe" || path.starts_with("bpe.") {
        bpe::resolve_member(path, member)
    } else if path == "tokenizer" || path.starts_with("tokenizer.") {
        tokenizer::resolve_member(path, member)
    } else if path == "transformer" || path.starts_with("transformer.") {
        transformer::resolve_member(path, member)
    } else if path == "paths" || path.starts_with("paths.") {
        paths::resolve_member(path, member)
    } else if path == "processing" || path.starts_with("processing.") {
        processing::resolve_member(path, member)
    } else if path == "notebooks" || path.starts_with("notebooks.") {
        notebooks::resolve_member(path, member)
    } else if path == "python" {
        python::resolve_member(path, member)
    } else if path == "time" {
        time::resolve_member(path, member)
    } else if path == "hugging_face"
        || path.starts_with("hugging_face.")
        || matches!(
            path,
            "hf" | "HuggingFace" | "huggingface" | "charge" | "Charge"
        )
    {
        hugging_face::resolve_member(path, member)
    } else if path == "data" || path == "datos" || path.starts_with("data.") {
        datos::resolve_member(path, member)
    } else if path == "formats" || path == "formatos" || path.starts_with("formats.") {
        formats::resolve_member(path, member)
    } else if path == "constructors"
        || path == "constructores"
        || path.starts_with("constructors.")
        || path.starts_with("constructores.")
    {
        constructors::resolve_member(path, member)
    } else if path == "vision" || path.starts_with("vision.") || path == "save" {
        // `save.frames(x)` es el alias global de `vision.burn.video(x)`.
        vision::resolve_member(path, member)
    } else if path == "geometry" || path.starts_with("geometry.") {
        geometry::resolve_member(path, member)
    } else if path == "hiperbolic" || path.starts_with("hiperbolic.") {
        hiperbolic::resolve_member(path, member)
    } else if path == "metrics" || path.starts_with("metrics.") {
        metrics::resolve_member(path, member)
    } else if path == "optimizers"
        || path == "optimizadores"
        || path == "optimizar"
        || path.starts_with("optimizers.")
    {
        optimizers::resolve_member(path, member)
    } else if path == "zipper" {
        zipper::resolve_member(path, member)
    } else {
        Err(format!("La librería '{}' no tiene '{}'", path, member))
    }
}

/// Llama una función nativa por su id completo (ej. "computer.os").
/// Recién acá se ejecuta código de la librería.
pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    if id.starts_with("computer.") {
        computer::call(id, args)
    } else if id.starts_with("cuda.") {
        cuda::call(id, args)
    } else if id.starts_with("bpe.") {
        bpe::call(id, args)
    } else if id.starts_with("tokenizer.") {
        tokenizer::call(id, args)
    } else if id.starts_with("transformer.") {
        transformer::call(id, args)
    } else if id.starts_with("paths.") {
        paths::call(id, args)
    } else if id.starts_with("processing.") {
        processing::call(id, args)
    } else if id.starts_with("notebooks.") {
        notebooks::call(id, args)
    } else if id.starts_with("python.") {
        python::call(id, args)
    } else if id.starts_with("time.") {
        time::call(id, args)
    } else if id.starts_with("hugging_face.") {
        hugging_face::call(id, args)
    } else if id.starts_with("data.") {
        datos::call(id, args)
    } else if id.starts_with("formats.") {
        formats::call(id, args)
    } else if id.starts_with("constructors.") {
        constructors::call(id, args)
    } else if id.starts_with("vision.") {
        vision::call(id, args)
    } else if id.starts_with("geometry.") {
        geometry::call(id, args)
    } else if id.starts_with("hiperbolic.") {
        hiperbolic::call(id, args)
    } else if id.starts_with("metrics.") {
        metrics::call(id, args)
    } else if id.starts_with("optimizers.") {
        optimizers::call(id, args)
    } else if id.starts_with("zipper.") {
        zipper::call(id, args)
    } else {
        Err(format!("Función de librería no encontrada: '{}'", id))
    }
}

/// Despacha un método sobre un `Value::Tokenizer(id)` a la librería BPE.
pub fn tokenizer_method(id: usize, name: &str, args: &[Value]) -> Result<Value, String> {
    tokenizer::tokenizer_method(id, name, args)
}

/// Miembros importables de una librería, para el comodín
/// `of <lib> collect *`. Las listas salen de las constantes
/// `MEMBERS` de cada módulo (y de los `resolve_member` sin constante);
/// un test acá adentro verifica que cada nombre resuelva.
pub fn member_names(name: &str) -> Result<Vec<String>, String> {
    let names: &[&str] = match name {
        "computer" => &[
            "gpu",
            "cuda",
            "processor",
            "os",
            "arch",
            "cores",
            "hostname",
            "env",
            "cwd",
            "home",
            "temp",
            "user",
            "pid",
            "info",
            "disk_memory",
            "uptime",
            "bateria",
        ],
        "cuda" => &[
            "available",
            "disponible",
            "enabled",
            "activo",
            "enable",
            "activar",
            "disable",
            "desactivar",
            "compiled",
            "compilado",
            "name",
            "nombre",
            "count",
            "dispositivos",
            "memory",
            "memoria",
            "precision",
            "info",
            "informacion",
        ],
        "bpe" => &["new", "load", "train", "train_file"],
        "tokenizer" => &["bpe", "load", "train", "train_file"],
        "transformer" => &[
            "embedding",
            "positional",
            "embed",
            "linear_layer",
            "linear",
            "softmax",
            "layernorm",
            "layernorm_var",
            "layernorm_params",
            "batchnorm_var",
            "batchnorm_params",
            "gelu",
            "sigmoid",
            "relu",
            "dropout",
            "attention",
            "attention_causal",
            "multihead_attention",
            "causal_mask",
            "block",
            "block_causal",
            "block_multihead",
        ],
        "paths" => &[
            "relative",
            "path",
            "normalize",
            "join",
            "dirname",
            "basename",
            "stem",
            "extension",
            "is_absolute",
            "is_relative",
            "with_extension",
            "absolute",
            "exists",
            "is_file",
            "is_dir",
            "list",
            "read",
            "write",
            "mkdir",
            "remove",
            "metadata",
            "append",
            "copy",
            "copiar",
            "move",
            "mover",
            "walk",
            "glob",
            "canonical",
            "realpath",
            "tamano_total",
        ],
        "processing" => &["run", "check", "output", "call", "which", "argv", "env"],
        "notebooks" => &["cell", "count", "eval", "file", "run", "run_math"],
        "python" => &["version", "path", "file", "exect"],
        "time" => &[
            "time",
            "sleep",
            "fecha",
            "formatear",
            "desde_texto",
            "cronometro",
            "duracion",
        ],
        "hugging_face" | "huggingface" | "hf" | "HuggingFace" | "charge" | "Charge" => &[
            "whoami",
            "user",
            "datasets",
            "dataset",
            "models",
            "model",
            "spaces",
            "space",
            "file",
            "download",
            "url",
            "charge",
            "file_rev",
            "download_rev",
            "url_rev",
            "archivos",
            "existe",
            "upload",
            "token_configurado",
        ],
        "data" | "datos" => &[
            "aplicar",
            "aumentar",
            "csv",
            "csv_text",
            "dataloader",
            "normalizar",
            "one_hot",
            "secuencias",
            "shuffle",
            "split",
            "a_json",
            "desde_json",
            "guardar_json",
            "leer_json",
        ],
        "constructors" | "constructores" => &[
            "training",
            "model",
            "data",
            "optimizer",
            "tokenizer",
            "chat",
            "describe",
        ],
        "vision" => &[
            "load",
            "create",
            "from_tensor",
            "save",
            "describe",
            "stats",
            "tensor",
            "tensor_norm",
            "histogram",
            "live",
            "free",
            "liberar",
            "memoria",
            "memory",
            "burn",
        ],
        "geometry" => &[
            "punto",
            "punto3",
            "suma",
            "resta",
            "escala",
            "norma",
            "normalizar",
            "producto_punto",
            "distancia",
            "punto_medio",
            "angulo_entre",
            "grados_a_radianes",
            "radianes_a_grados",
            "intervalo",
            "dentro_intervalo",
            "interseccion",
            "circulo",
            "rectangulo",
            "triangulo",
            "segmento",
            "dentro_circulo",
            "dentro_rectangulo",
            "dentro_triangulo",
            "se_cruzan",
            "rotar",
            "esfera",
            "caja",
            "dentro_esfera",
            "dentro_caja",
            "trasladar",
            "cuaternion",
            "q_multiplicar",
            "q_conjugado",
            "q_inverso",
            "q_norma",
            "q_normalizar",
            "desde_eje_angulo",
            "a_eje_angulo",
            "girar",
            "girar_eje",
            "desde_euler",
            "a_euler",
            "slerp",
        ],
        "hiperbolic" | "hiperbolica" => &[
            "sinh",
            "cosh",
            "tanh",
            "asinh",
            "acosh",
            "atanh",
            "distancia_disco",
            "punto_medio_disco",
            "punto_en_geodesica",
            "geodesica",
            "extremos",
            "paralelas_asintoticas",
            "ultraparalela",
            "angulos_triangulo",
            "area_triangulo",
            "area_poligono",
            "angulo_paralelismo",
            "distancia_semiplano",
            "geodesica_semiplano",
            "distancia_klein",
            "disco_a_semiplano",
            "semiplano_a_disco",
            "klein_a_disco",
            "disco_a_hiperboloide",
            "hiperboloide_a_disco",
            "distancia_hiperboloide",
            "isometria_disco",
            "isometria_disco_inversa",
            "trasladar_semiplano",
            "escalar_semiplano",
            "invertir_semiplano",
            "triangulo_lados",
            "triangulo_angulos",
        ],
        "metrics" | "metricas" => &[
            "sinh",
            "cosh",
            "tanh",
            "asinh",
            "acosh",
            "atanh",
            "media",
            "promedio_ventana",
            "perplejidad",
            "bits_por_caracter",
            "bits_por_byte",
            "gap",
            "accuracy",
            "accuracy_topk",
            "entropia",
            "mejor_val",
            "grad_norm",
            "norma_tras_clip",
            "porcentaje_clip",
            "norma_pesos",
            "ratio_actualizacion",
            "contar_explosiones",
            "varianza",
            "desviacion",
            "pendiente",
            "lr_cosine",
            "lr_escalones",
            "lr_exponencial",
            "eval",
            "split",
            "pasos_por_segundo",
            "tokens_por_segundo",
            "eta",
            "num_params",
            "memoria_params",
            "tamano_checkpoint",
            "flops",
            "epocas",
            "tokens_vistos",
            "exact_match",
            "accuracy_por_categoria",
            "accuracy_por_longitud",
            "cer",
            "wer",
            "bleu",
            "rouge1",
            "rouge_l",
            "palabras_validas",
            "formato_correcto",
            "longitud_promedio",
            "porcentaje_al_limite",
            "tasa_repeticion",
            "distinct1",
            "distinct2",
            "perplejidad_media",
            "tokens_por_caracter",
            "porcentaje_desconocidos",
            "tokens_por_ejemplo",
            "duplicados",
            "fuga",
            "distribucion_tokens",
            "vocab_usado",
            "error_absoluto_medio",
            "error_relativo_medio",
            "precision",
            "recall",
            "f1",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "metricas_macro",
            "metricas_clasificacion",
            "matriz_confusion",
            "f1_palabras",
            "f1_qa",
        ],
        "optimizers" | "optimizadores" | "optimizar" => &[
            "prune",
            "podar",
            "poda_porcentual",
            "ema_crear",
            "crear_ema",
            "ema_update",
            "actualizar_ema",
            "ema_apply",
            "aplicar_ema",
            "ema_restore",
            "restaurar_ema",
            "dropout",
            "guardia",
            "actualizar",
            "parar",
            "restaurar_mejor",
            "cuantizar",
            "desquantizar",
            "guardar_int8",
            "cargar_int8",
            "a_f32",
            "count_params",
            "contar_parametros",
            "resumen",
            "tamano_bytes",
            "tamano",
        ],
        "formats" | "formatos" => &[
            "formats",
            "formato",
            "nuevo",
            "new",
            "reservadas",
            "es_reservada",
        ],
        "zipper" => &["comprimir", "descomprimir", "listar", "leer"],
        _ => {
            return Err(format!(
                "Librería no encontrada: '{}' (sin miembros para el comodín collect *)",
                name
            ));
        }
    };
    Ok(names.iter().map(|s| s.to_string()).collect())
}

/// Despacha un método sobre un `Value::Format(id)` a la librería formats.
pub fn format_method(id: usize, name: &str, args: &[Value]) -> Result<Value, String> {
    formats::method(id, name, args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn member_names_resuelven_de_verdad() {
        // Cada nombre de la tabla del comodín tiene que resolver vía
        // resolve_member: si una librería renombra/quita un miembro,
        // la tabla queda vieja y este test lo caza.
        let libs = [
            "computer",
            "cuda",
            "bpe",
            "tokenizer",
            "transformer",
            "paths",
            "processing",
            "notebooks",
            "python",
            "time",
            "hugging_face",
            "data",
            "constructors",
            "vision",
            "geometry",
            "hiperbolic",
            "metrics",
            "optimizers",
            "formats",
        ];
        for lib in libs {
            let names = member_names(lib).unwrap_or_else(|e| panic!("{}: {}", lib, e));
            assert!(!names.is_empty(), "{} sin miembros", lib);
            for member in &names {
                assert!(
                    resolve_member(lib, member).is_ok(),
                    "{}.{} quedó en la tabla pero ya no resuelve",
                    lib,
                    member
                );
            }
        }
    }
}
