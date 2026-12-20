//! Tests de integración de la librería `hugging_face` (sin red salvo el
//! test marcado ignore, que se corre a mano con --ignored).

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn run_source(label: &str, source: &str) -> Output {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path: PathBuf = std::env::temp_dir().join(format!(
        "tensorlang_hf_{}_{}_{}_{}.tlang",
        label,
        std::process::id(),
        nanos,
        n
    ));
    fs::write(&path, source).expect("escribir programa temporal");
    let result = Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg(&path)
        .stdin(Stdio::null())
        .output();
    let _ = fs::remove_file(&path);
    result.expect("ejecutar el binario tensorlang")
}

fn stdout_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn dataset_sin_argumentos_falla_claro() {
    let output = run_source(
        "hf_sin_args",
        "collect hugging_face\nlet datos = hugging_face.dataset()\n<end>\n",
    );
    assert!(!output.status.success(), "stdout: {:?}", stdout_of(&output));
    assert!(
        stderr_of(&output).contains("dataset espera"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn miembro_desconocido_falla_claro() {
    let output = run_source(
        "hf_miembro_bad",
        "collect hugging_face\nlet x = hf.noexiste()\n<end>\n",
    );
    assert!(!output.status.success(), "stdout: {:?}", stdout_of(&output));
    assert!(
        stderr_of(&output).contains("no tiene"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

// Nuevos miembros: validaciones que fallan ANTES de tocar la red.

#[test]
fn whoami_sin_token_explicito_falla() {
    let output = run_source(
        "hf_whoami_sin_token",
        "collect hugging_face\nlet u = hugging_face.whoami(\"\")\nwrite(u.name)\n<end>\n",
    );
    assert!(!output.status.success(), "stdout: {:?}", stdout_of(&output));
    assert!(
        stderr_of(&output).contains("requiere un token"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn model_sin_argumentos_falla_claro() {
    let output = run_source(
        "hf_model_sin_args",
        "collect hugging_face\nlet m = hugging_face.model()\n<end>\n",
    );
    assert!(!output.status.success(), "stdout: {:?}", stdout_of(&output));
    assert!(
        stderr_of(&output).contains("model espera"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn datasets_limite_invalido_falla() {
    let output = run_source(
        "hf_datasets_limite",
        "collect hugging_face\nlet d = hugging_face.datasets(\"\", \"\", 0)\n<end>\n",
    );
    assert!(!output.status.success(), "stdout: {:?}", stdout_of(&output));
    assert!(
        stderr_of(&output).contains("límite entre 1 y 1000"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn collect_hf_alias_importa() {
    let output = run_source(
        "hf_alias_import",
        "collect hf\nlet m = hf.models(\"\", \"\", 1001)\n<end>\n",
    );
    assert!(!output.status.success(), "stdout: {:?}", stdout_of(&output));
    assert!(
        stderr_of(&output).contains("límite entre 1 y 1000"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn models_limite_invalido_falla() {
    let output = run_source(
        "hf_models_limite",
        "collect hugging_face\nlet m = hf.models(\"gpt2\", \"\", 1001)\n<end>\n",
    );
    assert!(!output.status.success(), "stdout: {:?}", stdout_of(&output));
    assert!(
        stderr_of(&output).contains("límite entre 1 y 1000"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn user_vacio_falla() {
    let output = run_source(
        "hf_user_vacio",
        "collect hugging_face\nlet u = hugging_face.user(\"\")\n<end>\n",
    );
    assert!(!output.status.success(), "stdout: {:?}", stdout_of(&output));
    assert!(
        stderr_of(&output).contains("no puede estar vacío"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn download_vacio_falla() {
    let output = run_source(
        "hf_download_vacio",
        "collect hugging_face\nlet r = hugging_face.download(\"\", \"a\", \"b\")\n<end>\n",
    );
    assert!(!output.status.success(), "stdout: {:?}", stdout_of(&output));
    assert!(
        stderr_of(&output).contains("no pueden estar vacíos"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn alias_charge_expone_modelos_y_valida_tipos() {
    let output = run_source(
        "hf_charge_model",
        "collect hugging_face\nlet m = charge.model(123)\n<end>\n",
    );
    assert!(!output.status.success(), "stdout: {:?}", stdout_of(&output));
    assert!(
        stderr_of(&output).contains("debe ser un stringt"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

// Red real a huggingface.co (modelo y listados públicos, sin token):
//   cargo test --test hugging_face -- --ignored
#[test]
#[ignore = "requiere red a huggingface.co"]
fn modelo_y_listados_publicos_reales() {
    let output = run_source(
        "hf_listados_real",
        concat!(
            "collect hugging_face\n",
            "let modelo = hf.model(\"gpt2\", \"\")\n",
            "write(modelo.name)\n",
            "write(modelo.pipeline_tag)\n",
            "let modelos = hf.models(\"gpt2\", \"\", 3)\n",
            "write(modelos.count >= 1)\n",
            "let datasets = hf.datasets(\"imdb\", \"\", 3)\n",
            "write(datasets.count >= 1)\n",
            "<end>\n",
        ),
    );
    assert!(
        output.status.success(),
        "stdout: {:?} stderr: {:?}",
        stdout_of(&output),
        stderr_of(&output)
    );
    let stdout = stdout_of(&output);
    assert!(stdout.contains("gpt2"), "stdout: {:?}", stdout);
    assert!(stdout.contains("text-generation"), "stdout: {:?}", stdout);
    assert_eq!(stdout.lines().filter(|line| *line == "true").count(), 2);
}

/// Red real a huggingface.co (dataset público, sin token):
///   cargo test --test hugging_face -- --ignored
#[test]
#[ignore = "requiere red a huggingface.co"]
fn dataset_publico_real_con_nombres_libres() {
    let output = run_source(
        "hf_real",
        concat!(
            "collect hugging_face\n",
            "let mi_repo = \"imdb\"\n",
            "let mi_token = \"\"\n",
            "let datos_cargados = charge.dataset(mi_repo, mi_token)\n",
            "write(datos_cargados.name)\n",
            "write(datos_cargados.downloads)\n",
            "<end>\n",
        ),
    );
    assert!(
        output.status.success(),
        "stdout: {:?} stderr: {:?}",
        stdout_of(&output),
        stderr_of(&output)
    );
    let stdout = stdout_of(&output);
    assert!(stdout.contains("imdb"), "stdout: {:?}", stdout);
}

/// Red real a huggingface.co (perfil público de usuario, sin token):
///   cargo test --test hugging_face -- --ignored
#[test]
#[ignore = "requiere red a huggingface.co"]
fn usuario_publico_real() {
    let output = run_source(
        "hf_user_real",
        concat!(
            "collect hugging_face\n",
            "let u = hugging_face.user(\"https://huggingface.co/julien-c/models\", \"\")\n",
            "write(u.name)\n",
            "write(u.fullname)\n",
            "write(u.is_pro)\n",
            "write(u.orgs)\n",
            "<end>\n",
        ),
    );
    assert!(
        output.status.success(),
        "stdout: {:?} stderr: {:?}",
        stdout_of(&output),
        stderr_of(&output)
    );
    let stdout = stdout_of(&output);
    assert!(stdout.contains("julien-c"), "stdout: {:?}", stdout);
    assert!(stdout.contains("Julien Chaumond"), "stdout: {:?}", stdout);
    assert!(
        stdout.lines().any(|line| line == "true"),
        "stdout: {:?}",
        stdout
    );
    assert!(stdout.contains("huggingface"), "stdout: {:?}", stdout);
}

#[test]
fn url_directa_sin_red() {
    let output = run_source(
        "hf_url",
        concat!(
            "collect hugging_face\n",
            "write(hugging_face.url(\"gpt2\", \"config.json\"))\n",
            "write(hf.url(\"https://huggingface.co/org/repo/tree/main\", \"/carpeta/mi archivo.txt\"))\n",
            "write(charge.url(\"@org/repo\", \"README.md\"))\n",
            "<end>\n",
        ),
    );
    assert!(
        output.status.success(),
        "stdout: {:?} stderr: {:?}",
        stdout_of(&output),
        stderr_of(&output)
    );
    assert_eq!(
        stdout_of(&output),
        concat!(
            "https://huggingface.co/gpt2/resolve/main/config.json\n",
            "https://huggingface.co/org/repo/resolve/main/carpeta/mi%20archivo.txt\n",
            "https://huggingface.co/org/repo/resolve/main/README.md\n",
        ),
        "stdout: {:?}",
        stdout_of(&output)
    );
}

#[test]
fn spaces_y_space_validan_sin_red() {
    let bad_limit = run_source(
        "hf_spaces_limit",
        concat!(
            "collect hugging_face\n",
            "let s = hugging_face.spaces(\"\", \"\", 0)\n",
            "<end>\n",
        ),
    );
    assert!(
        !bad_limit.status.success(),
        "stdout: {:?}",
        stdout_of(&bad_limit)
    );
    assert!(
        stderr_of(&bad_limit).contains("límite entre 1 y 1000"),
        "stderr: {:?}",
        stderr_of(&bad_limit)
    );

    let bad_repo = run_source(
        "hf_space_vacio",
        concat!(
            "collect hugging_face\n",
            "let s = hugging_face.space(\"\")\n",
            "<end>\n",
        ),
    );
    assert!(
        !bad_repo.status.success(),
        "stdout: {:?}",
        stdout_of(&bad_repo)
    );
    assert!(
        stderr_of(&bad_repo).contains("el repo está vacío"),
        "stderr: {:?}",
        stderr_of(&bad_repo)
    );

    let bad_query = run_source(
        "hf_spaces_tipo",
        concat!(
            "collect hugging_face\n",
            "let s = hf.spaces(123)\n",
            "<end>\n",
        ),
    );
    assert!(
        !bad_query.status.success(),
        "stdout: {:?}",
        stdout_of(&bad_query)
    );
    assert!(
        stderr_of(&bad_query).contains("debe ser un stringt"),
        "stderr: {:?}",
        stderr_of(&bad_query)
    );

    let bad_url_arity = run_source(
        "hf_url_arity",
        concat!(
            "collect hugging_face\n",
            "let u = hugging_face.url(\"gpt2\")\n",
            "<end>\n",
        ),
    );
    assert!(
        !bad_url_arity.status.success(),
        "stdout: {:?}",
        stdout_of(&bad_url_arity)
    );
    assert!(
        stderr_of(&bad_url_arity).contains("espera (repo, archivo)"),
        "stderr: {:?}",
        stderr_of(&bad_url_arity)
    );

    let bad_url_type = run_source(
        "hf_url_tipo",
        concat!(
            "collect hugging_face\n",
            "let u = hugging_face.url(123, \"x\")\n",
            "<end>\n",
        ),
    );
    assert!(
        !bad_url_type.status.success(),
        "stdout: {:?}",
        stdout_of(&bad_url_type)
    );
    assert!(
        stderr_of(&bad_url_type).contains("debe ser un stringt"),
        "stderr: {:?}",
        stderr_of(&bad_url_type)
    );
}
