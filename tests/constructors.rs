//! Tests de integración de la librería constructors / constructores
//! (constructores de configuración con defaults, sobrescritura y validación).

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn ensure_end(source: &str) -> String {
    if source.trim_end().ends_with("<end>") {
        source.to_string()
    } else {
        format!("{}\n<end>\n", source.trim_end())
    }
}

fn run_source(label: &str, source: &str) -> Output {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path: PathBuf = std::env::temp_dir().join(format!(
        "tensorlang_constructors_{}_{}_{}_{}.tlang",
        label,
        std::process::id(),
        nanos,
        n
    ));
    fs::write(&path, ensure_end(source)).expect("escribir programa temporal");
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

fn assert_success(output: &Output) -> String {
    assert!(
        output.status.success(),
        "se esperaba exit 0 y se obtuvo {:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(output),
        stderr_of(output)
    );
    stdout_of(output)
}

fn assert_error_contains(output: &Output, needle: &str) {
    assert!(
        !output.status.success(),
        "se esperaba exit != 0 y se obtuvo {:?}\nstdout: {:?}",
        output.status,
        stdout_of(output)
    );
    assert!(
        stderr_of(output).contains(needle),
        "stderr {:?} debería contener {:?}",
        stderr_of(output),
        needle
    );
}

#[test]
fn collect_es_lazy_y_alias_constructores() {
    assert_eq!(
        assert_success(&run_source("lazy", "collect constructors\n")),
        ""
    );
    assert_eq!(
        assert_success(&run_source("lazy_alias", "collect constructores\n")),
        ""
    );
    let output = run_source(
        "alias_uso",
        "collect constructores\nlet cfg = constructores.training()\nwrite(cfg.steps)\n",
    );
    assert_eq!(assert_success(&output), "1000\n");
}

#[test]
fn sin_collect_falla() {
    let output = run_source("sin_collect", "write(constructors.training())\n");
    assert!(
        !output.status.success(),
        "sin collect debería fallar, stdout: {:?}",
        stdout_of(&output)
    );
}

#[test]
fn defaults_de_todas_las_configuraciones() {
    let source = r#"collect constructors
write(constructors.describe(constructors.training()))
write(constructors.describe(constructors.model()))
write(constructors.describe(constructors.data()))
write(constructors.describe(constructors.optimizer()))
write(constructors.describe(constructors.tokenizer()))
write(constructors.describe(constructors.chat()))
"#;
    let output = run_source("defaults", source);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 6, "stdout: {:?}", stdout);
    assert_eq!(
        lines[0],
        "training(steps=1000, epochs=none, batch_size=32, gradient_accumulation_steps=1, block_size=128, max_seq_len=128, lr=0.001, weight_decay=0.01, warmup_steps=50, lr_scheduler=\"cosine\", grad_clip=1, seed=42, device=\"auto\", precision=\"f32\", log_every=100, save_every=500, output_dir=\"./outputs\")"
    );
    assert_eq!(
        lines[1],
        "model(name=\"mini-llm\", vocab_size=2048, d_model=64, n_layers=2, n_heads=4, dropout=0, init_std=0.02)"
    );
    assert_eq!(
        lines[2],
        "data(path=\"\", format=\"txt\", shuffle=true, split=0.9, max_length=128, num_workers=0)"
    );
    assert_eq!(
        lines[3],
        "optimizer(name=\"adam\", lr=0.001, beta1=0.9, beta2=0.999, epsilon=0.00000001, alpha=0.99, momentum=0.9, weight_decay=0.01)"
    );
    assert_eq!(
        lines[4],
        "tokenizer(type=\"bpe\", vocab_size=2048, special_tokens=[])"
    );
    assert_eq!(
        lines[5],
        "chat(system_prompt=\"Eres un asistente útil.\", role_format=\"usuario: {user}\\nasistente: {assistant}\", max_prompt_len=256)"
    );
}

#[test]
fn campos_accesibles_con_punto() {
    let source = r#"collect constructors
let t = constructors.training()
write(t.steps)
write(t.epochs)
write(t.lr)
write(t.lr_scheduler)
let m = constructors.model()
write(m.name)
write(m.d_model)
write(m.n_heads)
let c = constructors.chat()
write(c.system_prompt)
write(c.max_prompt_len)
write(c.role_format)
"#;
    let output = run_source("campos", source);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 11, "stdout: {:?}", stdout);
    assert_eq!(lines[0], "1000");
    assert_eq!(lines[1], "", "epochs por defecto es none (Nil)");
    assert_eq!(lines[2], "0.001");
    assert_eq!(lines[3], "cosine");
    assert_eq!(lines[4], "mini-llm");
    assert_eq!(lines[5], "64");
    assert_eq!(lines[6], "4");
    assert_eq!(lines[7], "Eres un asistente útil.");
    assert_eq!(lines[8], "256");
    // La plantilla por defecto tiene un salto de línea real: la write de
    // role_format ocupa dos líneas ("usuario: {user}" y "asistente: ...").
    assert_eq!(lines[9], "usuario: {user}");
    assert_eq!(lines[10], "asistente: {assistant}");
}

#[test]
fn training_sobrescritura_parcial() {
    let source = r#"collect constructors
model {
    steps := 250
    batch_size := 8
    gradient_accumulation_steps := 4
    max_seq_len := 64
    lr := 0.0005
    lr_scheduler := "cosine"
    device := "cpu"
    precision := "bf16"
}
let cfg = constructors.training(model)
write(cfg.steps)
write(cfg.batch_size)
write(cfg.gradient_accumulation_steps)
write(cfg.block_size)
write(cfg.max_seq_len)
write(cfg.lr)
write(cfg.lr_scheduler)
write(cfg.device)
write(cfg.precision)
write(cfg.weight_decay)
write(cfg.seed)
write(cfg.output_dir)
"#;
    let output = run_source("training_override", source);
    assert_eq!(
        assert_success(&output),
        "250\n8\n4\n64\n64\n0.0005\ncosine\ncpu\nbf16\n0.01\n42\n./outputs\n"
    );
}

#[test]
fn training_warmup_por_defecto_es_5_porciento() {
    let source = r#"collect constructors
let a = constructors.training()
write(a.warmup_steps)
model {
    steps := 200
}
let b = constructors.training(model)
write(b.warmup_steps)
model {
    steps := 200
    warmup_steps := 7
}
let c = constructors.training(model)
write(c.warmup_steps)
model {
    steps := 40
}
let d = constructors.training(model)
write(d.warmup_steps)
"#;
    let output = run_source("warmup_default", source);
    assert_eq!(assert_success(&output), "50\n10\n7\n2\n");
}

#[test]
fn base_mas_sobrescritura_conserva_lo_demas() {
    let source = r#"collect constructors
model {
    name := "adamw"
    lr := 0.01
    weight_decay := 0.05
}
let base = constructors.optimizer(model)
model {
    lr := 0.002
}
let derivado = constructors.optimizer(base, model)
write(derivado.name)
write(derivado.lr)
write(derivado.weight_decay)
write(derivado.beta1)
write(base.lr)

model {
    max_seq_len := 48
}
let t = constructors.training(model)
model {
    block_size := 24
}
let t2 = constructors.training(t, model)
write(t.block_size)
write(t.max_seq_len)
write(t2.block_size)
write(t2.max_seq_len)
"#;
    let output = run_source("base_override", source);
    assert_eq!(
        assert_success(&output),
        "adamw\n0.002\n0.05\n0.9\n0.01\n48\n48\n24\n24\n"
    );
}

#[test]
fn data_acepta_ruta_y_sobrescrituras() {
    let source = r#"collect constructors
let a = constructors.data("corpus.txt")
write(a.path)
write(a.format)
write(a.shuffle)
write(a.split)
model {
    format := "jsonl"
    shuffle := false
    split := 0.8
    max_length := 64
    num_workers := 2
}
let b = constructors.data(a, model)
write(b.path)
write(b.format)
write(b.shuffle)
write(b.split)
write(b.max_length)
write(b.num_workers)
let c = constructors.data(model)
write(c.path)
write(c.num_workers)
"#;
    let output = run_source("data", source);
    assert_eq!(
        assert_success(&output),
        "corpus.txt\ntxt\ntrue\n0.9\ncorpus.txt\njsonl\nfalse\n0.8\n64\n2\n\n2\n"
    );
}

#[test]
fn epochs_y_special_tokens() {
    let source = r#"collect constructors
model {
    epochs := 3
}
let a = constructors.training(model)
write(a.epochs)
model {
    epochs := 0
}
let b = constructors.training(a, model)
write(constructors.describe(b))

model {
    special_tokens := "<pad>, <eos>, <unk>"
}
let k = constructors.tokenizer(model)
write(k.special_tokens)
model {
    special_tokens := "<bos>"
}
let k2 = constructors.tokenizer(model)
write(k2.special_tokens)
"#;
    let output = run_source("epochs_special", source);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 4, "stdout: {:?}", stdout);
    assert_eq!(lines[0], "3");
    assert!(
        lines[1].starts_with("training(steps=1000, epochs=none, "),
        "describe: {}",
        lines[1]
    );
    assert_eq!(lines[2], "[<pad>, <eos>, <unk>]");
    assert_eq!(lines[3], "[<bos>]");
}

#[test]
fn configuraciones_se_usan_para_entrenar() {
    let source = r#"collect constructors
collect bpe

model {
    name := "chat-mini"
    vocab_size := 24
    d_model := 8
    n_layers := 1
    n_heads := 2
    dropout := 0.0
}
let mc = constructors.model(model)
model {
    steps := 4
    batch_size := 2
    lr := 0.05
}
let tc = constructors.training(model)
model {
    type := "bpe"
    vocab_size := 24
}
let kc = constructors.tokenizer(model)
model {
    name := "adam"
    lr := 0.05
    weight_decay := 0.0
}
let oc = constructors.optimizer(model)
let chat = constructors.chat()

// El tokenizer respeta el vocab_size de su configuración.
let tok = bpe.train("hola hola hola", kc.vocab_size)
write(tok.vocab_size() <= kc.vocab_size)

// El modelo usa sus dimensiones para construir parámetros reales.
let w = linear_var(mc.d_model, mc.d_model)
let ids = tok.encode("hola")
let x = gather(linear_var(mc.d_model, mc.vocab_size), ids)
let logits = x @ w.T
write(logits.shape[1].item() == mc.d_model)

// El loop de entrenamiento usa steps y lr de las configuraciones.
let opt = adam([w], oc.lr, oc.weight_decay)
let total = 0
for i in 0..tc.steps {
    let loss = mse(w, w.detach())
    loss.backward()
    opt.step()
    opt.zero_grad()
    total = total + 1
}
write(total == tc.steps)
write(chat.system_prompt)
write(chat.max_prompt_len)
"#;
    let output = run_source("config_uso", source);
    assert_eq!(
        assert_success(&output),
        "true\ntrue\ntrue\nEres un asistente útil.\n256\n"
    );
}

#[test]
fn error_campo_desconocido() {
    let output = run_source(
        "desconocido",
        "collect constructors\nmodel { lrr := 0.1 }\nlet cfg = constructors.training(model)\n",
    );
    assert_error_contains(&output, "campo desconocido 'lrr'");
    assert_error_contains(&output, "Campos válidos");
    assert_error_contains(&output, "gradient_accumulation_steps");
}

#[test]
fn error_tipo_en_sobrescritura() {
    let output = run_source(
        "tipo_bool",
        "collect constructors\nmodel { batch_size := true }\nlet cfg = constructors.training(model)\n",
    );
    assert_error_contains(&output, "el campo 'batch_size'");
    assert_error_contains(&output, "debe ser un número entero");

    let output = run_source(
        "tipo_decimal",
        "collect constructors\nmodel { lr := \"rapido\" }\nlet cfg = constructors.training(model)\n",
    );
    assert_error_contains(&output, "el campo 'lr'");
    assert_error_contains(&output, "debe ser un número");
}

#[test]
fn errores_de_rango_y_enums_de_training() {
    let cases = [
        ("batch_size", "0", "mayor o igual que 1"),
        ("gradient_accumulation_steps", "0", "mayor o igual que 1"),
        ("block_size", "0", "mayor o igual que 1"),
        ("max_seq_len", "0", "mayor o igual que 1"),
        ("warmup_steps", "-1", "mayor o igual que 0"),
        ("lr", "-0.1", "mayor que 0"),
        ("lr", "0.0", "mayor que 0"),
        ("weight_decay", "-0.01", "mayor o igual que 0"),
        ("grad_clip", "-1.0", "mayor o igual que 0"),
        ("epochs", "-2", "entero positivo"),
        ("epochs", "1.5", "número entero"),
        (
            "lr_scheduler",
            "\"exponencial\"",
            "linear, cosine, constant",
        ),
        ("device", "\"tpu\"", "auto, cpu, gpu"),
        ("precision", "\"int8\"", "f32, f16, bf16"),
        ("output_dir", "42", "debe ser un texto"),
    ];
    for (field, value, expected) in cases {
        let source = format!(
            "collect constructors\nmodel {{ {} := {} }}\nlet cfg = constructors.training(model)\n",
            field, value
        );
        let output = run_source(&format!("training_{}_{}", field, value.len()), &source);
        assert_error_contains(&output, &format!("el campo '{}'", field));
        assert_error_contains(&output, expected);
    }
}

#[test]
fn errores_de_rango_y_enums_de_model() {
    let cases = [
        ("vocab_size", "0", "mayor o igual que 1"),
        ("d_model", "0", "mayor o igual que 1"),
        ("n_layers", "0", "mayor o igual que 1"),
        ("n_heads", "0", "mayor o igual que 1"),
        ("dropout", "1.0", "[0, 1)"),
        ("dropout", "-0.1", "[0, 1)"),
        ("init_std", "0.0", "mayor que 0"),
        ("name", "7", "debe ser un texto"),
    ];
    for (field, value, expected) in cases {
        let source = format!(
            "collect constructors\nmodel {{ {} := {} }}\nlet cfg = constructors.model(model)\n",
            field, value
        );
        let output = run_source(&format!("model_{}_{}", field, value.len()), &source);
        assert_error_contains(&output, &format!("el campo '{}'", field));
        assert_error_contains(&output, expected);
    }

    let output = run_source(
        "model_divisible",
        "collect constructors\nmodel { d_model := 33\nn_heads := 4 }\nlet cfg = constructors.model(model)\n",
    );
    assert_error_contains(&output, "divisible por n_heads");

    let output = run_source(
        "model_ok",
        "collect constructors\nmodel { d_model := 96\nn_heads := 4 }\nlet cfg = constructors.model(model)\nwrite(cfg.d_model)\nwrite(cfg.n_heads)\n",
    );
    assert_eq!(assert_success(&output), "96\n4\n");
}

#[test]
fn errores_de_rango_y_enums_de_data_optimizer_tokenizer_chat() {
    let cases = [
        ("data", "format := \"csv\"", "txt, jsonl"),
        ("data", "shuffle := \"si\"", "debe ser bool"),
        ("data", "split := 0.0", "(0, 1]"),
        ("data", "split := 1.2", "(0, 1]"),
        ("data", "max_length := 0", "mayor o igual que 1"),
        ("data", "num_workers := -1", "mayor o igual que 0"),
        ("data", "path := 123", "debe ser un texto"),
        (
            "optimizer",
            "name := \"nadam\"",
            "adam, adamw, sgd, rmsprop",
        ),
        ("optimizer", "lr := 0.0", "mayor que 0"),
        ("optimizer", "beta1 := 1.0", "[0, 1)"),
        ("optimizer", "beta2 := -0.1", "[0, 1)"),
        ("optimizer", "epsilon := 0.0", "mayor que 0"),
        ("optimizer", "weight_decay := -1.0", "mayor o igual que 0"),
        (
            "tokenizer",
            "type := \"wordpiece\"",
            "bpe, char, huggingface",
        ),
        ("tokenizer", "vocab_size := 0", "mayor o igual que 1"),
        ("tokenizer", "special_tokens := 3", "lista de textos"),
        ("chat", "role_format := \"usuario: {user}\"", "{assistant}"),
        ("chat", "system_prompt := 5", "debe ser un texto"),
        ("chat", "max_prompt_len := 0", "mayor o igual que 1"),
    ];
    for (constructor, override_text, expected) in cases {
        let source = format!(
            "collect constructors\nmodel {{ {} }}\nlet cfg = constructors.{}(model)\n",
            override_text, constructor
        );
        let output = run_source(
            &format!("cfg_{}_{}", constructor, override_text.len()),
            &source,
        );
        assert_error_contains(&output, expected);
    }

    let output = run_source(
        "chat_ok",
        r#"collect constructors
model {
    system_prompt := "Sos breve."
    role_format := "user: {user}\nassistant: {assistant}"
    max_prompt_len := 128
}
let cfg = constructors.chat(model)
write(cfg.system_prompt)
write(cfg.max_prompt_len)
write(cfg.role_format)
"#,
    );
    assert_eq!(
        assert_success(&output),
        "Sos breve.\n128\nuser: {user}\nassistant: {assistant}\n"
    );
}

#[test]
fn errores_de_uso_y_aridad() {
    let output = run_source(
        "tres_args",
        "collect constructors\nlet a = constructors.training()\nlet cfg = constructors.training(a, a, a)\n",
    );
    assert_error_contains(&output, "recibió 3");

    let output = run_source(
        "arg_numero",
        "collect constructors\nlet cfg = constructors.training(42)\n",
    );
    assert_error_contains(&output, "debe ser un modelo");

    let output = run_source(
        "base_numero",
        "collect constructors\nmodel { steps := 1 }\nlet a = constructors.training(model)\nlet cfg = constructors.training(42, a)\n",
    );
    assert_error_contains(&output, "primer argumento (base)");

    let output = run_source(
        "modelo_ajeno",
        "collect constructors\nlet a = constructors.model()\nlet cfg = constructors.training(a)\n",
    );
    assert_error_contains(&output, "campo desconocido 'name'");

    let output = run_source(
        "describe_sin_args",
        "collect constructors\nwrite(constructors.describe())\n",
    );
    assert_error_contains(&output, "espera 1 argumento");

    let output = run_source(
        "miembro_desconocido",
        "collect constructors\nwrite(constructors.noexiste())\n",
    );
    assert_error_contains(&output, "no tiene 'noexiste'");
    assert_error_contains(&output, "training");
}

#[test]
fn data_sobrescritura_texto_no_sugiere_ruta() {
    let output = run_source(
        "data_sobrescritura_texto",
        "collect constructors\nlet a = constructors.data(\"base.txt\")\nlet cfg = constructors.data(a, \"otra.txt\")\n",
    );
    assert_error_contains(&output, "las sobrescrituras deben ser un modelo");
    let stderr = stderr_of(&output);
    assert!(
        !stderr.contains("ruta de texto"),
        "con dos argumentos el segundo no admite ruta: {:?}",
        stderr
    );
}

#[test]
fn modelo_secciones_configs_y_general_conectan() {
    // model.configs guarda los parámetros; model.general los fusiona
    // con model.configs() y lo explícito después gana.
    let output = run_source(
        "secciones",
        concat!(
            "collect constructors\n",
            "model.configs {\n",
            "    steps := 100\n",
            "    lr := 0.1\n",
            "    seed := 42\n",
            "}\n",
            "model.general {\n",
            "    model.configs()\n",
            "    lr := 0.05\n",
            "}\n",
            "let cfg = constructors.training(model)\n",
            "write(cfg.steps)\n",
            "write(cfg.lr)\n",
            "write(cfg.seed)\n",
        ),
    );
    let stdout = assert_success(&output);
    assert_eq!(stdout, "100\n0.05\n42\n");
}

#[test]
fn modelo_plano_gana_sobre_secciones() {
    // Precedencia en constructors: configs < general < campos planos.
    let output = run_source(
        "precedencia",
        concat!(
            "collect constructors\n",
            "model {\n",
            "    lr := 0.9\n",
            "}\n",
            "model.configs {\n",
            "    lr := 0.1\n",
            "    steps := 10\n",
            "}\n",
            "let cfg = constructors.training(model)\n",
            "write(cfg.lr)\n",
            "write(cfg.steps)\n",
        ),
    );
    let stdout = assert_success(&output);
    assert_eq!(stdout, "0.9\n10\n");
}

#[test]
fn modelo_merge_sin_seccion_es_error() {
    let output = run_source(
        "merge_error",
        concat!(
            "collect constructors\n",
            "model.general {\n",
            "    model.configs()\n",
            "}\n",
            "write(1)\n",
        ),
    );
    assert_error_contains(&output, "no existe la sección");
}

#[test]
fn modelo_merge_autorreferido() {
    // model.general() adentro de una nueva model.general fusiona la
    // general anterior (snapshot), sin loop ni pérdida de campos.
    let output = run_source(
        "merge_auto",
        concat!(
            "collect constructors\n",
            "model.general {\n",
            "    x := 1\n",
            "}\n",
            "model.general {\n",
            "    model.general()\n",
            "    y := 2\n",
            "}\n",
            "write(model.general.x)\n",
            "write(model.general.y)\n",
        ),
    );
    let stdout = assert_success(&output);
    assert_eq!(stdout, "1\n2\n");
}

#[test]
fn dgen_basico() {
    let output = run_source(
        "dgen_basico",
        concat!(
            "dgen {\n",
            "    nombre := \"red\"\n",
            "    formato := \"pesos\"\n",
            "}\n",
            "write(dgen.nombre)\n",
            "write(dgen.formato)\n",
        ),
    );
    let stdout = assert_success(&output);
    assert_eq!(stdout, "red\npesos\n");
}

#[test]
fn dgen_independiente_de_model() {
    // dgen convive con model sin tocarlo: constructors sigue leyendo
    // solo model, y dgen guarda lo suyo aparte.
    let output = run_source(
        "dgen_independiente",
        concat!(
            "collect constructors\n",
            "model {\n",
            "    lr := 0.1\n",
            "}\n",
            "dgen {\n",
            "    etiqueta := \"exp1\"\n",
            "}\n",
            "let cfg = constructors.training(model)\n",
            "write(cfg.lr)\n",
            "write(dgen.etiqueta)\n",
        ),
    );
    let stdout = assert_success(&output);
    assert_eq!(stdout, "0.1\nexp1\n");
}

#[test]
fn dgen_se_redeclara_como_model_clasico() {
    let output = run_source(
        "dgen_redeclara",
        concat!(
            "dgen {\n",
            "    b := 2\n",
            "}\n",
            "dgen {\n",
            "    b := 3\n",
            "}\n",
            "write(dgen.b)\n",
        ),
    );
    let stdout = assert_success(&output);
    assert_eq!(stdout, "3\n");
}

#[test]
fn dgen_sigue_siendo_identificador() {
    let output = run_source("dgen_identificador", "let dgen = 5\nwrite(dgen)\n");
    let stdout = assert_success(&output);
    assert_eq!(stdout, "5\n");
}
