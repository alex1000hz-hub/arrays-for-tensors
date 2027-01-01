use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, Write};
use std::rc::Rc;

use crate::ast::{
    AssemblyInstr, AssemblyOperand, BinOp, CompGen, Expr, IndexArg, InterpPart, ModelItem, Stmt,
    UnOp,
};
use crate::tensor::{
    check_shape_limit, format_shape, DType, Device, ElemOp, ReduceKind, Selection, Tensor,
    UnaryKind,
};
use crate::value::{next_var_id, Value, VarHandle, VarOp, VarState};

/// Sesión REPL: un solo intérprete vivo entre bloques, para que
/// `let`, funciones, collects y `export` persistan de un `<end>` al
/// siguiente (antes cada bloque corría con intérprete fresco).
/// El programa de cada bloque se filtra (`Box::leak`) porque la
/// tabla de funciones guarda referencias a sus cuerpos.
pub struct Repl {
    inner: Interpreter<'static>,
}

impl Repl {
    pub fn new() -> Self {
        let mut inner = Interpreter::new();
        let (here, out) = source_dirs(None);
        inner.define("__here__".to_string(), Value::Str(here));
        inner.define("__out__".to_string(), Value::Str(out));
        Repl { inner }
    }

    pub fn run_block(&mut self, src: &str) -> Result<(), String> {
        let tokens = crate::lexer::tokenize(src)?;
        let (program, lines) = crate::parser::Parser::new(tokens).parse_program_with_lines()?;
        let program: &[Stmt] = Box::leak(program.into_boxed_slice());
        let mut index = 0usize;
        while index < program.len() {
            let stmt = &program[index];
            let line = lines.get(index).copied().unwrap_or(1);
            match self.inner.exec_stmt(stmt) {
                Ok(Flow::Normal) => {
                    index += 1;
                }
                Ok(Flow::Return(_)) => break,
                Ok(Flow::Break) => {
                    return Err(format!("Error en línea {}: break fuera de un bucle", line));
                }
                Ok(Flow::Continue) => {
                    return Err(format!(
                        "Error en línea {}: continue fuera de un bucle",
                        line
                    ));
                }
                Err(e) => return Err(format!("Error en línea {}: {}", line, e)),
            }
        }
        Ok(())
    }
}

/// Como `run`, pero definiendo `__here__` (carpeta del archivo fuente,
/// con `/` final) y `__out__` (su carpeta padre) en el ámbito global.
/// Sin archivo (REPL) valen la carpeta actual y su padre.
pub fn run_with_source_path(
    program: &crate::ast::Program,
    lines: &[usize],
    source_path: Option<&str>,
) -> Result<(), String> {
    let mut interpreter = Interpreter::new();
    let (here, out) = source_dirs(source_path);
    interpreter.define("__here__".to_string(), Value::Str(here));
    interpreter.define("__out__".to_string(), Value::Str(out));
    // Itera los statements de nivel superior con su línea, para que un
    // error de runtime diga dónde falló el statement (mismo formato que
    // los errores de sintaxis: "Error en línea N: ...").
    let result = (|| -> Result<(), String> {
        let mut index = 0usize;
        while index < program.len() {
            let stmt = &program[index];
            let line = lines.get(index).copied().unwrap_or(1);
            match interpreter.exec_stmt(stmt) {
                Ok(Flow::Normal) => {
                    index += 1;
                }
                Ok(flow) => {
                    return match flow {
                        Flow::Normal => Ok(()),
                        Flow::Return(_) => Ok(()),
                        Flow::Break => Err("break fuera de un bucle".to_string()),
                        Flow::Continue => Err("continue fuera de un bucle".to_string()),
                    };
                }
                Err(e) => return Err(format!("Error en línea {}: {}", line, e)),
            }
        }
        Ok(())
    })();
    // Cierra los archivos que el programa haya dejado abiertos, incluso
    // si terminó con error, para no dejar handles del sistema operativo.
    crate::files::close_all();
    result
}

/// Evalúa una sola expresión suelta (ej. una fórmula tensorial de una
/// nota) en un intérprete nuevo, sin archivo asociado.
pub fn eval_expression_text(text: &str) -> Result<Value, String> {
    let tokens = crate::lexer::tokenize(text)?;
    let mut parser = crate::parser::Parser::new(tokens);
    let program = parser.parse_program()?;
    if program.len() != 1 {
        return Err("se esperaba una sola expresión".to_string());
    }
    match &program[0] {
        Stmt::Expr(expr) => {
            let mut interpreter = Interpreter::new();
            interpreter.eval_expr(expr)
        }
        _ => Err("se esperaba una expresión".to_string()),
    }
}

fn normalize_dir_path(path: &std::path::Path) -> String {
    let text = path.to_string_lossy().replace('\\', "/");
    if text.ends_with('/') {
        text
    } else {
        format!("{}/", text.trim_end_matches('/'))
    }
}

fn source_dirs(source_path: Option<&str>) -> (String, String) {
    let here = match source_path {
        Some(path) => {
            let absolute =
                std::path::absolute(path).unwrap_or_else(|_| std::path::PathBuf::from(path));
            absolute
                .parent()
                .map(|parent| parent.to_path_buf())
                .unwrap_or_else(|| std::path::PathBuf::from("."))
        }
        None => std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(".")),
    };
    let out = here
        .parent()
        .map(|parent| parent.to_path_buf())
        .unwrap_or_else(|| here.clone());
    (normalize_dir_path(&here), normalize_dir_path(&out))
}

/// Flujo interno de ejecución de sentencias: cómo termina un bloque.
#[derive(Debug, Clone)]
enum Flow {
    Normal,
    Return(Value),
    Break,
    Continue,
}

struct LoaderState {
    x: Tensor,
    y: Tensor,
    batch: usize,
    shuffle: bool,
    seed: u64,
    epoch: u64,
    order: Vec<usize>,
    cursor: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum OptKind {
    Adam,
    Rmsprop,
    Sgd,
    Lion,
}

struct AdamState {
    params: Vec<VarHandle>,
    lr: f64,
    weight_decay: f64,
    kind: OptKind,
    beta1: f64,
    beta2: f64,
    epsilon: f64,
    alpha: f64,
    momentum: f64,
    m: Vec<Tensor>,
    v: Vec<Tensor>,
    velocity: Vec<Tensor>,
    t: i64,
}

/// Estado EMA de la librería `optimizers` (promedio móvil exponencial
/// de los pesos): `shadow` acumula el promedio, `original` guarda los
/// pesos al crear para poder restaurar.
struct EmaState {
    params: Vec<VarHandle>,
    factor: f64,
    shadow: Vec<Tensor>,
    original: Vec<Tensor>,
    paso: i64,
}

/// Guardia anti-overfitting de `optimizers`: vigila la pérdida de
/// validación, guarda el mejor snapshot de pesos y dice cuándo parar.
struct GuardiaState {
    params: Vec<VarHandle>,
    paciencia: i64,
    mejor_val: f64,
    mejor_snapshot: Vec<Tensor>,
    sin_mejora: i64,
    paso: i64,
    parar: bool,
}

const MAX_CALL_DEPTH: usize = 25;
const MAX_LOOP_STEPS: usize = 1000000;
const MAX_STRING_CHARS: usize = 1_000_000;
const MAX_LIST_ITEMS: usize = 1_000_000;
const MAX_LIST_DEPTH: usize = 100;

/// Contrato de una función `tree`: tipos de parámetros y tipo
/// prometido de retorno. Las funciones `let` viejas no tienen
/// contrato (sin chequeo).
#[derive(Clone)]
struct Contract {
    params: Vec<(String, Option<String>)>,
    ret: Option<String>,
    needs: Vec<Expr>,
    gives: Option<Box<Expr>>,
}

type TreeParams<'a> = &'a [(String, Option<String>)];
type TreeBody<'a> = &'a [Stmt];

/// Modo fijo de una función declarada por el usuario: cada función
/// queda fijada como compilada o interpretada en su primer uso, y
/// mezclar modos es error (ver `check_fn_kind`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum FnKind {
    Compiled,
    Interpreted,
}

impl FnKind {
    fn label(self) -> &'static str {
        match self {
            FnKind::Compiled => "compilada",
            FnKind::Interpreted => "interpretada",
        }
    }
}

/// Nombres que el despacho de llamadas ya resuelve sin ser
/// funciones del usuario (builtins). Cosechado de los brazos
/// `name == "..."` y de `tensor_builtin` en `eval_call`: si se
/// agrega un builtin nuevo, sumarlo acá o `check` lo va a marcar.
const BUILTIN_NAMES: &[&str] = &[
    "accuracy",
    "adam",
    "adamw",
    "arange",
    "assert",
    "binary_cross_entropy",
    "cargar_int8",
    "clip_grad",
    "clip_grad_value",
    "cross_entropy",
    "eye",
    "gather",
    "grad_norm",
    "guardar_int8",
    "input",
    "linear_var",
    "lion",
    "lista",
    "list",
    "load_params",
    "mse",
    "num_params",
    "ones",
    "open",
    "rand",
    "randn",
    "rmsprop",
    "save_params",
    "seed",
    "semilla",
    "sgd",
    "sgd_step",
    "sum",
    "tensor",
    "var",
    "write",
    "zero_grad",
    "zeros",
];

/// Chequeo estático de un programa (`tensorlang check`): la misma
/// etapa de compilación de `compiled` (división/módulo por cero
/// literal) más llamadas a funciones no definidas. No ejecuta nada
/// del programa. Los nombres definidos se juntan de forma permisiva
/// (declaraciones en cualquier bloque + bindings de collect/of) para
/// no dar falsos positivos; los builtins salen de `BUILTIN_NAMES`.
pub fn check_program(stmts: &[Stmt]) -> Result<(), String> {
    let interp = Interpreter::new();
    for stmt in stmts {
        interp.compile_check_stmt(stmt)?;
    }
    let mut defined: HashSet<String> = HashSet::new();
    collect_defined(stmts, &mut defined)?;
    for stmt in stmts {
        check_calls_stmt(stmt, &defined)?;
    }
    Ok(())
}

fn collect_defined(stmts: &[Stmt], defined: &mut HashSet<String>) -> Result<(), String> {
    for stmt in stmts {
        match stmt {
            Stmt::FnDecl { name, params, body } => {
                defined.insert(name.clone());
                for param in params {
                    defined.insert(param.clone());
                }
                collect_defined(body, defined)?;
            }
            Stmt::TreeDecl {
                name, params, body, ..
            } => {
                defined.insert(name.clone());
                for (param, _) in params {
                    defined.insert(param.clone());
                }
                collect_defined(body, defined)?;
            }
            Stmt::Let { name, .. } | Stmt::Assign(name, _) | Stmt::ConstDecl { name, .. } => {
                defined.insert(name.clone());
            }
            Stmt::For { var, body, .. } | Stmt::ForEach { var, body, .. } => {
                defined.insert(var.clone());
                collect_defined(body, defined)?;
            }
            Stmt::When { arms, else_body } => {
                for (_, body) in arms {
                    collect_defined(body, defined)?;
                }
                if let Some(else_body) = else_body {
                    collect_defined(else_body, defined)?;
                }
            }
            Stmt::ModelDecl { .. } => {
                defined.insert("model".to_string());
            }
            Stmt::DgenDecl { .. } => {
                defined.insert("dgen".to_string());
            }
            Stmt::Collect { name, alias } => {
                for (binding, _) in crate::libraries::import(name)? {
                    defined.insert(binding);
                }
                if let Some(alias) = alias {
                    defined.insert(alias.clone());
                }
            }
            Stmt::CollectFrom {
                library,
                wildcard,
                members,
            } => {
                let _ = crate::libraries::import(library)?;
                if *wildcard {
                    for member in crate::libraries::member_names(library)? {
                        defined.insert(member);
                    }
                } else {
                    for (member, alias) in members {
                        defined.insert(alias.clone().unwrap_or_else(|| member.clone()));
                    }
                }
            }
            Stmt::ImportFromFile { members, .. } => {
                // Sin tocar disco: el chequeo es permisivo (la corrida
                // resuelve contra __here__ y valida existencia ahí).
                for (member, alias) in members {
                    defined.insert(alias.clone().unwrap_or_else(|| member.clone()));
                }
            }
            Stmt::TestBlock { body, .. } => collect_defined(body, defined)?,
            Stmt::CompiledBlock { body } => collect_defined(body, defined)?,
            Stmt::LaunchBlock { body } => collect_defined(body, defined)?,
            Stmt::LaunchSource { .. } => {}
            Stmt::Trial {
                body,
                handlers,
                final_body,
            } => {
                collect_defined(body, defined)?;
                for h in handlers {
                    collect_defined(&h.body, defined)?;
                }
                if let Some(final_stmts) = final_body {
                    collect_defined(final_stmts, defined)?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn check_calls_stmt(stmt: &Stmt, defined: &HashSet<String>) -> Result<(), String> {
    match stmt {
        Stmt::Let { value, .. }
        | Stmt::ConstDecl { value, .. }
        | Stmt::Assign(_, value)
        | Stmt::Return(value)
        | Stmt::Expr(value) => check_calls_expr(value, defined),
        Stmt::When { arms, else_body } => {
            for (cond, body) in arms {
                check_calls_expr(cond, defined)?;
                for stmt in body {
                    check_calls_stmt(stmt, defined)?;
                }
            }
            if let Some(else_body) = else_body {
                for stmt in else_body {
                    check_calls_stmt(stmt, defined)?;
                }
            }
            Ok(())
        }
        Stmt::For {
            start,
            end,
            step,
            body,
            ..
        } => {
            check_calls_expr(start, defined)?;
            check_calls_expr(end, defined)?;
            if let Some(step) = step {
                check_calls_expr(step, defined)?;
            }
            for stmt in body {
                check_calls_stmt(stmt, defined)?;
            }
            Ok(())
        }
        Stmt::ForEach { iterable, body, .. } => {
            check_calls_expr(iterable, defined)?;
            for stmt in body {
                check_calls_stmt(stmt, defined)?;
            }
            Ok(())
        }
        Stmt::ModelDecl { items, .. } => {
            for item in items {
                if let ModelItem::Field(_, expr) = item {
                    check_calls_expr(expr, defined)?;
                }
            }
            Ok(())
        }
        Stmt::DgenDecl { fields } => {
            for (_, expr) in fields {
                check_calls_expr(expr, defined)?;
            }
            Ok(())
        }
        Stmt::FnDecl { body, .. } => {
            for stmt in body {
                check_calls_stmt(stmt, defined)?;
            }
            Ok(())
        }
        Stmt::TreeDecl {
            needs, gives, body, ..
        } => {
            for expr in needs {
                check_calls_expr(expr, defined)?;
            }
            if let Some(gives) = gives {
                check_calls_expr(gives, defined)?;
            }
            for stmt in body {
                check_calls_stmt(stmt, defined)?;
            }
            Ok(())
        }
        Stmt::TestBlock { body, .. } => {
            for stmt in body {
                check_calls_stmt(stmt, defined)?;
            }
            Ok(())
        }
        Stmt::CompiledBlock { body } => {
            for stmt in body {
                check_calls_stmt(stmt, defined)?;
            }
            Ok(())
        }
        Stmt::LaunchBlock { body } => {
            for stmt in body {
                check_calls_stmt(stmt, defined)?;
            }
            Ok(())
        }
        Stmt::LaunchSource { expr } => check_calls_expr(expr, defined),
        Stmt::Trial {
            body,
            handlers,
            final_body,
        } => {
            for stmt in body {
                check_calls_stmt(stmt, defined)?;
            }
            for h in handlers {
                for stmt in &h.body {
                    check_calls_stmt(stmt, defined)?;
                }
            }
            if let Some(final_stmts) = final_body {
                for stmt in final_stmts {
                    check_calls_stmt(stmt, defined)?;
                }
            }
            Ok(())
        }
        Stmt::CompiledCall { expr } => check_calls_expr(expr, defined),
        _ => Ok(()),
    }
}

fn check_calls_expr(expr: &Expr, defined: &HashSet<String>) -> Result<(), String> {
    match expr {
        Expr::Call(name, args) => {
            if !defined.contains(name) && !BUILTIN_NAMES.contains(&name.as_str()) {
                return Err(format!(
                    "función no definida: '{}' (check estático: no está declarada con let/tree, importada con collect/of, ni es builtin)",
                    name
                ));
            }
            for arg in args {
                check_calls_expr(arg, defined)?;
            }
            Ok(())
        }
        Expr::Binary(left, _, right) => {
            check_calls_expr(left, defined)?;
            check_calls_expr(right, defined)
        }
        Expr::Unary(_, inner) => check_calls_expr(inner, defined),
        Expr::Member(inner, _) => check_calls_expr(inner, defined),
        Expr::MethodCall(inner, _, args) => {
            check_calls_expr(inner, defined)?;
            for arg in args {
                check_calls_expr(arg, defined)?;
            }
            Ok(())
        }
        Expr::Array(elems) => {
            for elem in elems {
                check_calls_expr(elem, defined)?;
            }
            Ok(())
        }
        Expr::Index(recv, args) => {
            check_calls_expr(recv, defined)?;
            for arg in args {
                match arg {
                    IndexArg::Single(e) => check_calls_expr(e, defined)?,
                    IndexArg::Slice(a, b, c) => {
                        for part in [a, b, c].into_iter().flatten() {
                            check_calls_expr(part, defined)?;
                        }
                    }
                }
            }
            Ok(())
        }
        Expr::InterpStr(parts) => {
            for part in parts {
                if let InterpPart::Value(inner, _) = part {
                    check_calls_expr(inner, defined)?;
                }
            }
            Ok(())
        }
        Expr::ModelLit(fields) => {
            for (_, field_expr) in fields {
                check_calls_expr(field_expr, defined)?;
            }
            Ok(())
        }
        Expr::Comprehension { value, gens } => {
            check_calls_expr(value, defined)?;
            for gen in gens {
                match gen {
                    CompGen::For(_, iterable) => check_calls_expr(iterable, defined)?,
                    CompGen::If(cond) => check_calls_expr(cond, defined)?,
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Corre los bloques `test "..."` de un programa (`tensorlang test`):
/// primero el nivel superior como setup (los tests solo se registran),
/// después cada test en su scope aislado, reportando PASS/FAIL sin
/// cortar. Devuelve (pasados, total). Aborta con Err solo si el setup
/// (lo de afuera de los tests) falla.
pub fn run_tests_with_source_path(
    program: &crate::ast::Program,
    lines: &[usize],
    source_path: Option<&str>,
) -> Result<(usize, usize), String> {
    let mut interpreter = Interpreter::new();
    let (here, out) = source_dirs(source_path);
    interpreter.define("__here__".to_string(), Value::Str(here));
    interpreter.define("__out__".to_string(), Value::Str(out));
    for (index, stmt) in program.iter().enumerate() {
        let line = lines.get(index).copied().unwrap_or(1);
        match interpreter.exec_stmt(stmt) {
            Ok(Flow::Normal) => {}
            Ok(Flow::Return(_)) => break,
            Ok(Flow::Break) => {
                return Err(format!("Error en línea {}: break fuera de un bucle", line))
            }
            Ok(Flow::Continue) => {
                return Err(format!(
                    "Error en línea {}: continue fuera de un bucle",
                    line
                ));
            }
            Err(e) => return Err(format!("Error en línea {}: {}", line, e)),
        }
    }
    let tests = std::mem::take(&mut interpreter.test_blocks);
    let mut passed = 0usize;
    for (name, body) in &tests {
        interpreter.scopes.push(HashMap::new());
        let result = interpreter.exec_block(body);
        interpreter.scopes.pop();
        match result {
            Ok(Flow::Normal) | Ok(Flow::Return(_)) => {
                passed += 1;
                println!("PASS: {}", name);
            }
            Ok(Flow::Break) => println!("FAIL: {} — break fuera de un bucle", name),
            Ok(Flow::Continue) => println!("FAIL: {} — continue fuera de un bucle", name),
            Err(e) => println!("FAIL: {} — {}", name, e),
        }
    }
    Ok((passed, tests.len()))
}

/// Entornos instalados junto al ejecutable actual (los que el Setup
/// puede dejar: CLI, Default GTK4, Nuklear, tkinter), detectados en
/// disco. Lo usan el comando `tensorlang <<configs>>`, la sentencia
/// `<<configs>>` del lenguaje y el shell del REPL (`/configs`).
pub fn environment_report() -> String {
    let exe = std::env::current_exe().unwrap_or_default();
    let dir = exe.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    let mut out = String::new();
    for (name, rel) in [
        ("CLI (tensorlang.exe)", "tensorlang.exe"),
        ("Default (GTK4)", "tensorlang-gui.exe"),
        ("Nuklear", "tensorlang-nuklear.exe"),
        ("tkinter (Python)", "gui_tk/tensorlang_tk.py"),
    ] {
        let full = dir.join(rel);
        // En Linux el binario no lleva .exe: se acepta sin la extensión.
        let alt = rel
            .strip_suffix(".exe")
            .map(|stem| dir.join(stem))
            .filter(|p| p.is_file());
        let found = if full.is_file() { Some(full) } else { alt };
        match found {
            Some(p) => {
                out.push_str(&format!("- {}: Instalado ({})\n", name, p.display()));
            }
            None => {
                out.push_str(&format!("- {}: No instalado\n", name));
            }
        }
    }
    out.trim_end().to_string()
}

/// Reporte completo de `<<configs>>`: versión, ejecutable y entornos.
pub fn configs_report() -> String {
    let exe = std::env::current_exe().unwrap_or_default();
    format!(
        "TensorLang {}\nEjecutable: {}\n\nEnvironment:\n{}",
        env!("CARGO_PKG_VERSION"),
        exe.display(),
        environment_report()
    )
}

/// Etapa de ensamblado: traduce las instrucciones a su forma
/// ejecutable y las corre en una mini-VM de registros. Esto NO es
/// compilar: es ensamblar (instrucción legible → instrucción de la VM).
fn run_assembly(instrs: &[AssemblyInstr]) {
    let mut regs: HashMap<&str, i64> =
        HashMap::from([("rax", 0), ("rbx", 0), ("rcx", 0), ("rdx", 0)]);
    fn value_of(regs: &HashMap<&str, i64>, operand: &AssemblyOperand) -> i64 {
        match operand {
            AssemblyOperand::Imm(n) => *n,
            // El parser ya validó que el registro existe.
            AssemblyOperand::Reg(r) => regs[r.as_str()],
        }
    }
    for instr in instrs {
        match instr {
            AssemblyInstr::Mov(reg, operand) => {
                let v = value_of(&regs, operand);
                regs.insert(reg.as_str(), v);
            }
            AssemblyInstr::Add(reg, operand) => {
                let v = value_of(&regs, operand);
                let cur = regs[reg.as_str()];
                regs.insert(reg.as_str(), cur.wrapping_add(v));
            }
            AssemblyInstr::Sub(reg, operand) => {
                let v = value_of(&regs, operand);
                let cur = regs[reg.as_str()];
                regs.insert(reg.as_str(), cur.wrapping_sub(v));
            }
            AssemblyInstr::Print(reg) => println!("{}", regs[reg.as_str()]),
        }
    }
}

struct Interpreter<'a> {
    scopes: Vec<HashMap<String, Value>>,
    // `let f(...)`: nombres del AST. `tree f(...)`: tuplas del AST
    // (nombre, tipo opcional); se unifican derivando nombres al llamar.
    functions: HashMap<String, (&'a [String], &'a [Stmt])>,
    tree_functions: HashMap<String, (TreeParams<'a>, TreeBody<'a>)>,
    contracts: HashMap<String, Contract>,
    loaded: HashSet<String>,
    optimizers: Vec<AdamState>,
    ema_states: Vec<EmaState>,
    guardias: Vec<GuardiaState>,
    loaders: Vec<LoaderState>,
    call_depth: usize,
    steps: usize,
    /// Modo fijo (compilada/interpretada) ya fijado por función.
    fn_kinds: HashMap<String, FnKind>,
    /// > 0 mientras se ejecuta adentro de un `compiled`.
    compiled_depth: usize,
    /// Anidamiento actual de `export "..."` (guarda anti-ciclos).
    export_depth: usize,
    /// Anidamiento actual de `launch("...")` (guarda anti-recursión).
    launch_depth: usize,
    /// Bloques `test "..."` registrados al correr (solo corren con
    /// `tensorlang test`, nunca en la corrida normal).
    test_blocks: Vec<(String, &'a [Stmt])>,
    /// Nombres declarados con `const`: no se pueden reasignar ni
    /// redeclarar con `let`.
    consts: HashSet<String>,
}

impl<'a> Interpreter<'a> {
    fn new() -> Self {
        Interpreter {
            scopes: vec![HashMap::new()],
            functions: HashMap::new(),
            tree_functions: HashMap::new(),
            contracts: HashMap::new(),
            loaded: HashSet::new(),
            optimizers: Vec::new(),
            ema_states: Vec::new(),
            guardias: Vec::new(),
            loaders: Vec::new(),
            call_depth: 0,
            steps: 0,
            fn_kinds: HashMap::new(),
            compiled_depth: 0,
            export_depth: 0,
            launch_depth: 0,
            test_blocks: Vec::new(),
            consts: HashSet::new(),
        }
    }

    /// Ruta de un export/of-import: absoluta tal cual; relativa contra
    /// la carpeta del archivo actual (`__here__`), o sea el hermano.
    fn resolve_export_path(&self, path: &str) -> std::path::PathBuf {
        if std::path::Path::new(path).is_absolute() {
            return std::path::PathBuf::from(path);
        }
        match self.lookup("__here__") {
            Some(Value::Str(here)) if !here.is_empty() => std::path::Path::new(&here).join(path),
            _ => std::path::PathBuf::from(path),
        }
    }

    /// Lee y parsea el archivo de un export/of-import. El AST se filtra
    /// (`Box::leak`) porque la tabla de funciones guarda referencias a
    /// params/cuerpos con la vida del intérprete (acotado por la guarda
    /// de profundidad de `export`).
    fn load_export_program(
        &self,
        path: &str,
    ) -> Result<(std::path::PathBuf, &'static [Stmt]), String> {
        let full = self.resolve_export_path(path);
        let src = std::fs::read_to_string(&full).map_err(|e| {
            format!(
                "export: no se pudo leer '{}' (buscado en '{}'): {}",
                path,
                full.display(),
                e
            )
        })?;
        let src = src.strip_prefix('\u{feff}').unwrap_or(&src);
        let tokens =
            crate::lexer::tokenize(src).map_err(|e| format!("export '{}': {}", path, e))?;
        let program = crate::parser::Parser::new(tokens)
            .parse_program()
            .map_err(|e| format!("export '{}': {}", path, e))?;
        Ok((full, Box::leak(program.into_boxed_slice())))
    }

    /// Ítems iterables de una comprehension (mismo criterio que el
    /// bucle `for ... in`): lista, tensor 1D o stringt por caracteres.
    fn comp_items(&self, iter_value: Value) -> Result<Vec<Value>, String> {
        match iter_value {
            Value::List(items) => Ok(items),
            Value::Tensor(tensor) => {
                if tensor.ndim() != 1 {
                    return Err(format!(
                        "la comprehension sobre un tensor espera un tensor 1D, pero se obtuvo la forma {}",
                        format_shape(tensor.shape())
                    ));
                }
                Ok(tensor.data().iter().map(|v| Value::Decimal(*v)).collect())
            }
            Value::Var(handle) => {
                let data = handle.borrow().data.clone();
                if data.ndim() != 1 {
                    return Err(format!(
                        "la comprehension sobre un tensor espera un tensor 1D, pero se obtuvo la forma {}",
                        format_shape(data.shape())
                    ));
                }
                Ok(data.data().iter().map(|v| Value::Decimal(*v)).collect())
            }
            Value::Str(text) => Ok(text.chars().map(|c| Value::Str(c.to_string())).collect()),
            // Un video en una comprehension se drena hasta el final
            // (la comprehension materializa su lista de salida igual).
            Value::LiveVideo(id) => crate::libraries::vision::live_drain(id),
            other => Err(format!(
                "la comprehension espera una lista, un tensor 1D, un stringt o un video (live.on) iterable, pero se obtuvo {}",
                other.type_name()
            )),
        }
    }

    /// Recorre los generadores de una comprehension en orden: cada
    /// `for` anida sobre los anteriores (comparten el scope que ya
    /// pusheó el brazo caller) y cada `if` filtra en su nivel.
    fn eval_comp_gens(
        &mut self,
        value: &Expr,
        gens: &[CompGen],
        out: &mut Vec<Value>,
    ) -> Result<(), String> {
        if gens.is_empty() {
            out.push(self.eval_expr(value)?);
            return Ok(());
        }
        match &gens[0] {
            CompGen::If(cond) => {
                let keep = match self.eval_expr(cond)? {
                    Value::Bool(b) => b,
                    Value::Number(n) => n != 0,
                    Value::Decimal(d) => d != 0.0,
                    other => {
                        return Err(format!(
                            "el 'if' de la comprehension espera una condición bool, pero se obtuvo {}",
                            other.type_name()
                        ));
                    }
                };
                if keep {
                    self.eval_comp_gens(value, &gens[1..], out)
                } else {
                    Ok(())
                }
            }
            CompGen::For(var, iterable) => {
                let iter_value = self.eval_expr(iterable)?;
                let items = self.comp_items(iter_value)?;
                if items.len() > MAX_LOOP_STEPS {
                    return Err(format!(
                        "la comprehension tiene demasiados elementos (máximo {})",
                        MAX_LOOP_STEPS
                    ));
                }
                for item in items {
                    self.steps += 1;
                    if self.steps > MAX_LOOP_STEPS {
                        return Err(format!(
                            "Límite de pasos del bucle alcanzado (máximo {})",
                            MAX_LOOP_STEPS
                        ));
                    }
                    self.define(var.clone(), item);
                    self.eval_comp_gens(value, &gens[1..], out)?;
                }
                Ok(())
            }
        }
    }

    /// Métodos de un `model` (diccionario): `keys()`, `values()`, `len`.
    /// Un campo con ese nombre manda primero (puede ser una función
    /// guardada como campo); si no, van las utilidades builtin.
    fn model_method(
        &mut self,
        fields: &[(String, Value)],
        name: &str,
        args: &[Value],
    ) -> Result<Value, String> {
        if let Some((_, value)) = fields.iter().find(|(k, _)| k == name) {
            let callee = value.clone();
            return self.call_value(callee, args);
        }
        let expect_zero = |label: &str| -> Result<(), String> {
            if args.is_empty() {
                Ok(())
            } else {
                Err(format!(
                    "'{}' no espera argumentos, pero recibió {}",
                    label,
                    args.len()
                ))
            }
        };
        match name {
            "keys" => {
                expect_zero(name)?;
                Ok(Value::List(
                    fields
                        .iter()
                        .map(|(k, _)| Value::Str(k.clone()))
                        .collect(),
                ))
            }
            "values" => {
                expect_zero(name)?;
                Ok(Value::List(
                    fields.iter().map(|(_, v)| v.clone()).collect(),
                ))
            }
            "len" | "length" | "size" => {
                expect_zero(name)?;
                Ok(Value::Number(fields.len() as i64))
            }
            _ => Err(format!(
                "'model' no tiene el método '{}'. Métodos: keys, values, len (y acceso por campo .nombre)",
                name
            )),
        }
    }

    /// Fija (primera vez) o verifica el modo de una función del
    /// usuario: compilada adentro de `compiled`, interpretada fuera.
    /// Mezclar es error, con el mensaje acordado.
    fn check_fn_kind(&mut self, name: &str) -> Result<(), String> {
        let want = if self.compiled_depth > 0 {
            FnKind::Compiled
        } else {
            FnKind::Interpreted
        };
        match self.fn_kinds.get(name) {
            Some(existing) if *existing != want => Err(format!(
                "'{}' no se definió como una salida interpretada o compilada fija: ya está fija como {} y se invocó en modo {}",
                name,
                existing.label(),
                want.label()
            )),
            Some(_) => Ok(()),
            None => {
                self.fn_kinds.insert(name.to_string(), want);
                Ok(())
            }
        }
    }

    /// Etapa de compilación de un `compiled`: chequeos estáticos
    /// ANTES de ejecutar nada (hoy: división/módulo por cero literal).
    /// Recorre el bloque entero, incluidos cuerpos de funciones
    /// declaradas adentro.
    fn compile_check_stmt(&self, stmt: &Stmt) -> Result<(), String> {
        match stmt {
            Stmt::Let { value, .. }
            | Stmt::ConstDecl { value, .. }
            | Stmt::Assign(_, value)
            | Stmt::Return(value)
            | Stmt::Expr(value) => self.compile_check_expr(value),
            Stmt::When { arms, else_body } => {
                for (cond, body) in arms {
                    self.compile_check_expr(cond)?;
                    for stmt in body {
                        self.compile_check_stmt(stmt)?;
                    }
                }
                if let Some(else_body) = else_body {
                    for stmt in else_body {
                        self.compile_check_stmt(stmt)?;
                    }
                }
                Ok(())
            }
            Stmt::While { cond, body } => {
                self.compile_check_expr(cond)?;
                for stmt in body {
                    self.compile_check_stmt(stmt)?;
                }
                Ok(())
            }
            Stmt::For {
                start,
                end,
                step,
                body,
                ..
            } => {
                self.compile_check_expr(start)?;
                self.compile_check_expr(end)?;
                if let Some(step) = step {
                    self.compile_check_expr(step)?;
                }
                for stmt in body {
                    self.compile_check_stmt(stmt)?;
                }
                Ok(())
            }
            Stmt::ForEach { iterable, body, .. } => {
                self.compile_check_expr(iterable)?;
                for stmt in body {
                    self.compile_check_stmt(stmt)?;
                }
                Ok(())
            }
            Stmt::ModelDecl { items, .. } => {
                for item in items {
                    if let ModelItem::Field(_, expr) = item {
                        self.compile_check_expr(expr)?;
                    }
                }
                Ok(())
            }
            Stmt::DgenDecl { fields } => {
                for (_, expr) in fields {
                    self.compile_check_expr(expr)?;
                }
                Ok(())
            }
            Stmt::FnDecl { body, .. } => {
                for stmt in body {
                    self.compile_check_stmt(stmt)?;
                }
                Ok(())
            }
            Stmt::TreeDecl {
                needs, gives, body, ..
            } => {
                for expr in needs {
                    self.compile_check_expr(expr)?;
                }
                if let Some(gives) = gives {
                    self.compile_check_expr(gives)?;
                }
                for stmt in body {
                    self.compile_check_stmt(stmt)?;
                }
                Ok(())
            }
            Stmt::TestBlock { body, .. } => {
                for stmt in body {
                    self.compile_check_stmt(stmt)?;
                }
                Ok(())
            }
            Stmt::CompiledBlock { body } => {
                for stmt in body {
                    self.compile_check_stmt(stmt)?;
                }
                Ok(())
            }
            Stmt::LaunchBlock { body } => {
                for stmt in body {
                    self.compile_check_stmt(stmt)?;
                }
                Ok(())
            }
            Stmt::Trial {
                body,
                handlers,
                final_body,
            } => {
                for stmt in body {
                    self.compile_check_stmt(stmt)?;
                }
                for h in handlers {
                    for stmt in &h.body {
                        self.compile_check_stmt(stmt)?;
                    }
                }
                if let Some(final_stmts) = final_body {
                    for stmt in final_stmts {
                        self.compile_check_stmt(stmt)?;
                    }
                }
                Ok(())
            }
            Stmt::LaunchSource { .. } => Ok(()),
            Stmt::CompiledCall { expr } => self.compile_check_expr(expr),
            Stmt::Collect { .. }
            | Stmt::CollectFrom { .. }
            | Stmt::AssemblyBlock { .. }
            | Stmt::Export(_)
            | Stmt::ConfigsBlock { .. }
            | Stmt::ImportFromFile { .. }
            | Stmt::Break
            | Stmt::Continue => Ok(()),
        }
    }

    fn compile_check_expr(&self, expr: &Expr) -> Result<(), String> {
        match expr {
            Expr::Binary(left, op, right) => {
                let rhs_zero = matches!(&**right, Expr::Number(0))
                    || matches!(&**right, Expr::Decimal(d) if *d == 0.0);
                if rhs_zero {
                    match op {
                        BinOp::Div => {
                            return Err(
                                "división por cero en tiempo de compilación (compiled)".to_string()
                            );
                        }
                        BinOp::Mod => {
                            return Err(
                                "módulo por cero en tiempo de compilación (compiled)".to_string()
                            );
                        }
                        _ => {}
                    }
                }
                self.compile_check_expr(left)?;
                self.compile_check_expr(right)
            }
            Expr::Unary(_, inner) => self.compile_check_expr(inner),
            Expr::InterpStr(parts) => {
                for part in parts {
                    if let InterpPart::Value(expr, _) = part {
                        self.compile_check_expr(expr)?;
                    }
                }
                Ok(())
            }
            Expr::ModelLit(fields) => {
                for (_, expr) in fields {
                    self.compile_check_expr(expr)?;
                }
                Ok(())
            }
            Expr::Comprehension { value, gens } => {
                self.compile_check_expr(value)?;
                for gen in gens {
                    match gen {
                        CompGen::For(_, iterable) => self.compile_check_expr(iterable)?,
                        CompGen::If(cond) => self.compile_check_expr(cond)?,
                    }
                }
                Ok(())
            }
            Expr::Call(_, args) => {
                for arg in args {
                    self.compile_check_expr(arg)?;
                }
                Ok(())
            }
            Expr::Member(inner, _) => self.compile_check_expr(inner),
            Expr::MethodCall(inner, _, args) => {
                self.compile_check_expr(inner)?;
                for arg in args {
                    self.compile_check_expr(arg)?;
                }
                Ok(())
            }
            Expr::Array(elems) => {
                for elem in elems {
                    self.compile_check_expr(elem)?;
                }
                Ok(())
            }
            Expr::Index(recv, args) => {
                self.compile_check_expr(recv)?;
                for arg in args {
                    match arg {
                        IndexArg::Single(e) => self.compile_check_expr(e)?,
                        IndexArg::Slice(a, b, c) => {
                            for part in [a, b, c].into_iter().flatten() {
                                self.compile_check_expr(part)?;
                            }
                        }
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn lookup(&self, name: &str) -> Option<Value> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(name).cloned())
    }

    fn define(&mut self, name: String, value: Value) {
        if self.scopes.is_empty() {
            self.scopes.push(HashMap::new());
        }
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, value);
        }
    }

    fn visible_vars(&self) -> Vec<(String, Value)> {
        let mut vars: Vec<(String, Value)> = Vec::new();
        for scope in &self.scopes {
            for (name, value) in scope {
                if let Some(existing) = vars.iter_mut().find(|(n, _)| n == name) {
                    existing.1 = value.clone();
                } else {
                    vars.push((name.clone(), value.clone()));
                }
            }
        }
        vars
    }

    fn make_var(&self, data: Tensor, op: VarOp, parents: Vec<Value>) -> Value {
        Value::Var(Rc::new(RefCell::new(VarState {
            id: next_var_id(),
            data,
            grad: None,
            op,
            parents,
        })))
    }

    fn var_binary_op(&mut self, op: &BinOp, left: &Value, right: &Value) -> Result<Value, String> {
        let operand = |value: &Value, side: &str| -> Result<(Tensor, Value), String> {
            match value {
                Value::Var(handle) => Ok((handle.borrow().data.clone(), value.clone())),
                Value::Tensor(tensor) => {
                    Ok((tensor.clone(), Value::Tensor(tensor.clone())))
                }
                Value::Number(number) => Ok((
                    Tensor::scalar(*number as f64),
                    Value::Tensor(Tensor::scalar(*number as f64)),
                )),
                Value::Decimal(dec) => Ok((
                    Tensor::scalar(*dec),
                    Value::Tensor(Tensor::scalar(*dec)),
                )),
                other => Err(format!(
                    "El operador '{}' con variables requiere tensores o números en {}, pero se obtuvo {}",
                    op_symbol(op),
                    side,
                    other.type_name()
                )),
            }
        };
        let (a_data, a_parent) = operand(left, "el operando izquierdo")?;
        let (b_data, b_parent) = operand(right, "el operando derecho")?;
        let data = if matches!(op, BinOp::MatMul) {
            a_data.matmul(&b_data)?
        } else {
            match tensor_binary_op(
                op,
                &Value::Tensor(a_data.clone()),
                &Value::Tensor(b_data.clone()),
            )? {
                Value::Tensor(tensor) => tensor,
                _ => return Err("Error interno en la operación tensorial".to_string()),
            }
        };
        let var_op = match op {
            BinOp::Add => VarOp::Add,
            BinOp::Sub => VarOp::Sub,
            BinOp::Mul => VarOp::Mul,
            BinOp::Div => VarOp::Div,
            BinOp::Pow => VarOp::Pow,
            BinOp::MatMul => VarOp::MatMul,
            _ => {
                return Err(format!(
                    "El operador '{}' no es diferenciable todavía",
                    op_symbol(op)
                ))
            }
        };
        Ok(self.make_var(data, var_op, vec![a_parent, b_parent]))
    }

    fn var_unary_op(&mut self, kind: &str, parent: &Value) -> Result<Value, String> {
        let data = operand_tensor(parent).ok_or_else(|| {
            format!(
                "'{}' sobre variables requiere un tensor, pero se obtuvo {}",
                kind,
                parent.type_name()
            )
        })?;
        let (out, op) = match kind {
            "neg" => (data.unary_op(UnaryKind::Neg), VarOp::Neg),
            "abs" => (data.unary_op(UnaryKind::Abs), VarOp::Abs),
            "relu" => (data.unary_op(UnaryKind::Relu), VarOp::Relu),
            "gelu" => (data.unary_op(UnaryKind::Gelu), VarOp::Gelu),
            "sigmoid" => (data.unary_op(UnaryKind::Sigmoid), VarOp::Sigmoid),
            "sqrt" => (data.sqrt()?, VarOp::Sqrt),
            "exp" => (data.unary_op(UnaryKind::Exp), VarOp::Exp),
            "log" => {
                if data.data().iter().any(|v| *v <= 0.0) {
                    return Err("log de un número <= 0".to_string());
                }
                (data.unary_op(UnaryKind::Log), VarOp::Log)
            }
            _ => return Err(format!("Método diferenciable no soportado: '{}'", kind)),
        };
        Ok(self.make_var(out, op, vec![parent.clone()]))
    }

    fn var_reduce(
        &mut self,
        parent: &Value,
        kind: ReduceKind,
        axis: Option<usize>,
    ) -> Result<Value, String> {
        let data = operand_tensor(parent)
            .ok_or_else(|| "La reducción sobre variables requiere un tensor".to_string())?;
        let in_shape = data.shape().to_vec();
        let out = data.reduce(axis, kind)?;
        let op = match kind {
            ReduceKind::Sum => VarOp::Sum(axis, in_shape),
            ReduceKind::Mean => VarOp::Mean(axis, in_shape),
            _ => return Err("Reducer no diferenciable todavía".to_string()),
        };
        Ok(self.make_var(out, op, vec![parent.clone()]))
    }

    fn backward(&mut self, root: &Value) -> Result<(), String> {
        let root_handle = match root {
            Value::Var(handle) => handle.clone(),
            other => {
                return Err(format!(
                    "backward() solo funciona sobre una variable var(...), pero se obtuvo {}",
                    other.type_name()
                ))
            }
        };

        fn visit(handle: &VarHandle, visited: &mut HashSet<u64>, order: &mut Vec<VarHandle>) {
            let (id, parents) = {
                let borrowed = handle.borrow();
                (borrowed.id, borrowed.parents.clone())
            };
            if !visited.insert(id) {
                return;
            }
            for parent in &parents {
                if let Value::Var(parent_handle) = parent {
                    visit(parent_handle, visited, order);
                }
            }
            order.push(handle.clone());
        }

        let mut order: Vec<VarHandle> = Vec::new();
        let mut visited: HashSet<u64> = HashSet::new();
        visit(&root_handle, &mut visited, &mut order);

        {
            let mut borrowed = root_handle.borrow_mut();
            let shape = borrowed.data.shape().to_vec();
            let numel = borrowed.data.numel();
            let (dtype, device) = (borrowed.data.dtype(), borrowed.data.device());
            borrowed.grad = Some(Tensor::new(vec![1.0; numel], shape)?.with_meta(
                dtype,
                device,
                crate::tensor::next_tensor_id(),
            ));
        }

        for handle in order.iter().rev() {
            let (op, data, grad, parents) = {
                let borrowed = handle.borrow();
                (
                    borrowed.op.clone(),
                    borrowed.data.clone(),
                    borrowed.grad.clone(),
                    borrowed.parents.clone(),
                )
            };
            let Some(grad) = grad else { continue };
            let contributions = backward_contributions(&op, &data, &grad, &parents)?;
            for (idx, contrib) in contributions {
                if let Value::Var(parent_handle) = &parents[idx] {
                    let mut borrowed = parent_handle.borrow_mut();
                    match &mut borrowed.grad {
                        None => borrowed.grad = Some(contrib),
                        Some(existing) => {
                            if let Ok(sum) = existing.elementwise(&contrib, ElemOp::Add) {
                                *existing = sum;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn var_method(
        &mut self,
        handle: VarHandle,
        name: &str,
        args: &[Value],
    ) -> Result<Value, String> {
        let parent = Value::Var(handle.clone());
        let data = handle.borrow().data.clone();
        match name {
            "reshape" => {
                let spec = shape_spec_from_values(args, name)?;
                let in_shape = data.shape().to_vec();
                let out = data.reshape(&spec)?;
                Ok(self.make_var(out, VarOp::Reshape(in_shape), vec![parent]))
            }
            "transpose" => {
                check_no_args(name, args)?;
                Ok(self.make_var(data.transpose(), VarOp::Transpose, vec![parent]))
            }
            "sum" | "mean" => {
                let axis = match args.len() {
                    0 => None,
                    1 => {
                        let raw = value_to_int(&args[0], "el eje")?;
                        let normalized =
                            if raw < 0 { raw + data.ndim() as i64 } else { raw };
                        if normalized < 0 || normalized >= data.ndim() as i64 {
                            return Err(format!(
                                "Eje {} fuera de rango para la forma {}",
                                raw,
                                format_shape(data.shape())
                            ));
                        }
                        Some(normalized as usize)
                    }
                    _ => {
                        return Err(format!(
                            "'{}' espera 0 o 1 argumento (eje opcional)",
                            name
                        ))
                    }
                };
                let kind = if name == "sum" {
                    ReduceKind::Sum
                } else {
                    ReduceKind::Mean
                };
                self.var_reduce(&parent, kind, axis)
            }
            "abs" | "relu" | "gelu" | "sigmoid" | "sqrt" | "exp" | "log" => {
                check_no_args(name, args)?;
                self.var_unary_op(name, &parent)
            }
            "to" => {
                check_arity(name, args, 1)?;
                let (dtype, device) = parse_to_target(&args[0], data.dtype(), data.device())?;
                check_cuda_target(device)?;
                let converted = data.to_dtype_device(dtype, device);
                Ok(self.make_var(converted, VarOp::Leaf, vec![]))
            }
            "cpu" => {
                check_no_args(name, args)?;
                let converted = data.to_dtype_device(data.dtype(), Device::Cpu);
                Ok(self.make_var(converted, VarOp::Leaf, vec![]))
            }
            "softmax" => {
                let axis = match args.len() {
                    0 => {
                        if data.ndim() == 0 {
                            return Err("softmax sobre un escalar".to_string());
                        }
                        data.ndim() - 1
                    }
                    1 => {
                        let raw = value_to_int(&args[0], "el eje")?;
                        let normalized =
                            if raw < 0 { raw + data.ndim() as i64 } else { raw };
                        if normalized < 0 || normalized >= data.ndim() as i64 {
                            return Err(format!(
                                "Eje {} fuera de rango para la forma {}",
                                raw,
                                format_shape(data.shape())
                            ));
                        }
                        normalized as usize
                    }
                    _ => return Err("'softmax' espera 0 o 1 argumento".to_string()),
                };
                let out = softmax_axis_tensor(&data, axis);
                Ok(self.make_var(out, VarOp::Softmax(axis), vec![parent]))
            }
            "layernorm" => {
                if args.len() > 1 {
                    return Err("'layernorm' espera 0 o 1 argumento (eps opcional)".to_string());
                }
                let eps = if args.len() == 1 {
                    match &args[0] {
                        Value::Number(n) => *n as f64,
                        Value::Decimal(d) => *d,
                        other => {
                            return Err(format!(
                                "layernorm: eps debe ser un número, pero se obtuvo {}",
                                other.type_name()
                            ))
                        }
                    }
                } else {
                    crate::transformer::DEFAULT_LAYERNORM_EPS
                };
                let out = crate::transformer::layernorm_last_eps(&data, eps)?;
                Ok(self.make_var(out, VarOp::Layernorm(eps), vec![parent]))
            }
            "clone" => {
                check_no_args(name, args)?;
                Ok(parent)
            }
            "backward" => {
                check_no_args(name, args)?;
                self.backward(&parent)?;
                Ok(Value::Nil)
            }
            "zero_grad" => {
                check_no_args(name, args)?;
                handle.borrow_mut().grad = None;
                Ok(Value::Nil)
            }
            "argmax" => {
                check_no_args(name, args)?;
                let mut best = 0usize;
                for i in 1..data.numel() {
                    if data.data()[i] > data.data()[best] {
                        best = i;
                    }
                }
                Ok(Value::Number(best as i64))
            }
            "item" => {
                check_no_args(name, args)?;
                if data.numel() != 1 {
                    return Err(format!(
                        "item() solo funciona con tensores de 1 elemento, pero la forma es {}",
                        format_shape(data.shape())
                    ));
                }
                Ok(Value::Decimal(data.data()[0]))
            }
            "detach" => {
                check_no_args(name, args)?;
                Ok(Value::Tensor(data.clone()))
            }
            "transpose_last2" => {
                check_no_args(name, args)?;
                self.value_transpose_last2(&parent)
            }
            _ => Err(format!(
                "'tensor' variable no tiene el método diferenciable '{}'. Métodos: reshape, transpose, transpose_last2, sum, mean, abs, sqrt, exp, log, relu, gelu, sigmoid, softmax, layernorm, clone, backward, zero_grad, argmax, item, detach, to, cpu",
                name
            )),
        }
    }

    fn optimizer_method(
        &mut self,
        model: &Value,
        name: &str,
        args: &[Value],
    ) -> Result<Value, String> {
        let id_value = match model {
            Value::Model(fields) => fields
                .iter()
                .find(|(key, _)| key == "id")
                .map(|(_, value)| value.clone()),
            _ => None,
        };
        let index = match id_value {
            Some(Value::Number(number)) if number >= 0 => number as usize,
            _ => return Err("Optimizador inválido (sin id)".to_string()),
        };
        if index >= self.optimizers.len() {
            return Err("Optimizador inválido (id fuera de rango)".to_string());
        }
        match name {
            "step" => {
                check_no_args(name, args)?;
                self.optimizers[index].t += 1;
                let t = self.optimizers[index].t;
                let lr = self.optimizers[index].lr;
                let wd = self.optimizers[index].weight_decay;
                let kind = self.optimizers[index].kind;
                let beta1 = self.optimizers[index].beta1;
                let beta2 = self.optimizers[index].beta2;
                let epsilon = self.optimizers[index].epsilon;
                let alpha = self.optimizers[index].alpha;
                let momentum = self.optimizers[index].momentum;
                let params = self.optimizers[index].params.clone();
                for (i, param) in params.iter().enumerate() {
                    let grad = param.borrow().grad.clone();
                    if let Some(grad) = grad {
                        let mut borrowed = param.borrow_mut();
                        let state = &mut self.optimizers[index];
                        match kind {
                            OptKind::Adam => {
                                borrowed.data.adam_update(
                                    &grad,
                                    &mut state.m[i],
                                    &mut state.v[i],
                                    lr,
                                    wd,
                                    beta1,
                                    beta2,
                                    t,
                                );
                            }
                            OptKind::Rmsprop => {
                                borrowed.data.rmsprop_update(
                                    &grad,
                                    &mut state.v[i],
                                    lr,
                                    wd,
                                    alpha,
                                    epsilon,
                                );
                            }
                            OptKind::Sgd => {
                                borrowed.data.sgd_momentum_update(
                                    &grad,
                                    &mut state.velocity[i],
                                    lr,
                                    wd,
                                    momentum,
                                );
                            }
                            OptKind::Lion => {
                                borrowed.data.lion_update(
                                    &grad,
                                    &mut state.m[i],
                                    lr,
                                    wd,
                                    beta1,
                                    beta2,
                                );
                            }
                        }
                    }
                }
                Ok(Value::Nil)
            }
            "zero_grad" => {
                check_no_args(name, args)?;
                let params = self.optimizers[index].params.clone();
                for param in &params {
                    param.borrow_mut().grad = None;
                }
                Ok(Value::Nil)
            }
            "set_lr" => {
                check_arity(name, args, 1)?;
                let new_lr = match &args[0] {
                    Value::Number(n) => *n as f64,
                    Value::Decimal(d) => *d,
                    other => {
                        return Err(format!(
                            "set_lr: la tasa debe ser un número, pero se obtuvo {}",
                            other.type_name()
                        ))
                    }
                };
                if !new_lr.is_finite() || new_lr <= 0.0 {
                    return Err(format!(
                        "set_lr: la tasa debe ser positiva y finita, pero se recibió {}",
                        new_lr
                    ));
                }
                let old_lr = self.optimizers[index].lr;
                self.optimizers[index].lr = new_lr;
                Ok(Value::Decimal(old_lr))
            }
            "lr" => {
                check_no_args(name, args)?;
                Ok(Value::Decimal(self.optimizers[index].lr))
            }
            "guardar_estado" | "save_state" => {
                check_arity(name, args, 1)?;
                let path = match &args[0] {
                    Value::Str(text) => text.clone(),
                    other => {
                        return Err(format!(
                            "guardar_estado: la ruta debe ser un stringt, pero se obtuvo {}",
                            other.type_name()
                        ))
                    }
                };
                save_optimizer_state(&self.optimizers[index], &path)
            }
            "cargar_estado" | "load_state" => {
                check_arity(name, args, 1)?;
                let path = match &args[0] {
                    Value::Str(text) => text.clone(),
                    other => {
                        return Err(format!(
                            "cargar_estado: la ruta debe ser un stringt, pero se obtuvo {}",
                            other.type_name()
                        ))
                    }
                };
                load_optimizer_state(&mut self.optimizers[index], &path)
            }
            _ => Err(format!(
                "'optimizer' no tiene el método '{}'. Métodos: step, zero_grad, set_lr, lr, guardar_estado, cargar_estado",
                name
            )),
        }
    }

    /// EMA de la librería `optimizers`: el estado vive acá (como el
    /// `AdamState` de `adam(...)`) porque los handles son `Rc`, que no
    /// pueden ir en un registro global `Sync`.
    fn ema_call(&mut self, id: &str, args: &[Value]) -> Result<Value, String> {
        fn snapshot(index: usize, factor: f64, paso: i64) -> Value {
            Value::Model(vec![
                ("kind".to_string(), Value::Str("ema".to_string())),
                ("id".to_string(), Value::Number(index as i64)),
                ("factor".to_string(), Value::Decimal(factor)),
                ("paso".to_string(), Value::Number(paso)),
            ])
        }
        fn state_index(value: &Value, what: &str) -> Result<usize, String> {
            let fields = match value {
                Value::Model(fields) => fields,
                other => {
                    return Err(format!(
                        "{} espera el estado devuelto por ema_crear, pero se obtuvo {}",
                        what,
                        other.type_name()
                    ));
                }
            };
            match fields.iter().find(|(k, _)| k == "id") {
                Some((_, Value::Number(n))) if *n >= 0 => Ok(*n as usize),
                _ => Err(format!("{}: estado EMA inválido (sin id)", what)),
            }
        }
        match id {
            "optimizers.ema_crear" => {
                if args.len() != 2 {
                    return Err(format!(
                        "'{}' espera 2 argumento(s) ([params], factor), pero recibió {}",
                        id,
                        args.len()
                    ));
                }
                let factor = match &args[1] {
                    Value::Number(n) => *n as f64,
                    Value::Decimal(d) => *d,
                    other => {
                        return Err(format!(
                            "optimizers.ema_crear: el factor debe ser un número, pero se obtuvo {}",
                            other.type_name()
                        ));
                    }
                };
                if !(0.0..1.0).contains(&factor) {
                    return Err(format!(
                        "optimizers.ema_crear: el factor debe cumplir 0 <= factor < 1 (se obtuvo {})",
                        factor
                    ));
                }
                let mut handles: Vec<VarHandle> = Vec::new();
                collect_unique_var_handles(&args[0], &mut handles);
                if handles.is_empty() {
                    return Err(
                        "optimizers.ema_crear espera variables var(...) o una lista de variables"
                            .to_string(),
                    );
                }
                let shadow: Vec<Tensor> = handles.iter().map(|h| h.borrow().data.clone()).collect();
                let original = shadow.clone();
                self.ema_states.push(EmaState {
                    params: handles,
                    factor,
                    shadow,
                    original,
                    paso: 0,
                });
                let index = self.ema_states.len() - 1;
                Ok(snapshot(index, factor, 0))
            }
            "optimizers.ema_update" => {
                if args.len() != 1 {
                    return Err(format!(
                        "'{}' espera 1 argumento(s) (estado), pero recibió {}",
                        id,
                        args.len()
                    ));
                }
                let index = state_index(&args[0], id)?;
                if index >= self.ema_states.len() {
                    return Err(
                        "optimizers.ema_update: estado EMA inválido (id fuera de rango)"
                            .to_string(),
                    );
                }
                self.ema_states[index].paso += 1;
                let factor = self.ema_states[index].factor;
                let params = self.ema_states[index].params.clone();
                for (i, param) in params.iter().enumerate() {
                    let data = param.borrow().data.clone();
                    if self.ema_states[index].shadow[i].shape() == data.shape() {
                        let shadow_data: Vec<f64> = self.ema_states[index].shadow[i]
                            .data()
                            .iter()
                            .zip(data.data().iter())
                            .map(|(old, current)| factor * old + (1.0 - factor) * current)
                            .collect();
                        let shape = self.ema_states[index].shadow[i].shape().to_vec();
                        let dtype = self.ema_states[index].shadow[i].dtype();
                        let device = self.ema_states[index].shadow[i].device();
                        match Tensor::new(shadow_data, shape) {
                            Ok(t) => {
                                self.ema_states[index].shadow[i] =
                                    t.with_meta(dtype, device, crate::tensor::next_tensor_id());
                            }
                            Err(_) => {
                                self.ema_states[index].shadow[i] = data.clone();
                            }
                        }
                    } else {
                        self.ema_states[index].shadow[i] = data;
                    }
                }
                let state = &self.ema_states[index];
                Ok(snapshot(index, state.factor, state.paso))
            }
            "optimizers.ema_apply" | "optimizers.ema_restore" => {
                if args.len() != 1 {
                    return Err(format!(
                        "'{}' espera 1 argumento(s) (estado), pero recibió {}",
                        id,
                        args.len()
                    ));
                }
                let is_apply = id == "optimizers.ema_apply";
                let index = state_index(&args[0], id)?;
                if index >= self.ema_states.len() {
                    return Err(format!("{}: estado EMA inválido (id fuera de rango)", id));
                }
                let state = &self.ema_states[index];
                let source = if is_apply {
                    &state.shadow
                } else {
                    &state.original
                };
                for (param, saved) in state.params.iter().zip(source.iter()) {
                    param.borrow_mut().data = saved.clone();
                }
                Ok(snapshot(index, state.factor, state.paso))
            }
            _ => Err(format!(
                "Función de la librería 'optimizers' no encontrada: '{}'",
                id
            )),
        }
    }

    /// `optimizers.dropout(x, p)`: inverted dropout diferenciable.
    /// Con `p = 0` es identidad. La máscara aleatoria sale del mismo
    /// generador xorshift de `rand` (sin semilla fija, como el resto).
    fn dropout_call(&mut self, args: &[Value]) -> Result<Value, String> {
        if args.len() != 2 {
            return Err(format!(
                "'optimizers.dropout' espera 2 argumento(s) (x, p), pero recibió {}",
                args.len()
            ));
        }
        let p = match &args[1] {
            Value::Number(n) => *n as f64,
            Value::Decimal(d) => *d,
            other => {
                return Err(format!(
                    "optimizers.dropout: p debe ser un número, pero se obtuvo {}",
                    other.type_name()
                ));
            }
        };
        if !(0.0..1.0).contains(&p) {
            return Err(format!(
                "optimizers.dropout: p debe cumplir 0 <= p < 1 (se obtuvo {})",
                p
            ));
        }
        let data = operand_tensor(&args[0]).ok_or_else(|| {
            "optimizers.dropout espera un tensor o una variable var(...)".to_string()
        })?;
        if p == 0.0 {
            return match &args[0] {
                Value::Var(_) => Ok(args[0].clone()),
                _ => Ok(Value::Tensor(data.clone())),
            };
        }
        let keep_scale = 1.0 / (1.0 - p);
        let random = Tensor::rand(data.shape().to_vec());
        let mut mask_data = Vec::with_capacity(data.numel());
        for &u in random.data() {
            mask_data.push(if u < 1.0 - p { keep_scale } else { 0.0 });
        }
        let mask = Tensor::new(mask_data, data.shape().to_vec())
            .map_err(|e| format!("optimizers.dropout: {}", e))?;
        match &args[0] {
            Value::Var(_) => Ok(self.make_var(
                data.elementwise(&mask, ElemOp::Mul)
                    .map_err(|e| format!("optimizers.dropout: {}", e))?,
                VarOp::Dropout(mask.clone()),
                vec![args[0].clone()],
            )),
            _ => Ok(Value::Tensor(
                data.elementwise(&mask, ElemOp::Mul)
                    .map_err(|e| format!("optimizers.dropout: {}", e))?,
            )),
        }
    }

    /// Guardia anti-overfitting de `optimizers`.
    ///
    /// - `guardia(params, paciencia)` crea el estado (snapshot inicial).
    /// - `actualizar(estado, val_loss)` registra la validación del
    ///   paso: guarda snapshot si mejora, suma sin-mejora si no, y
    ///   marca `parar` al agotar la paciencia.
    /// - `parar(estado)` → bool.
    /// - `restaurar_mejor(estado)` copia el mejor snapshot a los pesos.
    fn guardia_call(&mut self, id: &str, args: &[Value]) -> Result<Value, String> {
        fn snapshot(index: usize, state: &GuardiaState) -> Value {
            Value::Model(vec![
                ("kind".to_string(), Value::Str("guardia".to_string())),
                ("id".to_string(), Value::Number(index as i64)),
                ("paciencia".to_string(), Value::Number(state.paciencia)),
                ("mejor_val".to_string(), Value::Decimal(state.mejor_val)),
                ("sin_mejora".to_string(), Value::Number(state.sin_mejora)),
                ("paso".to_string(), Value::Number(state.paso)),
                ("parar".to_string(), Value::Bool(state.parar)),
            ])
        }
        fn state_index(value: &Value, what: &str) -> Result<usize, String> {
            let fields = match value {
                Value::Model(fields) => fields,
                other => {
                    return Err(format!(
                        "{} espera el estado devuelto por guardia, pero se obtuvo {}",
                        what,
                        other.type_name()
                    ));
                }
            };
            match fields.iter().find(|(k, _)| k == "id") {
                Some((_, Value::Number(n))) if *n >= 0 => Ok(*n as usize),
                _ => Err(format!("{}: estado de guardia inválido (sin id)", what)),
            }
        }
        match id {
            "optimizers.guardia" => {
                if args.len() != 2 {
                    return Err(format!(
                        "'{}' espera 2 argumento(s) ([params], paciencia), pero recibió {}",
                        id,
                        args.len()
                    ));
                }
                let paciencia = value_to_int(&args[1], "optimizers.guardia: la paciencia")?;
                if paciencia <= 0 {
                    return Err(format!(
                        "optimizers.guardia: la paciencia debe ser mayor que cero (se obtuvo {})",
                        paciencia
                    ));
                }
                let mut handles: Vec<VarHandle> = Vec::new();
                collect_unique_var_handles(&args[0], &mut handles);
                if handles.is_empty() {
                    return Err(
                        "optimizers.guardia espera variables var(...) o una lista de variables"
                            .to_string(),
                    );
                }
                let snapshot_init: Vec<Tensor> =
                    handles.iter().map(|h| h.borrow().data.clone()).collect();
                self.guardias.push(GuardiaState {
                    params: handles,
                    paciencia,
                    mejor_val: f64::INFINITY,
                    mejor_snapshot: snapshot_init,
                    sin_mejora: 0,
                    paso: 0,
                    parar: false,
                });
                let index = self.guardias.len() - 1;
                Ok(snapshot(index, &self.guardias[index]))
            }
            "optimizers.actualizar" => {
                if args.len() != 2 {
                    return Err(format!(
                        "'{}' espera 2 argumento(s) (estado, val_loss), pero recibió {}",
                        id,
                        args.len()
                    ));
                }
                let val = match &args[1] {
                    Value::Number(n) => *n as f64,
                    Value::Decimal(d) => *d,
                    Value::Var(handle) => {
                        let borrowed = handle.borrow();
                        borrowed.data.data().first().copied().unwrap_or(f64::NAN)
                    }
                    Value::Tensor(tensor) => {
                        // Un literal como [3.0] o vals[i] es tensor 1D.
                        if tensor.numel() == 1 {
                            tensor.data()[0]
                        } else {
                            return Err(format!(
                                "optimizers.actualizar: val_loss tensor debe tener 1 valor (tiene {})",
                                tensor.numel()
                            ));
                        }
                    }
                    other => {
                        return Err(format!(
                            "optimizers.actualizar: val_loss debe ser un número, pero se obtuvo {}",
                            other.type_name()
                        ));
                    }
                };
                if !val.is_finite() {
                    return Err("optimizers.actualizar: val_loss debe ser finito".to_string());
                }
                let index = state_index(&args[0], id)?;
                if index >= self.guardias.len() {
                    return Err(
                        "optimizers.actualizar: estado de guardia inválido (id fuera de rango)"
                            .to_string(),
                    );
                }
                let state = &mut self.guardias[index];
                state.paso += 1;
                if val < state.mejor_val {
                    state.mejor_val = val;
                    state.sin_mejora = 0;
                    state.mejor_snapshot = state
                        .params
                        .iter()
                        .map(|h| h.borrow().data.clone())
                        .collect();
                    state.parar = false;
                } else {
                    state.sin_mejora += 1;
                    state.parar = state.sin_mejora >= state.paciencia;
                }
                Ok(snapshot(index, &self.guardias[index]))
            }
            "optimizers.parar" => {
                if args.len() != 1 {
                    return Err(format!(
                        "'{}' espera 1 argumento(s) (estado), pero recibió {}",
                        id,
                        args.len()
                    ));
                }
                let index = state_index(&args[0], id)?;
                if index >= self.guardias.len() {
                    return Err(
                        "optimizers.parar: estado de guardia inválido (id fuera de rango)"
                            .to_string(),
                    );
                }
                Ok(Value::Bool(self.guardias[index].parar))
            }
            "optimizers.restaurar_mejor" => {
                if args.len() != 1 {
                    return Err(format!(
                        "'{}' espera 1 argumento(s) (estado), pero recibió {}",
                        id,
                        args.len()
                    ));
                }
                let index = state_index(&args[0], id)?;
                if index >= self.guardias.len() {
                    return Err(
                        "optimizers.restaurar_mejor: estado de guardia inválido (id fuera de rango)"
                            .to_string(),
                    );
                }
                let state = &self.guardias[index];
                for (param, saved) in state.params.iter().zip(state.mejor_snapshot.iter()) {
                    param.borrow_mut().data = saved.clone();
                }
                Ok(snapshot(index, state))
            }
            _ => Err(format!(
                "Función de la librería 'optimizers' no encontrada: '{}'",
                id
            )),
        }
    }

    fn value_transpose(&mut self, value: &Value) -> Result<Value, String> {
        match value {
            Value::Var(handle) => {
                let data = handle.borrow().data.clone();
                Ok(self.make_var(data.transpose(), VarOp::Transpose, vec![value.clone()]))
            }
            Value::Tensor(tensor) => Ok(Value::Tensor(tensor.transpose())),
            other => Err(format!(
                "transpose espera un tensor o variable, pero se obtuvo {}",
                other.type_name()
            )),
        }
    }

    fn value_transpose_last2(&mut self, value: &Value) -> Result<Value, String> {
        match value {
            Value::Var(handle) => {
                let data = handle.borrow().data.clone();
                Ok(self.make_var(
                    data.transpose_last2()?,
                    VarOp::TransposeLast2,
                    vec![value.clone()],
                ))
            }
            Value::Tensor(tensor) => Ok(Value::Tensor(tensor.transpose_last2()?)),
            other => Err(format!(
                "transpose_last2 espera un tensor o variable, pero se obtuvo {}",
                other.type_name()
            )),
        }
    }

    fn value_binary_op(
        &mut self,
        op: &BinOp,
        left: &Value,
        right: &Value,
    ) -> Result<Value, String> {
        if matches!(left, Value::Var(_)) || matches!(right, Value::Var(_)) {
            self.var_binary_op(op, left, right)
        } else {
            tensor_binary_op(op, left, right)
        }
    }

    fn value_softmax(&mut self, value: &Value) -> Result<Value, String> {
        match value {
            Value::Var(handle) => self.var_method(handle.clone(), "softmax", &[]),
            Value::Tensor(tensor) => tensor_method(tensor, "softmax", &[]),
            other => Err(format!(
                "softmax espera un tensor o variable, pero se obtuvo {}",
                other.type_name()
            )),
        }
    }

    fn value_layernorm(&mut self, value: &Value) -> Result<Value, String> {
        self.value_layernorm_eps(value, crate::transformer::DEFAULT_LAYERNORM_EPS)
    }

    fn value_layernorm_eps(&mut self, value: &Value, eps: f64) -> Result<Value, String> {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(format!(
                "layernorm: eps debe ser un número positivo y finito, pero se recibió {}",
                eps
            ));
        }
        match value {
            Value::Var(handle) => {
                let data = handle.borrow().data.clone();
                let out = crate::transformer::layernorm_last_eps(&data, eps)?;
                Ok(self.make_var(out, VarOp::Layernorm(eps), vec![value.clone()]))
            }
            Value::Tensor(tensor) => Ok(Value::Tensor(crate::transformer::layernorm_last_eps(
                tensor, eps,
            )?)),
            other => Err(format!(
                "layernorm espera un tensor o variable, pero se obtuvo {}",
                other.type_name()
            )),
        }
    }

    fn value_gelu(&mut self, value: &Value) -> Result<Value, String> {
        match value {
            Value::Var(_) => self.var_unary_op("gelu", value),
            Value::Tensor(tensor) => Ok(Value::Tensor(crate::transformer::gelu(tensor))),
            other => Err(format!(
                "gelu espera un tensor o variable, pero se obtuvo {}",
                other.type_name()
            )),
        }
    }

    fn value_sigmoid(&mut self, value: &Value) -> Result<Value, String> {
        match value {
            Value::Var(_) => self.var_unary_op("sigmoid", value),
            Value::Tensor(tensor) => Ok(Value::Tensor(tensor.sigmoid())),
            other => Err(format!(
                "sigmoid espera un tensor o variable, pero se obtuvo {}",
                other.type_name()
            )),
        }
    }

    fn value_linear(
        &mut self,
        x: &Value,
        weight: &Value,
        bias: Option<&Value>,
    ) -> Result<Value, String> {
        let weight_t = self.value_transpose(weight)?;
        let mut out = self.value_binary_op(&BinOp::MatMul, x, &weight_t)?;
        if let Some(bias_value) = bias {
            out = self.value_binary_op(&BinOp::Add, &out, bias_value)?;
        }
        Ok(out)
    }

    fn value_reshape(&mut self, value: &Value, dims: &[usize]) -> Result<Value, String> {
        match value {
            Value::Var(handle) => {
                let args: Vec<Value> = dims.iter().map(|&dim| Value::Number(dim as i64)).collect();
                self.var_method(handle.clone(), "reshape", &args)
            }
            Value::Tensor(tensor) => {
                let spec: Vec<i64> = dims.iter().map(|&dim| dim as i64).collect();
                Ok(Value::Tensor(tensor.reshape(&spec)?))
            }
            other => Err(format!(
                "reshape espera un tensor o variable, pero se obtuvo {}",
                other.type_name()
            )),
        }
    }

    fn value_split_heads(
        &mut self,
        value: &Value,
        heads: usize,
        seq: usize,
        d_model: usize,
    ) -> Result<Value, String> {
        let d_head = d_model / heads;
        let x3 = self.value_reshape(value, &[seq, heads, d_head])?;
        let a = self.value_transpose_last2(&x3)?;
        let b = self.value_reshape(&a, &[seq * d_head, heads])?;
        let c = self.value_transpose_last2(&b)?;
        self.value_reshape(&c, &[heads, seq, d_head])
    }

    fn value_merge_heads(
        &mut self,
        value: &Value,
        heads: usize,
        seq: usize,
        d_head: usize,
    ) -> Result<Value, String> {
        let a = self.value_transpose_last2(value)?;
        let b = self.value_reshape(&a, &[heads * d_head, seq])?;
        self.value_transpose_last2(&b)
    }

    fn value_multihead_attention(
        &mut self,
        q: &Value,
        k: &Value,
        v: &Value,
        heads: usize,
        causal: bool,
    ) -> Result<Value, String> {
        let q_data = operand_tensor(q).ok_or_else(|| {
            "transformer.multihead_attention: q debe ser tensor o var(...)".to_string()
        })?;
        let k_data = operand_tensor(k).ok_or_else(|| {
            "transformer.multihead_attention: k debe ser tensor o var(...)".to_string()
        })?;
        let v_data = operand_tensor(v).ok_or_else(|| {
            "transformer.multihead_attention: v debe ser tensor o var(...)".to_string()
        })?;
        if q_data.ndim() != 2 || k_data.ndim() != 2 || v_data.ndim() != 2 {
            return Err(format!(
                "transformer.multihead_attention: q, k y v deben ser 2D, pero se obtuvo {}, {}, {}",
                format_shape(q_data.shape()),
                format_shape(k_data.shape()),
                format_shape(v_data.shape())
            ));
        }
        let d_model = q_data.shape()[1];
        if k_data.shape()[1] != d_model || v_data.shape()[1] != d_model {
            return Err(format!(
                "transformer.multihead_attention: las dimensiones no coinciden: q {}, k {} y v {} (el último eje debe ser igual en los tres)",
                format_shape(q_data.shape()),
                format_shape(k_data.shape()),
                format_shape(v_data.shape())
            ));
        }
        if v_data.shape()[0] != k_data.shape()[0] {
            return Err(format!(
                "transformer.multihead_attention: las filas de k y v deben coincidir (k {} y v {})",
                format_shape(k_data.shape()),
                format_shape(v_data.shape())
            ));
        }
        if heads == 0 {
            return Err("transformer.multihead_attention: heads debe ser >= 1".to_string());
        }
        if d_model == 0 {
            return Err(format!(
                "transformer.multihead_attention: la dimensión del modelo no puede ser 0 (forma {})",
                format_shape(q_data.shape())
            ));
        }
        if d_model % heads != 0 {
            return Err(format!(
                "transformer.multihead_attention: d_model ({}) debe ser divisible por heads ({})",
                d_model, heads
            ));
        }
        let q_rows = q_data.shape()[0];
        let k_rows = k_data.shape()[0];
        check_shape_limit("multihead_attention", &[q_rows, d_model])?;
        check_shape_limit("multihead_attention", &[heads, q_rows, k_rows])?;
        let d_head = d_model / heads;
        let qh = self.value_split_heads(q, heads, q_rows, d_model)?;
        let kh = self.value_split_heads(k, heads, k_rows, d_model)?;
        let vh = self.value_split_heads(v, heads, k_rows, d_model)?;
        let kh_t = self.value_transpose_last2(&kh)?;
        let scores = self.value_binary_op(&BinOp::MatMul, &qh, &kh_t)?;
        let scale = 1.0 / (d_head as f64).sqrt();
        let scaled =
            self.value_binary_op(&BinOp::Mul, &scores, &Value::Tensor(Tensor::scalar(scale)))?;
        let masked = if causal {
            let mask = crate::transformer::causal_mask_rect(q_rows, k_rows);
            self.value_binary_op(&BinOp::Add, &scaled, &Value::Tensor(mask))?
        } else {
            scaled
        };
        let weights = self.value_softmax(&masked)?;
        let out = self.value_binary_op(&BinOp::MatMul, &weights, &vh)?;
        self.value_merge_heads(&out, heads, q_rows, d_head)
    }

    fn transformer_var_call(&mut self, id: &str, args: &[Value]) -> Result<Value, String> {
        match id {
            "transformer.linear" => {
                if args.len() < 2 || args.len() > 3 {
                    return Err("transformer.linear espera (x, peso[, bias])".to_string());
                }
                self.value_linear(&args[0], &args[1], args.get(2))
            }
            "transformer.attention" => {
                if args.len() != 3 {
                    return Err("transformer.attention espera (q, k, v)".to_string());
                }
                let (q, k, v) = (&args[0], &args[1], &args[2]);
                let k_data = operand_tensor(k).ok_or_else(|| {
                    "transformer.attention: k debe ser tensor o var(...)".to_string()
                })?;
                if k_data.ndim() < 2 {
                    return Err(format!(
                        "transformer.attention: k debe ser 2D, pero la forma es {}",
                        format_shape(k_data.shape())
                    ));
                }
                let d_k = k_data.shape()[1] as f64;
                let k_t = self.value_transpose_last2(k)?;
                let scores = self.value_binary_op(&BinOp::MatMul, q, &k_t)?;
                let scaled = self.value_binary_op(
                    &BinOp::Mul,
                    &scores,
                    &Value::Tensor(Tensor::scalar(1.0 / d_k.sqrt())),
                )?;
                let attn = self.value_softmax(&scaled)?;
                self.value_binary_op(&BinOp::MatMul, &attn, v)
            }
            "transformer.block" => {
                if args.len() != 7 {
                    return Err("transformer.block espera (x, wq, wk, wv, wo, w1, w2)".to_string());
                }
                let x = &args[0];
                let q = self.value_linear(x, &args[1], None)?;
                let k = self.value_linear(x, &args[2], None)?;
                let v = self.value_linear(x, &args[3], None)?;
                let attn = self.transformer_var_call("transformer.attention", &[q, k, v])?;
                let attn_out = self.value_linear(&attn, &args[4], None)?;
                let residual = self.value_binary_op(&BinOp::Add, x, &attn_out)?;
                let h = self.value_layernorm(&residual)?;
                let hidden_pre = self.value_linear(&h, &args[5], None)?;
                let hidden = self.value_gelu(&hidden_pre)?;
                let mlp = self.value_linear(&hidden, &args[6], None)?;
                let residual2 = self.value_binary_op(&BinOp::Add, &h, &mlp)?;
                self.value_layernorm(&residual2)
            }
            "transformer.multihead_attention" => {
                if args.len() != 4 && args.len() != 5 {
                    return Err(
                        "transformer.multihead_attention espera (q, k, v, heads[, causal])"
                            .to_string(),
                    );
                }
                let heads_raw = value_to_int(&args[3], "transformer.multihead_attention: heads")?;
                if heads_raw <= 0 {
                    return Err("transformer.multihead_attention: heads debe ser >= 1".to_string());
                }
                let causal = if args.len() == 5 {
                    match &args[4] {
                        Value::Bool(flag) => *flag,
                        other => {
                            return Err(format!(
                                "transformer.multihead_attention: el argumento 'causal' debe ser bool, pero se obtuvo {}",
                                other.type_name()
                            ))
                        }
                    }
                } else {
                    false
                };
                self.value_multihead_attention(
                    &args[0],
                    &args[1],
                    &args[2],
                    heads_raw as usize,
                    causal,
                )
            }
            "transformer.block_multihead" => {
                if args.len() != 8 && args.len() != 9 {
                    return Err(
                        "transformer.block_multihead espera (x, wq, wk, wv, wo, w1, w2, heads[, causal])"
                            .to_string(),
                    );
                }
                let heads_raw = value_to_int(&args[7], "transformer.block_multihead: heads")?;
                if heads_raw <= 0 {
                    return Err("transformer.block_multihead: heads debe ser >= 1".to_string());
                }
                let causal = if args.len() == 9 {
                    match &args[8] {
                        Value::Bool(flag) => *flag,
                        other => {
                            return Err(format!(
                                "transformer.block_multihead: el argumento 'causal' debe ser bool, pero se obtuvo {}",
                                other.type_name()
                            ))
                        }
                    }
                } else {
                    false
                };
                let x = &args[0];
                let q = self.value_linear(x, &args[1], None)?;
                let k = self.value_linear(x, &args[2], None)?;
                let v = self.value_linear(x, &args[3], None)?;
                let attn =
                    self.value_multihead_attention(&q, &k, &v, heads_raw as usize, causal)?;
                let attn_out = self.value_linear(&attn, &args[4], None)?;
                let residual = self.value_binary_op(&BinOp::Add, x, &attn_out)?;
                let h = self.value_layernorm(&residual)?;
                let hidden_pre = self.value_linear(&h, &args[5], None)?;
                let hidden = self.value_gelu(&hidden_pre)?;
                let mlp = self.value_linear(&hidden, &args[6], None)?;
                let residual2 = self.value_binary_op(&BinOp::Add, &h, &mlp)?;
                self.value_layernorm(&residual2)
            }
            "transformer.embed" => {
                if args.len() != 2 {
                    return Err("transformer.embed espera (tabla, ids)".to_string());
                }
                let table = &args[0];
                let table_data = operand_tensor(table).ok_or_else(|| {
                    "transformer.embed: la tabla debe ser tensor o var(...)".to_string()
                })?;
                if table_data.ndim() != 2 {
                    return Err(format!(
                        "transformer.embed: la tabla debe ser 2D [vocab, d], pero la forma es {}",
                        format_shape(table_data.shape())
                    ));
                }
                let indices = collect_ids(&args[1], "transformer.embed")?;
                let d = table_data.shape()[1];
                for &idx in &indices {
                    if idx >= table_data.shape()[0] {
                        return Err(format!(
                            "transformer.embed: índice {} fuera de rango (vocab {})",
                            idx,
                            table_data.shape()[0]
                        ));
                    }
                }
                check_shape_limit("transformer.embed", &[indices.len(), d])?;
                let mut data = Vec::with_capacity(indices.len() * d);
                for &idx in &indices {
                    data.extend_from_slice(&table_data.data()[idx * d..(idx + 1) * d]);
                }
                let gathered = Tensor::new(data, vec![indices.len(), d])?;
                match table {
                    Value::Var(_) => {
                        Ok(self.make_var(gathered, VarOp::Embed(indices), vec![table.clone()]))
                    }
                    _ => Ok(Value::Tensor(gathered)),
                }
            }
            "transformer.softmax" => {
                if args.len() != 1 {
                    return Err("transformer.softmax espera (x)".to_string());
                }
                self.value_softmax(&args[0])
            }
            "transformer.layernorm_params" => {
                if args.len() != 1 {
                    return Err(
                        "transformer.layernorm_params espera (d): [gamma=1, beta=0]".to_string()
                    );
                }
                let d = match &args[0] {
                    Value::Number(n) if *n > 0 => *n as usize,
                    Value::Decimal(dec) if dec.fract() == 0.0 && *dec > 0.0 => *dec as usize,
                    other => {
                        return Err(format!(
                            "transformer.layernorm_params: d debe ser un entero positivo, pero se obtuvo {}",
                            other.type_name()
                        ));
                    }
                };
                check_shape_limit("transformer.layernorm_params", &[d])?;
                Ok(Value::List(vec![
                    self.make_var(Tensor::ones(vec![d]), VarOp::Leaf, Vec::new()),
                    self.make_var(Tensor::zeros(vec![d]), VarOp::Leaf, Vec::new()),
                ]))
            }
            "transformer.batchnorm_params" => {
                if args.len() != 1 {
                    return Err(
                        "transformer.batchnorm_params espera (d): [gamma=1, beta=0, media_run=0, var_run=1]"
                            .to_string(),
                    );
                }
                let d = match &args[0] {
                    Value::Number(n) if *n > 0 => *n as usize,
                    Value::Decimal(dec) if dec.fract() == 0.0 && *dec > 0.0 => *dec as usize,
                    other => {
                        return Err(format!(
                            "transformer.batchnorm_params: d debe ser un entero positivo, pero se obtuvo {}",
                            other.type_name()
                        ));
                    }
                };
                check_shape_limit("transformer.batchnorm_params", &[d])?;
                Ok(Value::List(vec![
                    self.make_var(Tensor::ones(vec![d]), VarOp::Leaf, Vec::new()),
                    self.make_var(Tensor::zeros(vec![d]), VarOp::Leaf, Vec::new()),
                    self.make_var(Tensor::zeros(vec![d]), VarOp::Leaf, Vec::new()),
                    self.make_var(Tensor::ones(vec![d]), VarOp::Leaf, Vec::new()),
                ]))
            }
            "transformer.layernorm_var" => {
                if args.len() < 3 || args.len() > 4 {
                    return Err(
                        "transformer.layernorm_var espera (x, gamma, beta[, eps])".to_string()
                    );
                }
                let eps = if args.len() == 4 {
                    match &args[3] {
                        Value::Number(n) => *n as f64,
                        Value::Decimal(d) => *d,
                        other => {
                            return Err(format!(
                            "transformer.layernorm_var: eps debe ser un número, pero se obtuvo {}",
                            other.type_name()
                        ))
                        }
                    }
                } else {
                    crate::transformer::DEFAULT_LAYERNORM_EPS
                };
                if !eps.is_finite() || eps <= 0.0 {
                    return Err(format!(
                        "transformer.layernorm_var: eps debe ser positivo y finito (se obtuvo {})",
                        eps
                    ));
                }
                let x_data = operand_tensor(&args[0]).ok_or_else(|| {
                    "transformer.layernorm_var: x debe ser tensor o var(...)".to_string()
                })?;
                let gamma_data = operand_tensor(&args[1]).ok_or_else(|| {
                    "transformer.layernorm_var: gamma debe ser tensor o var(...)".to_string()
                })?;
                let beta_data = operand_tensor(&args[2]).ok_or_else(|| {
                    "transformer.layernorm_var: beta debe ser tensor o var(...)".to_string()
                })?;
                let out =
                    crate::transformer::layernorm_affine(&x_data, &gamma_data, &beta_data, eps)?;
                Ok(self.make_var(
                    out,
                    VarOp::LayernormAffine(eps),
                    vec![args[0].clone(), args[1].clone(), args[2].clone()],
                ))
            }
            "transformer.batchnorm_var" => {
                if args.len() < 6 || args.len() > 8 {
                    return Err(
                        "transformer.batchnorm_var espera (x, gamma, beta, media_run, var_run, entrenamiento[, momentum, eps])"
                            .to_string(),
                    );
                }
                let training = match &args[5] {
                    Value::Bool(flag) => *flag,
                    other => {
                        return Err(format!(
                            "transformer.batchnorm_var: entrenamiento debe ser bool, pero se obtuvo {}",
                            other.type_name()
                        ));
                    }
                };
                let momentum = if args.len() >= 7 {
                    match &args[6] {
                        Value::Number(n) => *n as f64,
                        Value::Decimal(d) => *d,
                        other => {
                            return Err(format!(
                                "transformer.batchnorm_var: momentum debe ser un número, pero se obtuvo {}",
                                other.type_name()
                            ))
                        }
                    }
                } else {
                    0.1
                };
                if !momentum.is_finite() || !(0.0..1.0).contains(&momentum) {
                    return Err(format!(
                        "transformer.batchnorm_var: momentum debe cumplir 0 <= momentum < 1 (se obtuvo {})",
                        momentum
                    ));
                }
                let eps = if args.len() == 8 {
                    match &args[7] {
                        Value::Number(n) => *n as f64,
                        Value::Decimal(d) => *d,
                        other => {
                            return Err(format!(
                            "transformer.batchnorm_var: eps debe ser un número, pero se obtuvo {}",
                            other.type_name()
                        ))
                        }
                    }
                } else {
                    crate::transformer::DEFAULT_LAYERNORM_EPS
                };
                if !eps.is_finite() || eps <= 0.0 {
                    return Err(format!(
                        "transformer.batchnorm_var: eps debe ser positivo y finito (se obtuvo {})",
                        eps
                    ));
                }
                let x_data = operand_tensor(&args[0]).ok_or_else(|| {
                    "transformer.batchnorm_var: x debe ser tensor o var(...)".to_string()
                })?;
                let gamma_data = operand_tensor(&args[1]).ok_or_else(|| {
                    "transformer.batchnorm_var: gamma debe ser tensor o var(...)".to_string()
                })?;
                let beta_data = operand_tensor(&args[2]).ok_or_else(|| {
                    "transformer.batchnorm_var: beta debe ser tensor o var(...)".to_string()
                })?;
                let mean_data = operand_tensor(&args[3]).ok_or_else(|| {
                    "transformer.batchnorm_var: media_run debe ser tensor o var(...)".to_string()
                })?;
                let var_data = operand_tensor(&args[4]).ok_or_else(|| {
                    "transformer.batchnorm_var: var_run debe ser tensor o var(...)".to_string()
                })?;
                let out = crate::transformer::batchnorm_forward(
                    &x_data,
                    &gamma_data,
                    &beta_data,
                    &mean_data,
                    &var_data,
                    training,
                    eps,
                )?;
                if training {
                    // Actualizar running stats in-place sobre los handles
                    // (no diferencian: son buffers, no parámetros).
                    let (batch_mean, batch_var) = crate::transformer::batch_stats_columns(&x_data)?;
                    let update = |slot: &Value, new_vals: &[f64]| {
                        if let Value::Var(handle) = slot {
                            let mut borrowed = handle.borrow_mut();
                            let old = borrowed.data.data().to_vec();
                            let mut next = Vec::with_capacity(old.len());
                            for (o, &nv) in old.iter().zip(new_vals.iter()) {
                                next.push(momentum * o + (1.0 - momentum) * nv);
                            }
                            if let Ok(t) = Tensor::new(next, borrowed.data.shape().to_vec()) {
                                borrowed.data = t.with_meta(
                                    borrowed.data.dtype(),
                                    borrowed.data.device(),
                                    crate::tensor::next_tensor_id(),
                                );
                            }
                        }
                    };
                    update(&args[3], &batch_mean);
                    update(&args[4], &batch_var);
                }
                let (op, parents) = if training {
                    (
                        VarOp::BatchNormTrain(eps),
                        vec![args[0].clone(), args[1].clone(), args[2].clone()],
                    )
                } else {
                    (
                        VarOp::BatchNormEval(eps),
                        vec![
                            args[0].clone(),
                            args[1].clone(),
                            args[2].clone(),
                            Value::Tensor(mean_data.clone()),
                            Value::Tensor(var_data.clone()),
                        ],
                    )
                };
                Ok(self.make_var(out, op, parents))
            }
            "transformer.layernorm" => {
                if args.is_empty() || args.len() > 2 {
                    return Err("transformer.layernorm espera (x[, eps])".to_string());
                }
                let eps = if args.len() == 2 {
                    match &args[1] {
                        Value::Number(n) => *n as f64,
                        Value::Decimal(d) => *d,
                        other => {
                            return Err(format!(
                                "transformer.layernorm: eps debe ser un número, pero se obtuvo {}",
                                other.type_name()
                            ))
                        }
                    }
                } else {
                    crate::transformer::DEFAULT_LAYERNORM_EPS
                };
                self.value_layernorm_eps(&args[0], eps)
            }
            "transformer.attention_causal" => {
                if args.len() != 3 {
                    return Err("transformer.attention_causal espera (q, k, v)".to_string());
                }
                let (q, k, v) = (&args[0], &args[1], &args[2]);
                let q_data = operand_tensor(q).ok_or_else(|| {
                    "transformer.attention_causal: q debe ser tensor o var(...)".to_string()
                })?;
                let k_data = operand_tensor(k).ok_or_else(|| {
                    "transformer.attention_causal: k debe ser tensor o var(...)".to_string()
                })?;
                let v_data = operand_tensor(v).ok_or_else(|| {
                    "transformer.attention_causal: v debe ser tensor o var(...)".to_string()
                })?;
                if q_data.ndim() != 2 || k_data.ndim() != 2 || v_data.ndim() != 2 {
                    return Err(format!(
                        "transformer.attention_causal: q, k y v deben ser 2D, pero se obtuvo {}, {}, {}",
                        format_shape(q_data.shape()),
                        format_shape(k_data.shape()),
                        format_shape(v_data.shape())
                    ));
                }
                let d_k = k_data.shape()[1];
                if q_data.shape()[1] != d_k {
                    return Err(format!(
                        "transformer.attention_causal: las dimensiones no coinciden: q tiene forma {} y k forma {}",
                        format_shape(q_data.shape()),
                        format_shape(k_data.shape())
                    ));
                }
                if v_data.shape()[0] != k_data.shape()[0] {
                    return Err(format!(
                        "transformer.attention_causal: las filas de k y v deben coincidir (k {} y v {})",
                        format_shape(k_data.shape()),
                        format_shape(v_data.shape())
                    ));
                }
                if d_k == 0 {
                    return Err(
                        "transformer.attention_causal: la dimensión interna no puede ser 0"
                            .to_string(),
                    );
                }
                let k_t = self.value_transpose_last2(&args[1])?;
                let scores = self.value_binary_op(&BinOp::MatMul, q, &k_t)?;
                let scaled = self.value_binary_op(
                    &BinOp::Mul,
                    &scores,
                    &Value::Tensor(Tensor::scalar(1.0 / (d_k as f64).sqrt())),
                )?;
                let mask =
                    crate::transformer::causal_mask_rect(q_data.shape()[0], k_data.shape()[0]);
                let masked = self.value_binary_op(&BinOp::Add, &scaled, &Value::Tensor(mask))?;
                let attn = self.value_softmax(&masked)?;
                self.value_binary_op(&BinOp::MatMul, &attn, v)
            }
            "transformer.block_causal" => {
                if args.len() != 7 {
                    return Err(
                        "transformer.block_causal espera (x, wq, wk, wv, wo, w1, w2)".to_string(),
                    );
                }
                let x = &args[0];
                let q = self.value_linear(x, &args[1], None)?;
                let k = self.value_linear(x, &args[2], None)?;
                let v = self.value_linear(x, &args[3], None)?;
                let attn = self.transformer_var_call("transformer.attention_causal", &[q, k, v])?;
                let attn_out = self.value_linear(&attn, &args[4], None)?;
                let residual = self.value_binary_op(&BinOp::Add, x, &attn_out)?;
                let h = self.value_layernorm(&residual)?;
                let hidden_pre = self.value_linear(&h, &args[5], None)?;
                let hidden = self.value_gelu(&hidden_pre)?;
                let mlp = self.value_linear(&hidden, &args[6], None)?;
                let residual2 = self.value_binary_op(&BinOp::Add, &h, &mlp)?;
                self.value_layernorm(&residual2)
            }
            "transformer.gelu" => {
                if args.len() != 1 {
                    return Err("transformer.gelu espera (x)".to_string());
                }
                self.value_gelu(&args[0])
            }
            "transformer.sigmoid" => {
                if args.len() != 1 {
                    return Err("transformer.sigmoid espera (x)".to_string());
                }
                self.value_sigmoid(&args[0])
            }
            "transformer.relu" => {
                if args.len() != 1 {
                    return Err("transformer.relu espera (x)".to_string());
                }
                match &args[0] {
                    Value::Var(_) => self.var_unary_op("relu", &args[0]),
                    Value::Tensor(tensor) => Ok(Value::Tensor(crate::transformer::relu(tensor))),
                    other => Err(format!(
                        "transformer.relu espera un tensor o variable, pero se obtuvo {}",
                        other.type_name()
                    )),
                }
            }
            _ => Err(format!(
                "'{}' con variables no es diferenciable todavía",
                id
            )),
        }
    }

    fn make_dataloader(&mut self, args: &[Value]) -> Result<Value, String> {
        if args.len() < 3 || args.len() > 5 {
            return Err(
                "datos.dataloader espera (x, y, tamano_lote[, barajar[, semilla]])".to_string(),
            );
        }
        let x = operand_tensor(&args[0])
            .ok_or_else(|| "datos.dataloader: x debe ser un tensor o var(...)".to_string())?;
        let y = operand_tensor(&args[1])
            .ok_or_else(|| "datos.dataloader: y debe ser un tensor o var(...)".to_string())?;
        if x.ndim() == 0 || y.ndim() == 0 {
            return Err("datos.dataloader: x e y deben tener filas (al menos 1D)".to_string());
        }
        let rows = x.shape()[0];
        if rows == 0 || y.shape()[0] != rows {
            return Err(format!(
                "datos.dataloader: x tiene {} filas pero y tiene {}",
                rows,
                y.shape()[0]
            ));
        }
        let batch = value_to_int(&args[2], "el tamano_lote")?;
        if batch <= 0 {
            return Err("datos.dataloader: el tamano_lote debe ser > 0".to_string());
        }
        let shuffle = if args.len() >= 4 {
            match &args[3] {
                Value::Bool(flag) => *flag,
                other => {
                    return Err(format!(
                        "datos.dataloader: barajar debe ser bool, pero se obtuvo {}",
                        other.type_name()
                    ))
                }
            }
        } else {
            false
        };
        let seed = if args.len() >= 5 {
            let raw = value_to_int(&args[4], "la semilla")?;
            if raw < 0 {
                return Err("datos.dataloader: la semilla no puede ser negativa".to_string());
            }
            raw as u64
        } else {
            42
        };
        let order = if shuffle {
            crate::libraries::datos::shuffled_indices(rows, seed)
        } else {
            (0..rows).collect()
        };
        self.loaders.push(LoaderState {
            x,
            y,
            batch: batch as usize,
            shuffle,
            seed,
            epoch: 0,
            order,
            cursor: 0,
        });
        let id = (self.loaders.len() - 1) as i64;
        Ok(Value::Model(vec![
            ("name".to_string(), Value::Str("dataloader".to_string())),
            ("id".to_string(), Value::Number(id)),
            ("filas".to_string(), Value::Number(rows as i64)),
            ("tamano_lote".to_string(), Value::Number(batch)),
        ]))
    }

    fn loader_method(
        &mut self,
        model: &Value,
        name: &str,
        args: &[Value],
    ) -> Result<Value, String> {
        let id_value = match model {
            Value::Model(fields) => fields
                .iter()
                .find(|(key, _)| key == "id")
                .map(|(_, value)| value.clone()),
            _ => None,
        };
        let index = match id_value {
            Some(Value::Number(number)) if number >= 0 => number as usize,
            _ => return Err("Dataloader inválido (sin id)".to_string()),
        };
        if index >= self.loaders.len() {
            return Err("Dataloader inválido (id fuera de rango)".to_string());
        }
        match name {
            "lote" | "next_batch" | "next" => {
                check_no_args(name, args)?;
                let (xb, yb, start) = {
                    let state = &mut self.loaders[index];
                    if state.cursor >= state.order.len() {
                        state.cursor = 0;
                        state.epoch += 1;
                        if state.shuffle {
                            let seed = state
                                .seed
                                .wrapping_add(state.epoch.wrapping_mul(0x9E3779B97F4A7C15));
                            state.order =
                                crate::libraries::datos::shuffled_indices(state.order.len(), seed);
                        }
                    }
                    let start = state.cursor;
                    let end = (start + state.batch).min(state.order.len());
                    let rows = &state.order[start..end];
                    let xb = crate::libraries::datos::gather_rows(&state.x, rows)?;
                    let yb = crate::libraries::datos::gather_rows(&state.y, rows)?;
                    state.cursor = end;
                    (xb, yb, start)
                };
                Ok(Value::Model(vec![
                    ("x".to_string(), Value::Tensor(xb)),
                    ("y".to_string(), Value::Tensor(yb)),
                    ("indice".to_string(), Value::Number(start as i64)),
                ]))
            }
            "len" | "batches" | "cant_lotes" => {
                check_no_args(name, args)?;
                let state = &self.loaders[index];
                let count =
                    state.order.len().div_ceil(state.batch);
                Ok(Value::Number(count as i64))
            }
            "reiniciar" | "reset" => {
                check_no_args(name, args)?;
                let state = &mut self.loaders[index];
                state.cursor = 0;
                state.epoch += 1;
                if state.shuffle {
                    let seed = state
                        .seed
                        .wrapping_add(state.epoch.wrapping_mul(0x9E3779B97F4A7C15));
                    state.order =
                        crate::libraries::datos::shuffled_indices(state.order.len(), seed);
                }
                Ok(Value::Nil)
            }
            "epoch" => {
                check_no_args(name, args)?;
                Ok(Value::Number(self.loaders[index].epoch as i64))
            }
            "lotes_restantes" => {
                check_no_args(name, args)?;
                let state = &self.loaders[index];
                let remaining_rows = state.order.len().saturating_sub(state.cursor);
                let count = remaining_rows.div_ceil(state.batch);
                Ok(Value::Number(count as i64))
            }
            "estado" => {
                check_no_args(name, args)?;
                let state = &self.loaders[index];
                let filas = state.order.len();
                let lotes = filas.div_ceil(state.batch);
                let remaining_rows = filas.saturating_sub(state.cursor);
                let lotes_restantes = remaining_rows.div_ceil(state.batch);
                Ok(Value::Model(vec![
                    ("epoch".to_string(), Value::Number(state.epoch as i64)),
                    ("cursor".to_string(), Value::Number(state.cursor as i64)),
                    ("filas".to_string(), Value::Number(filas as i64)),
                    (
                        "tamano_lote".to_string(),
                        Value::Number(state.batch as i64),
                    ),
                    ("lotes".to_string(), Value::Number(lotes as i64)),
                    (
                        "lotes_restantes".to_string(),
                        Value::Number(lotes_restantes as i64),
                    ),
                    ("barajar".to_string(), Value::Bool(state.shuffle)),
                ]))
            }
            _ => Err(format!(
                "'dataloader' no tiene el método '{}'. Métodos: lote (alias next_batch, next), len (alias batches, cant_lotes), reiniciar (alias reset), estado, epoch, lotes_restantes",
                name
            )),
        }
    }

    fn assign(&mut self, name: &str, value: Value) -> Result<(), String> {
        for scope in self.scopes.iter_mut().rev() {
            if scope.contains_key(name) {
                scope.insert(name.to_string(), value);
                return Ok(());
            }
        }
        Err(format!(
            "Variable no definida: '{}' (no se puede asignar porque no existe; declarala primero con 'let')",
            name
        ))
    }

    fn exec_block(&mut self, stmts: &'a [Stmt]) -> Result<Flow, String> {
        for stmt in stmts {
            let flow = self.exec_stmt(stmt)?;
            if !matches!(flow, Flow::Normal) {
                return Ok(flow);
            }
        }
        Ok(Flow::Normal)
    }

    fn exec_scoped_block(&mut self, stmts: &'a [Stmt]) -> Result<Flow, String> {
        self.scopes.push(HashMap::new());
        let result = self.exec_block(stmts);
        self.scopes.pop();
        result
    }

    fn exec_stmt(&mut self, stmt: &'a Stmt) -> Result<Flow, String> {
        match stmt {
            Stmt::ConstDecl { name, value } => {
                if self.consts.contains(name) {
                    return Err(format!(
                        "'{}' ya está declarada como const (no se puede redeclarar)",
                        name
                    ));
                }
                let evaluated = self.eval_expr(value)?;
                self.define(name.clone(), evaluated);
                self.consts.insert(name.clone());
                Ok(Flow::Normal)
            }
            Stmt::Let {
                name,
                declared_type,
                value,
            } => {
                if self.consts.contains(name) {
                    return Err(format!(
                        "'{}' está declarada como const (no se puede redeclarar con let)",
                        name
                    ));
                }
                let evaluated = self.eval_expr(value)?;
                let validated = validate_type(name, declared_type.as_deref(), evaluated)?;
                self.define(name.clone(), validated);
                Ok(Flow::Normal)
            }
            Stmt::FnDecl { name, params, body } => {
                self.functions
                    .insert(name.clone(), (params.as_slice(), body.as_slice()));
                // Redeclarar con `let` borra cualquier contrato previo.
                self.tree_functions.remove(name);
                self.contracts.remove(name);
                self.fn_kinds.remove(name);
                Ok(Flow::Normal)
            }
            Stmt::TreeDecl {
                name,
                params,
                ret,
                needs,
                gives,
                body,
            } => {
                self.tree_functions
                    .insert(name.clone(), (params.as_slice(), body.as_slice()));
                // Una `tree` pisa a una `let` anterior con el mismo nombre.
                self.functions.remove(name);
                self.fn_kinds.remove(name);
                self.contracts.insert(
                    name.clone(),
                    Contract {
                        params: params.clone(),
                        ret: ret.clone(),
                        needs: needs.clone(),
                        gives: gives.clone(),
                    },
                );
                Ok(Flow::Normal)
            }
            Stmt::Expr(expr) => {
                self.eval_expr(expr)?;
                Ok(Flow::Normal)
            }
            Stmt::When { arms, else_body } => self.exec_when(arms, else_body.as_deref()),
            Stmt::ModelDecl { section, items } => {
                // Inserta reemplazando si la clave ya está: lo último
                // escrito gana (campos explícitos tras un merge, etc.).
                fn put_field(fields: &mut Vec<(String, Value)>, name: String, value: Value) {
                    if let Some(existing) = fields.iter_mut().find(|(k, _)| *k == name) {
                        existing.1 = value;
                    } else {
                        fields.push((name, value));
                    }
                }
                let mut evaluated_fields: Vec<(String, Value)> = Vec::new();
                for item in items {
                    match item {
                        ModelItem::Field(field_name, field_expr) => {
                            let field_value = self.eval_expr(field_expr)?;
                            put_field(&mut evaluated_fields, field_name.clone(), field_value);
                        }
                        ModelItem::Merge(section_name) => {
                            // Fusiona la sección ya declarada en model
                            // (model.configs {...}) dentro de este bloque.
                            let section_fields = match self.lookup("model") {
                                Some(Value::Model(entries)) => entries
                                    .iter()
                                    .find(|(k, _)| k == section_name)
                                    .and_then(|(_, value)| match value {
                                        Value::Model(inner) => Some(inner.clone()),
                                        _ => None,
                                    }),
                                _ => None,
                            };
                            match section_fields {
                                Some(inner) => {
                                    for (name, value) in inner {
                                        put_field(&mut evaluated_fields, name, value);
                                    }
                                }
                                None => {
                                    return Err(format!(
                                        "model.{}(): no existe la sección '{}' en model; declarala antes con model.{} {{ ... }}",
                                        section_name, section_name, section_name
                                    ));
                                }
                            }
                        }
                    }
                }
                let value = Value::Model(evaluated_fields);
                match section {
                    None => {
                        self.define("model".to_string(), value);
                    }
                    Some(section_name) => {
                        // La sección se guarda adentro de model sin
                        // pisar campos planos ni otras secciones.
                        let mut entries = match self.lookup("model") {
                            Some(Value::Model(entries)) => entries,
                            _ => Vec::new(),
                        };
                        put_field(&mut entries, section_name.clone(), value);
                        self.define("model".to_string(), Value::Model(entries));
                    }
                }
                Ok(Flow::Normal)
            }
            Stmt::DgenDecl { fields } => {
                // Igual que un `model {}` clásico pero en la variable
                // `dgen`: declaraciones sueltas (nombres, formatos...)
                // que ningún constructors.* lee. Clave repetida: gana
                // la última, como en las secciones de model.
                let mut evaluated_fields: Vec<(String, Value)> = Vec::new();
                for (field_name, field_expr) in fields {
                    let field_value = self.eval_expr(field_expr)?;
                    if let Some(existing) =
                        evaluated_fields.iter_mut().find(|(k, _)| k == field_name)
                    {
                        existing.1 = field_value;
                    } else {
                        evaluated_fields.push((field_name.clone(), field_value));
                    }
                }
                self.define("dgen".to_string(), Value::Model(evaluated_fields));
                Ok(Flow::Normal)
            }
            Stmt::TestBlock { name, body } => {
                // En corrida normal el test solo se registra; lo
                // ejecuta `tensorlang test` (run_tests_with_source_path).
                self.test_blocks.push((name.clone(), body.as_slice()));
                Ok(Flow::Normal)
            }
            Stmt::CompiledBlock { body } => {
                // Etapa de compilación: chequeos estáticos primero;
                // recién después se ejecuta (con modo compilado activo
                // para fijar/verificar las funciones llamadas).
                for stmt in body {
                    self.compile_check_stmt(stmt)?;
                }
                self.compiled_depth += 1;
                let result = self.exec_block(body);
                self.compiled_depth -= 1;
                result
            }
            Stmt::CompiledCall { expr } => {
                self.compile_check_expr(expr)?;
                self.compiled_depth += 1;
                let result = self.eval_expr(expr);
                self.compiled_depth -= 1;
                result?;
                Ok(Flow::Normal)
            }
            Stmt::LaunchBlock { body } => {
                // Como el `exec` de Python pero con bloque: corre las
                // sentencias enseguida en el scope actual (lo declarado
                // adentro sigue visible después; return/break/continue
                // se propagan al bloque contenedor).
                self.exec_block(body)
            }
            Stmt::LaunchSource { expr } => {
                let code = match self.eval_expr(expr)? {
                    Value::Str(text) => text,
                    other => {
                        return Err(format!(
                            "launch: el código debe ser un stringt, pero se obtuvo {}",
                            other.type_name()
                        ))
                    }
                };
                if self.launch_depth >= 16 {
                    return Err("launch: anidamiento máximo alcanzado (16)".to_string());
                }
                let full = format!("{}\n<end>\n", code);
                let tokens = crate::lexer::tokenize(&full)
                    .map_err(|e| format!("launch: error de sintaxis en el código: {}", e))?;
                let program = crate::parser::Parser::new(tokens)
                    .parse_program()
                    .map_err(|e| format!("launch: error de sintaxis en el código: {}", e))?;
                // Mismo criterio que `export`: el AST se filtra porque
                // las funciones guardan referencias con vida del programa.
                let leaked: &'static [Stmt] = Box::leak(program.into_boxed_slice());
                self.launch_depth += 1;
                let result = self.exec_block(leaked);
                self.launch_depth -= 1;
                result
            }
            Stmt::Trial {
                body,
                handlers,
                final_body,
            } => {
                // `try` a la TensorLang: el cuerpo corre; si falla, el
                // primer brazo `error` que calza (categoría o catch-all)
                // recibe el mensaje (ligado si pidió variable); el
                // `final` corre siempre y su flujo/error manda.
                let mut outcome: Result<Flow, String> = self.exec_block(body);
                if let Err(msg) = &outcome {
                    let category = classify_error(msg);
                    let chosen = handlers.iter().find(|h| {
                        h.category.is_none()
                            || matches!(h.category.as_deref(), Some("all"))
                            || h.category.as_deref() == Some(category)
                            || h.category.as_deref() == Some(error_group(category))
                    });
                    if let Some(handler) = chosen {
                        self.scopes.push(HashMap::new());
                        if let Some(bind) = &handler.bind {
                            self.define(bind.clone(), Value::Str(msg.clone()));
                        }
                        let handler_result = self.exec_block(&handler.body);
                        self.scopes.pop();
                        outcome = handler_result;
                    }
                }
                if let Some(final_stmts) = final_body {
                    match self.exec_block(final_stmts) {
                        Ok(Flow::Normal) => {}
                        Ok(flow) => return Ok(flow),
                        Err(e) => return Err(e),
                    }
                }
                outcome
            }
            Stmt::AssemblyBlock { instrs } => {
                // Ensamblar (no compilar): instrucciones → forma
                // ejecutable, y a la mini-VM de registros.
                run_assembly(instrs);
                Ok(Flow::Normal)
            }
            Stmt::Export(path) => {
                // Corre otro .tlang en este mismo intérprete (estado
                // compartido). Relativo = contra la carpeta del archivo
                // actual (__here__), o sea: el hermano, si está ahí.
                const MAX_EXPORT_DEPTH: usize = 16;
                if self.export_depth >= MAX_EXPORT_DEPTH {
                    return Err(format!(
                        "export '{}': demasiados archivos anidados (¿ciclo de exports?)",
                        path
                    ));
                }
                let (full, program) = self.load_export_program(path)?;
                // __here__/__out__ pasan al hijo mientras corre y se
                // restauran al salir (los exports anidados resuelven
                // contra SU carpeta).
                let prev_here = self.lookup("__here__");
                let prev_out = self.lookup("__out__");
                let child_dir = full
                    .parent()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let child_out = std::path::Path::new(&child_dir)
                    .parent()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default();
                self.define("__here__".to_string(), Value::Str(child_dir));
                self.define("__out__".to_string(), Value::Str(child_out));
                self.export_depth += 1;
                let mut result: Result<(), String> = Ok(());
                for stmt in program {
                    match self.exec_stmt(stmt) {
                        Ok(Flow::Normal) => {}
                        Ok(Flow::Return(_)) => break,
                        Ok(Flow::Break) => {
                            result = Err("break fuera de un bucle".to_string());
                            break;
                        }
                        Ok(Flow::Continue) => {
                            result = Err("continue fuera de un bucle".to_string());
                            break;
                        }
                        Err(e) => {
                            result = Err(format!("export '{}': {}", path, e));
                            break;
                        }
                    }
                }
                self.export_depth -= 1;
                match prev_here {
                    Some(value) => self.define("__here__".to_string(), value),
                    None => {
                        if let Some(scope) = self.scopes.last_mut() {
                            scope.remove("__here__");
                        }
                    }
                }
                match prev_out {
                    Some(value) => self.define("__out__".to_string(), value),
                    None => {
                        if let Some(scope) = self.scopes.last_mut() {
                            scope.remove("__out__");
                        }
                    }
                }
                result?;
                Ok(Flow::Normal)
            }
            Stmt::ImportFromFile { path, members } => {
                // `of "archivo.tlang" export fn1, fn2 alias x`: trae
                // SOLO las funciones pedidas (let/tree), sin ejecutar
                // las demás sentencias del archivo. Se registran igual
                // que una declaración local (modo fijo reseteado).
                let (_full, program) = self.load_export_program(path)?;
                for (name, alias) in members {
                    let local = alias.clone().unwrap_or_else(|| name.clone());
                    let mut imported = false;
                    for stmt in program {
                        match stmt {
                            Stmt::FnDecl {
                                name: fname,
                                params,
                                body,
                            } if fname == name => {
                                self.functions
                                    .insert(local.clone(), (params.as_slice(), body.as_slice()));
                                self.tree_functions.remove(&local);
                                self.contracts.remove(&local);
                                self.fn_kinds.remove(&local);
                                imported = true;
                                break;
                            }
                            Stmt::TreeDecl {
                                name: fname,
                                params,
                                ret,
                                needs,
                                gives,
                                body,
                            } if fname == name => {
                                self.tree_functions
                                    .insert(local.clone(), (params.as_slice(), body.as_slice()));
                                self.functions.remove(&local);
                                self.contracts.insert(
                                    local.clone(),
                                    Contract {
                                        params: params.clone(),
                                        ret: ret.clone(),
                                        needs: needs.clone(),
                                        gives: gives.clone(),
                                    },
                                );
                                self.fn_kinds.remove(&local);
                                imported = true;
                                break;
                            }
                            _ => {}
                        }
                    }
                    if !imported {
                        let available: Vec<String> = program
                            .iter()
                            .filter_map(|stmt| match stmt {
                                Stmt::FnDecl { name, .. } | Stmt::TreeDecl { name, .. } => {
                                    Some(name.clone())
                                }
                                _ => None,
                            })
                            .collect();
                        return Err(format!(
                            "export: el archivo '{}' no define la función '{}' (definidas: {})",
                            path,
                            name,
                            if available.is_empty() {
                                "ninguna".to_string()
                            } else {
                                available.join(", ")
                            }
                        ));
                    }
                }
                Ok(Flow::Normal)
            }
            Stmt::ConfigsBlock { sections } => {
                // `<<configs>>` [/environment] `<<end>>`: imprime el
                // reporte de configuración/entornos (CLI y lenguaje).
                if sections.is_empty() {
                    println!("{}", configs_report());
                } else {
                    for section in sections {
                        match section.as_str() {
                            "environment" => {
                                println!("Environment:\n{}", environment_report())
                            }
                            other => {
                                return Err(format!(
                                    "configs: sección desconocida '/{}' (soportada: /environment)",
                                    other
                                ));
                            }
                        }
                    }
                }
                Ok(Flow::Normal)
            }
            Stmt::Collect { name, alias } => {
                // Proxy liviano y lazy: solo se registran nombres/ids.
                // Nada de la librería se carga hasta acceder a un miembro.
                let bindings = crate::libraries::import(name)?;
                // El alias (`collect time alias tm`) apunta al mismo
                // proxy que el nombre canónico de la librería.
                let proxy = bindings
                    .iter()
                    .find_map(|(_, value)| match value {
                        Value::Library(_) => Some(value.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| Value::Library(name.clone()));
                for (binding_name, value) in bindings {
                    self.define(binding_name, value);
                }
                if let Some(alias_name) = alias {
                    self.define(alias_name.to_string(), proxy);
                }
                Ok(Flow::Normal)
            }
            Stmt::CollectFrom {
                library,
                wildcard,
                members,
            } => {
                // `of <lib> collect <miembros...>` (o `collect *`):
                // valida la librería y deja cada miembro registrado
                // sin prefijo. Sigue siendo lazy: resolve_member solo
                // devuelve el proxy/función, no ejecuta nada.
                let _ = crate::libraries::import(library)?;
                if *wildcard {
                    for member in crate::libraries::member_names(library)? {
                        let value = crate::libraries::resolve_member(library, &member)?;
                        self.define(member, value);
                    }
                } else {
                    for (member, alias) in members {
                        let value = crate::libraries::resolve_member(library, member)?;
                        let local_name = alias.clone().unwrap_or_else(|| member.clone());
                        self.define(local_name, value);
                    }
                }
                Ok(Flow::Normal)
            }
            Stmt::Return(expr) => Ok(Flow::Return(self.eval_expr(expr)?)),
            Stmt::Assign(name, expr) => {
                if self.consts.contains(name) {
                    return Err(format!(
                        "'{}' está declarada como const (no se puede reasignar)",
                        name
                    ));
                }
                let value = self.eval_expr(expr)?;
                self.assign(name, value)?;
                Ok(Flow::Normal)
            }
            Stmt::Break => Ok(Flow::Break),
            Stmt::Continue => Ok(Flow::Continue),
            Stmt::For {
                var,
                start,
                end,
                step,
                body,
            } => self.exec_for(var, start, end, step.as_ref(), body),
            Stmt::ForEach {
                var,
                iterable,
                body,
            } => self.exec_for_each(var, iterable, body),
            Stmt::While { cond, body } => self.exec_while(cond, body),
        }
    }

    /// Un solo scope para todo el loop: la variable del `for` y los `let`
    /// del cuerpo persisten entre iteraciones; al salir se descarta.
    fn exec_for(
        &mut self,
        var: &str,
        start: &Expr,
        end: &Expr,
        step: Option<&Expr>,
        body: &'a [Stmt],
    ) -> Result<Flow, String> {
        let start_value = self.eval_expr(start)?;
        let start_int = value_to_int(&start_value, "el inicio del bucle 'for'")?;
        let end_value = self.eval_expr(end)?;
        let end_int = value_to_int(&end_value, "el fin del bucle 'for'")?;
        let step_int = match step {
            Some(expr) => {
                let step_value = self.eval_expr(expr)?;
                let value = value_to_int(&step_value, "el paso del bucle 'for'")?;
                if value <= 0 {
                    return Err(format!(
                        "El paso del bucle 'for' debe ser un entero positivo (se obtuvo {})",
                        value
                    ));
                }
                value
            }
            None => 1,
        };

        self.scopes.push(HashMap::new());
        let mut result_flow = Flow::Normal;
        let mut current = start_int;
        while current < end_int {
            self.steps += 1;
            if self.steps > MAX_LOOP_STEPS {
                self.scopes.pop();
                return Err(format!(
                    "Límite de pasos del bucle alcanzado (máximo {})",
                    MAX_LOOP_STEPS
                ));
            }
            // Al inicio de cada iteración el scope superior es el del loop.
            self.define(var.to_string(), Value::Number(current));
            match self.exec_block(body) {
                Ok(Flow::Normal) | Ok(Flow::Continue) => {}
                Ok(Flow::Break) => {
                    result_flow = Flow::Normal;
                    break;
                }
                Ok(Flow::Return(value)) => {
                    result_flow = Flow::Return(value);
                    break;
                }
                Err(e) => {
                    self.scopes.pop();
                    return Err(e);
                }
            }
            match current.checked_add(step_int) {
                Some(next) => current = next,
                None => break,
            }
        }
        self.scopes.pop();
        Ok(result_flow)
    }

    /// `for x in lista` / `for x in tensor_1d` / `for c in "texto"`.
    /// La variable y los `let` del cuerpo comparten el scope del loop.
    fn exec_for_each(
        &mut self,
        var: &str,
        iterable: &Expr,
        body: &'a [Stmt],
    ) -> Result<Flow, String> {
        let value = self.eval_expr(iterable)?;
        // Video (`live.on`): streaming de a un frame por vuelta, sin
        // materializar la lista entera (un `break` deja la posición a
        // mitad del stream, que es justo lo que se espera de un live).
        if let Value::LiveVideo(id) = value {
            self.scopes.push(HashMap::new());
            let mut result_flow = Flow::Normal;
            loop {
                self.steps += 1;
                if self.steps > MAX_LOOP_STEPS {
                    self.scopes.pop();
                    return Err(format!(
                        "Límite de pasos del bucle alcanzado (máximo {})",
                        MAX_LOOP_STEPS
                    ));
                }
                let frame = match crate::libraries::vision::live_next_frame(id) {
                    Ok(frame) => frame,
                    Err(e) => {
                        self.scopes.pop();
                        return Err(e);
                    }
                };
                if matches!(frame, Value::Nil) {
                    break;
                }
                self.define(var.to_string(), frame);
                match self.exec_block(body) {
                    Ok(Flow::Normal) | Ok(Flow::Continue) => {}
                    Ok(Flow::Break) => {
                        result_flow = Flow::Normal;
                        break;
                    }
                    Ok(Flow::Return(value)) => {
                        result_flow = Flow::Return(value);
                        break;
                    }
                    Err(e) => {
                        self.scopes.pop();
                        return Err(e);
                    }
                }
            }
            self.scopes.pop();
            return Ok(result_flow);
        }
        let items: Vec<Value> = match value {
            Value::List(items) => items,
            Value::Tensor(tensor) => {
                if tensor.ndim() != 1 {
                    return Err(format!(
                        "El bucle 'for ... in' sobre un tensor espera un tensor 1D, pero se obtuvo la forma {}",
                        format_shape(tensor.shape())
                    ));
                }
                tensor.data().iter().map(|v| Value::Decimal(*v)).collect()
            }
            Value::Var(handle) => {
                let data = handle.borrow().data.clone();
                if data.ndim() != 1 {
                    return Err(format!(
                        "El bucle 'for ... in' sobre un tensor espera un tensor 1D, pero se obtuvo la forma {}",
                        format_shape(data.shape())
                    ));
                }
                data.data().iter().map(|v| Value::Decimal(*v)).collect()
            }
            Value::Str(text) => text.chars().map(|c| Value::Str(c.to_string())).collect(),
            other => {
                return Err(format!(
                    "El bucle 'for ... in' espera una lista, un tensor 1D o un stringt (o un video de live.on), pero se obtuvo {}",
                    other.type_name()
                ))
            }
        };
        if items.len() > MAX_LOOP_STEPS {
            return Err(format!(
                "El bucle 'for ... in' tiene demasiados elementos (máximo {})",
                MAX_LOOP_STEPS
            ));
        }

        self.scopes.push(HashMap::new());
        let mut result_flow = Flow::Normal;
        for item in items {
            self.steps += 1;
            if self.steps > MAX_LOOP_STEPS {
                self.scopes.pop();
                return Err(format!(
                    "Límite de pasos del bucle alcanzado (máximo {})",
                    MAX_LOOP_STEPS
                ));
            }
            self.define(var.to_string(), item);
            match self.exec_block(body) {
                Ok(Flow::Normal) | Ok(Flow::Continue) => {}
                Ok(Flow::Break) => {
                    result_flow = Flow::Normal;
                    break;
                }
                Ok(Flow::Return(value)) => {
                    result_flow = Flow::Return(value);
                    break;
                }
                Err(e) => {
                    self.scopes.pop();
                    return Err(e);
                }
            }
        }
        self.scopes.pop();
        Ok(result_flow)
    }

    /// Un solo scope para todo el loop, reevaluando la condición en cada vuelta.
    fn exec_while(&mut self, cond: &Expr, body: &'a [Stmt]) -> Result<Flow, String> {
        self.scopes.push(HashMap::new());
        let mut result_flow = Flow::Normal;
        loop {
            self.steps += 1;
            if self.steps > MAX_LOOP_STEPS {
                self.scopes.pop();
                return Err(format!(
                    "Límite de pasos del bucle alcanzado (máximo {})",
                    MAX_LOOP_STEPS
                ));
            }
            let condition_value = match self.eval_expr(cond) {
                Ok(value) => value,
                Err(e) => {
                    self.scopes.pop();
                    return Err(e);
                }
            };
            match condition_value {
                Value::Bool(true) => {}
                Value::Bool(false) => break,
                other => {
                    self.scopes.pop();
                    return Err(format!(
                        "La condición de 'while' debe ser bool, pero se obtuvo {}",
                        other.type_name()
                    ));
                }
            }
            match self.exec_block(body) {
                Ok(Flow::Normal) | Ok(Flow::Continue) => {}
                Ok(Flow::Break) => {
                    result_flow = Flow::Normal;
                    break;
                }
                Ok(Flow::Return(value)) => {
                    result_flow = Flow::Return(value);
                    break;
                }
                Err(e) => {
                    self.scopes.pop();
                    return Err(e);
                }
            }
        }
        self.scopes.pop();
        Ok(result_flow)
    }

    fn exec_when(
        &mut self,
        arms: &'a [(Expr, Vec<Stmt>)],
        else_body: Option<&'a [Stmt]>,
    ) -> Result<Flow, String> {
        for (condition, body) in arms {
            let condition_value = self.eval_expr(condition)?;
            match condition_value {
                Value::Bool(true) => return self.exec_scoped_block(body),
                Value::Bool(false) => {}
                other => {
                    return Err(format!(
                        "La condición de 'when' debe ser bool, pero se obtuvo {}",
                        other.type_name()
                    ))
                }
            }
        }
        match else_body {
            Some(body) => self.exec_scoped_block(body),
            None => Ok(Flow::Normal),
        }
    }

    fn eval_expr(&mut self, expr: &Expr) -> Result<Value, String> {
        match expr {
            Expr::Number(n) => Ok(Value::Number(*n)),
            Expr::Decimal(d) => Ok(Value::Decimal(*d)),
            Expr::Str(s) => Ok(Value::Str(s.clone())),
            Expr::InterpStr(parts) => {
                let mut out = String::new();
                for part in parts {
                    match part {
                        InterpPart::Lit(s) => out.push_str(s),
                        InterpPart::Value(expr, decimals) => {
                            let v = self.eval_expr(expr)?;
                            match decimals {
                                None => out.push_str(&v.to_string()),
                                Some(n) => {
                                    let num = match &v {
                                        Value::Decimal(d) => *d,
                                        Value::Number(k) => *k as f64,
                                        _ => {
                                            return Err(format!(
                                                "el formato :.{}f requiere un número, pero se obtuvo {}",
                                                n,
                                                v.type_name()
                                            ));
                                        }
                                    };
                                    out.push_str(&format!("{:.*}", n, num));
                                }
                            }
                        }
                    }
                }
                Ok(Value::Str(out))
            }
            Expr::ModelLit(fields) => {
                // Diccionario literal: clave repetida = gana la última
                // (misma regla que los bloques model/dgen).
                let mut evaluated: Vec<(String, Value)> = Vec::new();
                for (name, expr) in fields {
                    let v = self.eval_expr(expr)?;
                    if let Some(existing) = evaluated.iter_mut().find(|(k, _)| k == name) {
                        existing.1 = v;
                    } else {
                        evaluated.push((name.clone(), v));
                    }
                }
                Ok(Value::Model(evaluated))
            }
            Expr::Comprehension { value, gens } => {
                self.scopes.push(HashMap::new());
                let mut out: Vec<Value> = Vec::new();
                let result = self.eval_comp_gens(value, gens, &mut out);
                self.scopes.pop();
                result?;
                Ok(Value::List(out))
            }
            Expr::Bool(b) => Ok(Value::Bool(*b)),
            Expr::Var(name) => match self.lookup(name) {
                Some(value) => Ok(value),
                // Destinos de `.to(...)` sin comillas: f32, f64, cuda, cpu.
                None if matches!(name.as_str(), "f32" | "f64" | "cuda" | "cpu") => {
                    Ok(Value::Str(name.clone()))
                }
                // Literal `nil` (ej. fin de un stream `live.on`): una
                // variable llamada `nil` definida antes sigue mandando.
                None if name == "nil" => Ok(Value::Nil),
                // Namespace global de quemado: `save.frames(x)` (alias de
                // `vision.burn.video(x)`). Una variable `save` del usuario
                // definida antes sigue mandando.
                None if name == "save" => Ok(Value::Library("save".to_string())),
                None => Err(format!(
                    "Variable no definida: '{}' (se esperaba que existiera)",
                    name
                )),
            },
            Expr::Unary(op, operand) => self.eval_unary(op, operand),
            Expr::Binary(left, op, right) => self.eval_binary(left, op, right),
            Expr::Call(name, args) => self.eval_call(name, args),
            Expr::Member(receiver, member) => {
                let receiver_value = self.eval_expr(receiver)?;
                self.eval_member(receiver_value, member)
            }
            Expr::MethodCall(receiver, name, args) => {
                let receiver_value = self.eval_expr(receiver)?;
                let mut evaluated_args = Vec::with_capacity(args.len());
                for arg in args {
                    evaluated_args.push(self.eval_expr(arg)?);
                }
                if let Value::Model(fields) = &receiver_value {
                    let model_name =
                        fields
                            .iter()
                            .find(|(key, _)| key == "name")
                            .and_then(|(_, value)| match value {
                                Value::Str(s) => Some(s.clone()),
                                _ => None,
                            });
                    if model_name.as_deref() == Some("dataloader") {
                        return self.loader_method(&receiver_value, name, &evaluated_args);
                    }
                    if model_name.as_deref() == Some("optimizer") {
                        return self.optimizer_method(&receiver_value, name, &evaluated_args);
                    }
                }
                if let Value::Tokenizer(id) = &receiver_value {
                    let id = *id;
                    return crate::libraries::tokenizer_method(id, name, &evaluated_args);
                }
                if let Value::Format(id) = &receiver_value {
                    let id = *id;
                    return crate::libraries::format_method(id, name, &evaluated_args);
                }
                if let Value::Model(fields) = &receiver_value {
                    return self.model_method(fields, name, &evaluated_args);
                }
                if let Value::File(id) = &receiver_value {
                    let id = *id;
                    return crate::files::method(id, name, &evaluated_args);
                }
                if let Value::Image(id) = &receiver_value {
                    let id = *id;
                    return crate::libraries::vision::method(id, name, &evaluated_args);
                }
                if let Value::LiveVideo(id) = &receiver_value {
                    let id = *id;
                    return crate::libraries::vision::live_method(id, name, &evaluated_args);
                }
                if let Value::Cronometro(id) = &receiver_value {
                    let id = *id;
                    return crate::libraries::time::cronometro_method(id, name, &evaluated_args);
                }
                if let Value::Str(text) = &receiver_value {
                    return string_method(text, name, &evaluated_args);
                }
                if let Value::List(items) = &receiver_value {
                    return list_method(items, name, &evaluated_args);
                }
                if let Value::Var(handle) = &receiver_value {
                    return self.var_method(handle.clone(), name, &evaluated_args);
                }
                if let Value::Tensor(tensor) = &receiver_value {
                    return tensor_method(tensor, name, &evaluated_args);
                }
                let callee = self.eval_member(receiver_value, name)?;
                self.call_value(callee, &evaluated_args)
            }
            Expr::Array(elements) => self.eval_array(elements),
            Expr::Index(receiver, args) => self.eval_index(receiver, args),
        }
    }

    fn eval_unary(&mut self, op: &UnOp, operand: &Expr) -> Result<Value, String> {
        let value = self.eval_expr(operand)?;
        match op {
            UnOp::Neg => match value {
                Value::Number(n) => match n.checked_neg() {
                    Some(result) => Ok(Value::Number(result)),
                    None => Err("Desbordamiento al negar un número entero".to_string()),
                },
                Value::Decimal(d) => Ok(Value::Decimal(-d)),
                Value::Var(handle) => {
                    let parent = Value::Var(handle.clone());
                    self.var_unary_op("neg", &parent)
                }
                Value::Tensor(tensor) => Ok(Value::Tensor(tensor.map(|v| -v))),
                other => Err(format!(
                    "El operador unario '-' requiere un valor numérico, pero se obtuvo {}",
                    other.type_name()
                )),
            },
            UnOp::Not => match value {
                Value::Bool(b) => Ok(Value::Bool(!b)),
                other => Err(format!(
                    "El operador unario '!' (not) requiere un valor bool, pero se obtuvo {}",
                    other.type_name()
                )),
            },
        }
    }

    fn eval_binary(
        &mut self,
        left_expr: &Expr,
        op: &BinOp,
        right_expr: &Expr,
    ) -> Result<Value, String> {
        match op {
            BinOp::And => {
                let left = self.eval_expr(left_expr)?;
                let left_bool = match left {
                    Value::Bool(b) => b,
                    other => {
                        return Err(format!(
                            "El operador '&&' (and) requiere valores bool, pero se obtuvo {}",
                            other.type_name()
                        ))
                    }
                };
                if !left_bool {
                    return Ok(Value::Bool(false));
                }
                let right = self.eval_expr(right_expr)?;
                return match right {
                    Value::Bool(b) => Ok(Value::Bool(b)),
                    other => Err(format!(
                        "El operador '&&' (and) requiere valores bool, pero se obtuvo {}",
                        other.type_name()
                    )),
                };
            }
            BinOp::Or => {
                let left = self.eval_expr(left_expr)?;
                let left_bool = match left {
                    Value::Bool(b) => b,
                    other => {
                        return Err(format!(
                            "El operador '||' (or) requiere valores bool, pero se obtuvo {}",
                            other.type_name()
                        ))
                    }
                };
                if left_bool {
                    return Ok(Value::Bool(true));
                }
                let right = self.eval_expr(right_expr)?;
                return match right {
                    Value::Bool(b) => Ok(Value::Bool(b)),
                    other => Err(format!(
                        "El operador '||' (or) requiere valores bool, pero se obtuvo {}",
                        other.type_name()
                    )),
                };
            }
            _ => {}
        }

        let left = self.eval_expr(left_expr)?;
        let right = self.eval_expr(right_expr)?;

        if (matches!(left, Value::Var(_)) || matches!(right, Value::Var(_)))
            && matches!(
                op,
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Pow | BinOp::MatMul
            )
        {
            return self.var_binary_op(op, &left, &right);
        }

        if matches!(
            op,
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Pow | BinOp::MatMul
        ) && (matches!(left, Value::Tensor(_)) || matches!(right, Value::Tensor(_)))
        {
            return tensor_binary_op(op, &left, &right);
        }

        match op {
            BinOp::Add => match (&left, &right) {
                (Value::Model(a), Value::Model(b)) => {
                    // Merge de diccionarios: la derecha pisa a la izquierda.
                    let mut merged: Vec<(String, Value)> = a.clone();
                    for (k2, v2) in b {
                        if let Some(existing) = merged.iter_mut().find(|(k, _)| k == k2) {
                            existing.1 = v2.clone();
                        } else {
                            merged.push((k2.clone(), v2.clone()));
                        }
                    }
                    Ok(Value::Model(merged))
                }
                (Value::Str(_), _) | (_, Value::Str(_)) => {
                    let combined = format!("{}{}", left, right);
                    check_text_limit("El operador '+'", &combined)?;
                    Ok(Value::Str(combined))
                }
                (Value::Number(a), Value::Number(b)) => match a.checked_add(*b) {
                    Some(result) => Ok(Value::Number(result)),
                    None => Err("Desbordamiento al sumar números enteros".to_string()),
                },
                _ => match numeric_pair(&left, &right) {
                    Some((a, b)) => Ok(Value::Decimal(a + b)),
                    None => Err(format!(
                        "No se puede sumar {} y {}: el operador '+' requiere números o texto",
                        left.type_name(),
                        right.type_name()
                    )),
                },
            },
            BinOp::Sub => match (&left, &right) {
                (Value::Number(a), Value::Number(b)) => match a.checked_sub(*b) {
                    Some(result) => Ok(Value::Number(result)),
                    None => Err("Desbordamiento al restar números enteros".to_string()),
                },
                _ => match numeric_pair(&left, &right) {
                    Some((a, b)) => Ok(Value::Decimal(a - b)),
                    None => Err(format!(
                        "El operador '-' requiere valores numéricos, pero se obtuvo {} y {}",
                        left.type_name(),
                        right.type_name()
                    )),
                },
            },
            BinOp::Mul => match (&left, &right) {
                (Value::Number(a), Value::Number(b)) => match a.checked_mul(*b) {
                    Some(result) => Ok(Value::Number(result)),
                    None => Err("Desbordamiento al multiplicar números enteros".to_string()),
                },
                _ => match numeric_pair(&left, &right) {
                    Some((a, b)) => Ok(Value::Decimal(a * b)),
                    None => Err(format!(
                        "El operador '*' requiere valores numéricos, pero se obtuvo {} y {}",
                        left.type_name(),
                        right.type_name()
                    )),
                },
            },
            BinOp::Div => match numeric_pair(&left, &right) {
                Some((a, b)) => {
                    if b == 0.0 {
                        Err("División por cero".to_string())
                    } else {
                        Ok(Value::Decimal(a / b))
                    }
                }
                None => Err(format!(
                    "El operador '/' requiere valores numéricos, pero se obtuvo {} y {}",
                    left.type_name(),
                    right.type_name()
                )),
            },
            BinOp::Mod => match (&left, &right) {
                (Value::Number(a), Value::Number(b)) => {
                    if *b == 0 {
                        Err("Módulo por cero: no se puede dividir por cero".to_string())
                    } else {
                        match a.checked_rem(*b) {
                            Some(result) => Ok(Value::Number(result)),
                            None => Err("Desbordamiento al calcular el módulo".to_string()),
                        }
                    }
                }
                _ => match numeric_pair(&left, &right) {
                    Some((a, b)) => {
                        if b == 0.0 {
                            Err("Módulo por cero: no se puede dividir por cero".to_string())
                        } else {
                            Ok(Value::Decimal(a % b))
                        }
                    }
                    None => Err(format!(
                        "El operador '%' requiere valores numéricos, pero se obtuvo {} y {}",
                        left.type_name(),
                        right.type_name()
                    )),
                },
            },
            BinOp::Pow => match numeric_pair(&left, &right) {
                Some((a, b)) => {
                    if a == 0.0 && b < 0.0 {
                        Err("No se puede elevar 0 a una potencia negativa".to_string())
                    } else {
                        let result = a.powf(b);
                        if result.is_nan() {
                            Err("Potencia inválida (resultado no numérico)".to_string())
                        } else {
                            Ok(Value::Decimal(result))
                        }
                    }
                }
                None => Err(format!(
                    "El operador '**' requiere valores numéricos, pero se obtuvo {} y {}",
                    left.type_name(),
                    right.type_name()
                )),
            },
            BinOp::MatMul => Err(format!(
                "El operador '@' requiere dos tensores, pero se obtuvo {} y {}",
                left.type_name(),
                right.type_name()
            )),
            BinOp::Eq => Ok(Value::Bool(values_equal(&left, &right))),
            BinOp::Ne => Ok(Value::Bool(!values_equal(&left, &right))),
            BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge => {
                let ordering = match compare_numeric(&left, &right) {
                    Some(ordering) => ordering,
                    None => {
                        return Err(format!(
                        "La comparación '{}' requiere valores numéricos, pero se obtuvo {} y {}",
                        op_symbol(op),
                        left.type_name(),
                        right.type_name()
                    ))
                    }
                };
                let result = match op {
                    BinOp::Lt => ordering == Ordering::Less,
                    BinOp::Gt => ordering == Ordering::Greater,
                    BinOp::Le => ordering != Ordering::Greater,
                    BinOp::Ge => ordering != Ordering::Less,
                    _ => false,
                };
                Ok(Value::Bool(result))
            }
            BinOp::And | BinOp::Or => {
                Err("El operador lógico no se puede evaluar como operación binaria".to_string())
            }
        }
    }

    fn eval_call(&mut self, name: &str, args: &[Expr]) -> Result<Value, String> {
        if name == "open" {
            return self.eval_open(args);
        }

        if name == "write" {
            println!("{}", self.write_parts(args)?);
            return Ok(Value::Nil);
        }

        if name == "input" {
            return self.eval_input(args);
        }

        if name == "assert" {
            if args.is_empty() || args.len() > 2 {
                return Err("assert espera (condición) o (condición, mensaje)".to_string());
            }
            let condition = self.eval_expr(&args[0])?;
            let passed = match condition {
                Value::Bool(flag) => flag,
                other => {
                    return Err(format!(
                        "assert espera una condición bool, pero se obtuvo {}",
                        other.type_name()
                    ))
                }
            };
            if passed {
                return Ok(Value::Nil);
            }
            let message = if args.len() == 2 {
                match self.eval_expr(&args[1])? {
                    Value::Str(text) => text,
                    other => {
                        return Err(format!(
                            "assert espera el mensaje como stringt, pero se obtuvo {}",
                            other.type_name()
                        ))
                    }
                }
            } else {
                "la condición es falsa".to_string()
            };
            return Err(format!("assert: {}", message));
        }

        // Bloques python.exect / python.exect.save ya reescritos por el
        // preprocesado de main.rs a estas llamadas internas.
        if name == "__python_exect" || name == "__python_exect_save" {
            let save = name == "__python_exect_save";
            if args.len() != 1 {
                return Err(
                    "python.exect espera el bloque de código como único argumento".to_string(),
                );
            }
            let code = match self.eval_expr(&args[0])? {
                Value::Str(text) => text,
                other => {
                    return Err(format!(
                        "python.exect espera un stringt con el código, pero se obtuvo {}",
                        other.type_name()
                    ))
                }
            };
            let initial = self.visible_vars();
            let exported = crate::libraries::python::execute_python(&code, save, &initial)?;
            if save {
                for (var_name, value) in exported {
                    self.define(var_name, value);
                }
            }
            return Ok(Value::Nil);
        }

        if matches!(
            name,
            "tensor" | "zeros" | "ones" | "rand" | "randn" | "eye" | "arange"
        ) {
            let mut evaluated_args = Vec::with_capacity(args.len());
            for arg in args {
                evaluated_args.push(self.eval_expr(arg)?);
            }
            return tensor_builtin(name, &evaluated_args);
        }

        if name == "seed" || name == "semilla" {
            if args.len() != 1 {
                return Err(format!(
                    "'{}' espera 1 argumento (la semilla), pero recibió {}",
                    name,
                    args.len()
                ));
            }
            let value = self.eval_expr(&args[0])?;
            let n = value_to_int(&value, &format!("el argumento de '{}'", name))?;
            crate::tensor::seed_rng(n as u64);
            return Ok(Value::Nil);
        }

        if name == "var" {
            if args.len() != 1 {
                return Err("var espera 1 argumento (tensor o número)".to_string());
            }
            let value = self.eval_expr(&args[0])?;
            return match value {
                Value::Tensor(tensor) => Ok(self.make_var(tensor, VarOp::Leaf, Vec::new())),
                Value::Number(number) => {
                    Ok(self.make_var(Tensor::scalar(number as f64), VarOp::Leaf, Vec::new()))
                }
                Value::Decimal(dec) => {
                    Ok(self.make_var(Tensor::scalar(dec), VarOp::Leaf, Vec::new()))
                }
                Value::Var(_) => Ok(value),
                other => Err(format!(
                    "var espera un tensor o número, pero se obtuvo {}",
                    other.type_name()
                )),
            };
        }

        if name == "lista" || name == "list" {
            // Lista honesta: `lista()` vacía, `lista(a, b, ...)`
            // heterogénea (sin pasar por la lógica de literal tensor).
            let mut items = Vec::with_capacity(args.len());
            for arg in args {
                items.push(self.eval_expr(arg)?);
            }
            return Ok(Value::List(items));
        }

        if name == "mse" {
            if args.len() != 2 {
                return Err("mse espera (prediccion, objetivo)".to_string());
            }
            let pred = self.eval_expr(&args[0])?;
            let target = self.eval_expr(&args[1])?;
            if matches!(pred, Value::Var(_)) || matches!(target, Value::Var(_)) {
                let diff = self.var_binary_op(&BinOp::Sub, &pred, &target)?;
                let squared = self.var_binary_op(&BinOp::Pow, &diff, &Value::Number(2))?;
                return self.var_reduce(&squared, ReduceKind::Mean, None);
            }
            let diff = tensor_binary_op(&BinOp::Sub, &pred, &target)?;
            let squared = tensor_binary_op(&BinOp::Pow, &diff, &Value::Number(2))?;
            return match squared {
                Value::Tensor(tensor) => Ok(Value::Decimal(
                    tensor.reduce(None, ReduceKind::Mean)?.data()[0],
                )),
                other => Ok(other),
            };
        }

        if name == "cross_entropy" {
            if args.len() != 2 && args.len() != 3 {
                return Err("cross_entropy espera (logits, targets[, suavizado])".to_string());
            }
            let logits = self.eval_expr(&args[0])?;
            let targets_value = self.eval_expr(&args[1])?;
            let logits_data = operand_tensor(&logits)
                .ok_or_else(|| "cross_entropy espera logits como tensor o var(...)".to_string())?;
            if logits_data.ndim() != 2 {
                return Err(format!(
                    "cross_entropy espera logits 2D [batch, clases], pero la forma es {}",
                    format_shape(logits_data.shape())
                ));
            }
            let (rows, cols) = (logits_data.shape()[0], logits_data.shape()[1]);
            let targets: Vec<usize> = match &targets_value {
                Value::Tensor(tensor) if tensor.ndim() == 1 => {
                    let mut ids = Vec::with_capacity(tensor.numel());
                    for element in tensor.data() {
                        if element.fract() != 0.0 || *element < 0.0 || *element >= cols as f64 {
                            return Err(format!(
                                "cross_entropy: clase objetivo inválida {}",
                                element
                            ));
                        }
                        ids.push(*element as usize);
                    }
                    ids
                }
                Value::List(items) => {
                    let mut ids = Vec::with_capacity(items.len());
                    for item in items {
                        let id = value_to_int(item, "la clase objetivo")?;
                        if id < 0 || id as usize >= cols {
                            return Err(format!(
                                "cross_entropy: clase objetivo fuera de rango {}",
                                id
                            ));
                        }
                        ids.push(id as usize);
                    }
                    ids
                }
                _ => return Err("cross_entropy espera targets como tensor 1D de ids".to_string()),
            };
            if targets.len() != rows {
                return Err(format!(
                    "cross_entropy: hay {} filas pero {} targets",
                    rows,
                    targets.len()
                ));
            }
            // Suavizado de etiquetas (label smoothing): por defecto 0.05
            // (evita perseguir confianza 1.0 y el overfitting que trae);
            // con 0.0 explícito es la entropía cruzada clásica.
            let smoothing = if args.len() == 3 {
                match self.eval_expr(&args[2])? {
                    Value::Number(number) => number as f64,
                    Value::Decimal(dec) => dec,
                    other => {
                        return Err(format!(
                            "cross_entropy: el suavizado debe ser un número, pero se obtuvo {}",
                            other.type_name()
                        ));
                    }
                }
            } else {
                0.05
            };
            if !(0.0..1.0).contains(&smoothing) {
                return Err(format!(
                    "cross_entropy: el suavizado debe cumplir 0 <= s < 1 (se obtuvo {})",
                    smoothing
                ));
            }
            let nll_smooth = |target_y: f64, uniform_y: f64| {
                (1.0 - smoothing) * target_y + smoothing * uniform_y
            };
            let mut total = 0.0;
            for (row, target) in targets.iter().enumerate() {
                let slice = &logits_data.data()[row * cols..(row + 1) * cols];
                let max = slice.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let log_sum_exp = max + slice.iter().map(|v| (v - max).exp()).sum::<f64>().ln();
                let row_loss: f64 = slice
                    .iter()
                    .enumerate()
                    .map(|(c, &logit)| {
                        let y = if c == *target { 1.0 } else { 0.0 };
                        let u = 1.0 / cols as f64;
                        nll_smooth(y, u) * (log_sum_exp - logit)
                    })
                    .sum();
                total += row_loss;
            }
            let loss = total / rows as f64;
            return match &logits {
                Value::Var(_) => Ok(self.make_var(
                    Tensor::scalar(loss),
                    VarOp::CrossEntropy(targets, smoothing),
                    vec![logits.clone()],
                )),
                _ => Ok(Value::Decimal(loss)),
            };
        }

        if name == "binary_cross_entropy" {
            if args.len() != 2 {
                return Err("binary_cross_entropy espera (logits, targets)".to_string());
            }
            let logits = self.eval_expr(&args[0])?;
            let targets_value = self.eval_expr(&args[1])?;
            let targets = match &targets_value {
                Value::Tensor(tensor) => tensor.clone(),
                other => {
                    return Err(format!(
                        "binary_cross_entropy espera targets como tensor, pero se obtuvo {}",
                        other.type_name()
                    ))
                }
            };
            let logits_data = operand_tensor(&logits).ok_or_else(|| {
                "binary_cross_entropy espera logits como tensor o var(...)".to_string()
            })?;
            if logits_data.shape() != targets.shape() {
                return Err(format!(
                    "binary_cross_entropy: las formas deben coincidir (logits {} y targets {})",
                    format_shape(logits_data.shape()),
                    format_shape(targets.shape())
                ));
            }
            let n = logits_data.numel();
            if n == 0 {
                return Err("binary_cross_entropy: el tensor no puede estar vacío".to_string());
            }
            for &y in targets.data() {
                if !y.is_finite() || !(0.0..=1.0).contains(&y) {
                    return Err(format!(
                        "binary_cross_entropy: cada target debe estar en [0, 1], pero se obtuvo {}",
                        y
                    ));
                }
            }
            let mut total = 0.0;
            for (&x, &y) in logits_data.data().iter().zip(targets.data()) {
                // BCE con logits estable: max(x,0) - x*y + ln(1 + exp(-|x|)).
                total += x.max(0.0) - x * y + (1.0 + (-x.abs()).exp()).ln();
            }
            let loss = total / n as f64;
            return match &logits {
                Value::Var(_) => Ok(self.make_var(
                    Tensor::scalar(loss),
                    VarOp::BinaryCrossEntropy(targets),
                    vec![logits.clone()],
                )),
                _ => Ok(Value::Decimal(loss)),
            };
        }

        if name == "sgd_step"
            || name == "zero_grad"
            || name == "clip_grad"
            || name == "clip_grad_value"
        {
            let is_step = name == "sgd_step";
            let is_clip = name == "clip_grad";
            let is_clip_value = name == "clip_grad_value";
            let expected = if is_step || is_clip || is_clip_value {
                2
            } else {
                1
            };
            if args.len() != expected {
                return Err(format!("{} espera {} argumento(s)", name, expected));
            }
            let params_value = self.eval_expr(&args[0])?;
            let lr = if is_step || is_clip || is_clip_value {
                match self.eval_expr(&args[1])? {
                    Value::Number(number) => number as f64,
                    Value::Decimal(dec) => dec,
                    other => {
                        return Err(format!(
                            "{} espera el segundo argumento como número, pero se obtuvo {}",
                            name,
                            other.type_name()
                        ))
                    }
                }
            } else {
                0.0
            };
            fn collect_handles(value: &Value, out: &mut Vec<VarHandle>) {
                match value {
                    Value::Var(handle) => out.push(handle.clone()),
                    Value::List(items) => {
                        for item in items {
                            collect_handles(item, out);
                        }
                    }
                    _ => {}
                }
            }
            let mut handles: Vec<VarHandle> = Vec::new();
            collect_handles(&params_value, &mut handles);
            if handles.is_empty() {
                return Err(format!(
                    "{} espera una variable var(...) o una lista de variables",
                    name
                ));
            }
            if is_clip {
                if lr <= 0.0 {
                    return Err("clip_grad: max_norm debe ser > 0".to_string());
                }
                let mut sum_sq = 0.0;
                for handle in &handles {
                    if let Some(grad) = handle.borrow().grad.clone() {
                        sum_sq += grad.data().iter().map(|v| v * v).sum::<f64>();
                    }
                }
                let norm = sum_sq.sqrt();
                if norm > lr {
                    let scale = lr / norm;
                    for handle in &handles {
                        let grad = handle.borrow().grad.clone();
                        if let Some(grad) = grad {
                            handle.borrow_mut().grad = Some(grad.map(|v| v * scale));
                        }
                    }
                }
            } else if is_clip_value {
                if lr < 0.0 {
                    return Err("clip_grad_value: max_val debe ser >= 0".to_string());
                }
                for handle in &handles {
                    let grad = handle.borrow().grad.clone();
                    if let Some(grad) = grad {
                        handle.borrow_mut().grad = Some(grad.map(|v| v.clamp(-lr, lr)));
                    }
                }
            } else {
                for handle in &handles {
                    if is_step {
                        let grad = handle.borrow().grad.clone();
                        if let Some(grad) = grad {
                            handle.borrow_mut().data.sub_scaled(&grad, lr);
                        }
                    } else {
                        handle.borrow_mut().grad = None;
                    }
                }
            }
            return Ok(Value::Nil);
        }

        if name == "grad_norm" || name == "num_params" {
            if args.len() != 1 {
                return Err(format!("{} espera (params)", name));
            }
            let params_value = self.eval_expr(&args[0])?;
            let mut handles: Vec<VarHandle> = Vec::new();
            collect_unique_var_handles(&params_value, &mut handles);
            if handles.is_empty() {
                return Err(format!(
                    "{} espera una variable var(...) o una lista de variables",
                    name
                ));
            }
            if name == "num_params" {
                let mut total: usize = 0;
                for handle in &handles {
                    total = total.saturating_add(handle.borrow().data.numel());
                }
                return Ok(Value::Number(total as i64));
            }
            let mut sum_sq = 0.0;
            for handle in &handles {
                if let Some(grad) = handle.borrow().grad.clone() {
                    sum_sq += grad.data().iter().map(|v| v * v).sum::<f64>();
                }
            }
            return Ok(Value::Decimal(sum_sq.sqrt()));
        }

        if name == "linear_var" {
            if args.len() != 2 {
                return Err("linear_var espera (in_features, out_features)".to_string());
            }
            let in_features = value_to_int(&self.eval_expr(&args[0])?, "in_features")?;
            let out_features = value_to_int(&self.eval_expr(&args[1])?, "out_features")?;
            if in_features <= 0 || out_features <= 0 {
                return Err("linear_var: las dimensiones deben ser positivas".to_string());
            }
            check_shape_limit("linear_var", &[out_features as usize, in_features as usize])?;
            let scale = (2.0 / (in_features + out_features) as f64).sqrt();
            let data =
                Tensor::randn(vec![out_features as usize, in_features as usize]).map(|v| v * scale);
            return Ok(self.make_var(data, VarOp::Leaf, Vec::new()));
        }

        if name == "gather" {
            if args.len() != 2 {
                return Err("gather espera (tabla, ids)".to_string());
            }
            let table = self.eval_expr(&args[0])?;
            let ids_value = self.eval_expr(&args[1])?;
            let table_data = operand_tensor(&table)
                .ok_or_else(|| "gather espera una tabla tensor o var(...)".to_string())?;
            if table_data.ndim() != 2 {
                return Err(format!(
                    "gather espera una tabla 2D [vocab, d], pero la forma es {}",
                    format_shape(table_data.shape())
                ));
            }
            let indices = collect_ids(&ids_value, "gather")?;
            let d = table_data.shape()[1];
            for &idx in &indices {
                if idx >= table_data.shape()[0] {
                    return Err(format!(
                        "gather: índice {} fuera de rango (vocab {})",
                        idx,
                        table_data.shape()[0]
                    ));
                }
            }
            check_shape_limit("gather", &[indices.len(), d])?;
            let mut data = Vec::with_capacity(indices.len() * d);
            for &idx in &indices {
                data.extend_from_slice(&table_data.data()[idx * d..(idx + 1) * d]);
            }
            let gathered = Tensor::new(data, vec![indices.len(), d])?;
            return match &table {
                Value::Var(_) => {
                    Ok(self.make_var(gathered, VarOp::Embed(indices), vec![table.clone()]))
                }
                _ => Ok(Value::Tensor(gathered)),
            };
        }

        if name == "accuracy" {
            if args.len() != 2 {
                return Err("accuracy espera (logits, targets)".to_string());
            }
            let logits = self.eval_expr(&args[0])?;
            let targets_value = self.eval_expr(&args[1])?;
            let logits_data = operand_tensor(&logits)
                .ok_or_else(|| "accuracy espera logits como tensor o var(...)".to_string())?;
            if logits_data.ndim() != 2 {
                return Err(format!(
                    "accuracy espera logits 2D [batch, clases], pero la forma es {}",
                    format_shape(logits_data.shape())
                ));
            }
            let targets = collect_ids(&targets_value, "accuracy")?;
            let (rows, cols) = (logits_data.shape()[0], logits_data.shape()[1]);
            if targets.len() != rows {
                return Err(format!(
                    "accuracy: hay {} filas pero {} targets",
                    rows,
                    targets.len()
                ));
            }
            let mut correct = 0usize;
            for (slice, &target) in logits_data.data().chunks(cols.max(1)).zip(targets.iter()) {
                let mut best = 0usize;
                for j in 1..cols {
                    if slice[j] > slice[best] {
                        best = j;
                    }
                }
                if best == target {
                    correct += 1;
                }
            }
            return Ok(Value::Decimal(correct as f64 / rows as f64));
        }

        if matches!(name, "adam" | "adamw" | "rmsprop" | "sgd" | "lion") {
            fn opt_number(value: &Value, what: &str) -> Result<f64, String> {
                match value {
                    Value::Number(number) => Ok(*number as f64),
                    Value::Decimal(dec) => Ok(*dec),
                    other => Err(format!(
                        "{} espera un número, pero se obtuvo {}",
                        what,
                        other.type_name()
                    )),
                }
            }
            let is_adam = name == "adam" || name == "adamw";
            let kind = match name {
                "rmsprop" => OptKind::Rmsprop,
                "sgd" => OptKind::Sgd,
                "lion" => OptKind::Lion,
                _ => OptKind::Adam,
            };
            let expected = match name {
                "adam" | "adamw" => (2..=3).contains(&args.len()),
                "sgd" => (2..=4).contains(&args.len()),
                _ => (2..=5).contains(&args.len()),
            };
            if !expected {
                return Err(match name {
                    "adam" | "adamw" => "adam espera (params, lr[, weight_decay])".to_string(),
                    "sgd" => "sgd espera (params, lr[, momentum[, weight_decay]])".to_string(),
                    "lion" => {
                        "lion espera (params, lr[, beta1[, beta2[, weight_decay]]])".to_string()
                    }
                    _ => "rmsprop espera (params, lr[, alpha[, epsilon[, weight_decay]]])"
                        .to_string(),
                });
            }
            let params_value = self.eval_expr(&args[0])?;
            let lr = opt_number(&self.eval_expr(&args[1])?, name)?;
            if !lr.is_finite() || lr <= 0.0 {
                return Err(format!(
                    "{}: la tasa debe ser positiva y finita (se obtuvo {})",
                    name, lr
                ));
            }
            // Defaults buenos: decay chico siempre, salvo 0.0 explícito.
            let mut weight_decay = 0.01f64;
            let mut momentum = 0.9f64;
            let mut alpha = 0.99f64;
            let mut epsilon = 1e-8f64;
            let mut beta1 = 0.9f64;
            let mut beta2 = 0.999f64;
            if is_adam {
                if args.len() == 3 {
                    weight_decay = opt_number(&self.eval_expr(&args[2])?, name)?;
                }
                if weight_decay < 0.0 || !weight_decay.is_finite() {
                    return Err(format!(
                        "{}: el weight decay no puede ser negativo ni no finito (se obtuvo {})",
                        name, weight_decay
                    ));
                }
            } else if kind == OptKind::Sgd {
                if args.len() >= 3 {
                    momentum = opt_number(&self.eval_expr(&args[2])?, name)?;
                }
                if args.len() == 4 {
                    weight_decay = opt_number(&self.eval_expr(&args[3])?, name)?;
                }
                if !momentum.is_finite() || momentum < 0.0 || momentum >= 1.0 {
                    return Err(format!(
                        "sgd: el momentum debe cumplir 0 <= momentum < 1 (se obtuvo {})",
                        momentum
                    ));
                }
                if weight_decay < 0.0 || !weight_decay.is_finite() {
                    return Err(format!(
                        "sgd: el weight decay no puede ser negativo ni no finito (se obtuvo {})",
                        weight_decay
                    ));
                }
            } else if kind == OptKind::Lion {
                // lion: beta1, beta2, weight_decay en ese orden.
                if args.len() >= 3 {
                    beta1 = opt_number(&self.eval_expr(&args[2])?, name)?;
                }
                if args.len() >= 4 {
                    beta2 = opt_number(&self.eval_expr(&args[3])?, name)?;
                }
                if args.len() == 5 {
                    weight_decay = opt_number(&self.eval_expr(&args[4])?, name)?;
                }
                if !beta1.is_finite() || !(0.0..1.0).contains(&beta1) {
                    return Err(format!(
                        "lion: beta1 debe cumplir 0 <= beta1 < 1 (se obtuvo {})",
                        beta1
                    ));
                }
                if !beta2.is_finite() || !(0.0..1.0).contains(&beta2) {
                    return Err(format!(
                        "lion: beta2 debe cumplir 0 <= beta2 < 1 (se obtuvo {})",
                        beta2
                    ));
                }
                if weight_decay < 0.0 || !weight_decay.is_finite() {
                    return Err(format!(
                        "lion: el weight decay no puede ser negativo ni no finito (se obtuvo {})",
                        weight_decay
                    ));
                }
            } else {
                // rmsprop: alpha, epsilon, weight_decay en ese orden.
                if args.len() >= 3 {
                    alpha = opt_number(&self.eval_expr(&args[2])?, name)?;
                }
                if args.len() >= 4 {
                    epsilon = opt_number(&self.eval_expr(&args[3])?, name)?;
                }
                if args.len() == 5 {
                    weight_decay = opt_number(&self.eval_expr(&args[4])?, name)?;
                }
                if !alpha.is_finite() || !(0.0..1.0).contains(&alpha) {
                    return Err(format!(
                        "rmsprop: alpha debe cumplir 0 <= alpha < 1 (se obtuvo {})",
                        alpha
                    ));
                }
                if !epsilon.is_finite() || epsilon <= 0.0 {
                    return Err(format!(
                        "rmsprop: epsilon debe ser positivo y finito (se obtuvo {})",
                        epsilon
                    ));
                }
                if weight_decay < 0.0 || !weight_decay.is_finite() {
                    return Err(format!(
                        "rmsprop: el weight decay no puede ser negativo ni no finito (se obtuvo {})",
                        weight_decay
                    ));
                }
            }
            let mut handles: Vec<VarHandle> = Vec::new();
            collect_var_handles(&params_value, &mut handles);
            if handles.is_empty() {
                return Err(format!(
                    "{} espera una variable var(...) o una lista de variables",
                    name
                ));
            }
            let zeros = |h: &VarHandle| Tensor::zeros(h.borrow().data.shape().to_vec());
            let m: Vec<Tensor> = handles.iter().map(&zeros).collect();
            let v: Vec<Tensor> = handles.iter().map(&zeros).collect();
            let velocity: Vec<Tensor> = handles.iter().map(&zeros).collect();
            self.optimizers.push(AdamState {
                params: handles,
                lr,
                weight_decay,
                kind,
                beta1,
                beta2,
                epsilon,
                alpha,
                momentum,
                m,
                v,
                velocity,
                t: 0,
            });
            let id = (self.optimizers.len() - 1) as i64;
            return Ok(Value::Model(vec![
                ("name".to_string(), Value::Str("optimizer".to_string())),
                ("id".to_string(), Value::Number(id)),
            ]));
        }

        if name == "save_params" || name == "load_params" {
            let is_save = name == "save_params";
            if args.len() != 2 {
                return Err(format!("{} espera (ruta, [params])", name));
            }
            let path = match self.eval_expr(&args[0])? {
                Value::Str(text) => text,
                other => {
                    return Err(format!(
                        "{} espera la ruta como stringt, pero se obtuvo {}",
                        name,
                        other.type_name()
                    ))
                }
            };
            let params_value = self.eval_expr(&args[1])?;
            let mut handles: Vec<VarHandle> = Vec::new();
            collect_var_handles(&params_value, &mut handles);
            if handles.is_empty() {
                return Err(format!(
                    "{} espera una variable var(...) o una lista de variables",
                    name
                ));
            }
            if is_save {
                let parts: Vec<String> = handles
                    .iter()
                    .map(|h| crate::libraries::notebooks::tensor_to_json(&h.borrow().data))
                    .collect();
                let content = format!("{{\"params\": [{}]}}\n", parts.join(", "));
                std::fs::write(&path, content).map_err(|e| {
                    format!("No se pudieron guardar los parámetros en '{}': {}", path, e)
                })?;
                // Pesos guardados: se queman en RAM los frames ya
                // entregados por los streams `live.on` abiertos (no
                // van a disco: eran el volquete transitorio del loop).
                let _ = crate::libraries::vision::burn_all_live_frames();
            } else {
                let text = std::fs::read_to_string(&path).map_err(|e| {
                    format!("No se pudieron leer los parámetros de '{}': {}", path, e)
                })?;
                let rest = crate::libraries::notebooks::find_key_value_start(&text, "params")
                    .ok_or_else(|| format!("El archivo '{}' no tiene params", path))?;
                let chars: Vec<char> = rest.chars().collect();
                let mut pos = 0usize;
                let parsed = crate::libraries::notebooks::parse_json_value(&chars, &mut pos)
                    .ok_or_else(|| "JSON de parámetros inválido".to_string())?;
                let items = match &parsed {
                    crate::libraries::notebooks::JsonVal::Arr(items) => items,
                    _ => return Err("El archivo de parámetros no tiene una lista".to_string()),
                };
                if items.len() != handles.len() {
                    return Err(format!(
                        "load_params: el archivo tiene {} tensors pero se pasaron {} variables",
                        items.len(),
                        handles.len()
                    ));
                }
                for (item, handle) in items.iter().zip(handles.iter()) {
                    let tensor = crate::libraries::notebooks::json_val_to_tensor(item)?;
                    if tensor.shape() != handle.borrow().data.shape() {
                        return Err(format!(
                            "load_params: forma {} no coincide con la variable {}",
                            format_shape(tensor.shape()),
                            format_shape(handle.borrow().data.shape())
                        ));
                    }
                    handle.borrow_mut().data = tensor;
                }
            }
            return Ok(Value::Bool(true));
        }

        // `guardar_int8` / `cargar_int8` como builtins cortos tras
        // `collect optimizers` (mismo camino que por librería).
        if name == "guardar_int8" || name == "cargar_int8" {
            if args.len() != 2 {
                return Err(format!("{} espera (ruta, [params])", name));
            }
            let path = match self.eval_expr(&args[0])? {
                Value::Str(text) => text,
                other => {
                    return Err(format!(
                        "{} espera la ruta como stringt, pero se obtuvo {}",
                        name,
                        other.type_name()
                    ))
                }
            };
            let params_value = self.eval_expr(&args[1])?;
            let is_save = name == "guardar_int8";
            return save_params_int8_values(&path, &params_value, is_save);
        }

        // Forma corta tras `collect`: una variable con un NativeFn
        // (ej. `processor()` / `os()` de la librería computer).
        if let Some(Value::NativeFn(id)) = self.lookup(name) {
            let mut evaluated_args = Vec::with_capacity(args.len());
            for arg in args {
                evaluated_args.push(self.eval_expr(arg)?);
            }
            return self.call_value(Value::NativeFn(id), &evaluated_args);
        }

        // Resolución: `let f(...)` (sin contrato) o `tree f(...)`
        // (con contrato). Los nombres de parámetros de `tree`
        // viven en tuplas (nombre, tipo) del AST.
        let (param_names, contract, body) = if let Some(contract) = self.contracts.get(name) {
            let (tree_params, body) = match self.tree_functions.get(name) {
                Some(definition) => *definition,
                None => {
                    return Err(format!(
                        "Función no definida: '{}' (se esperaba que existiera)",
                        name
                    ))
                }
            };
            let names: Vec<String> = tree_params.iter().map(|(p, _)| p.clone()).collect();
            (names, Some(contract.clone()), body)
        } else if let Some((params, body)) = self.functions.get(name) {
            ((*params).to_vec(), None, *body)
        } else {
            return Err(format!(
                "Función no definida: '{}' (se esperaba que existiera)",
                name
            ));
        };

        // Modo fijo compilada/interpretada (ver `compiled`): se fija
        // en el primer uso y mezclar modos es error.
        self.check_fn_kind(name)?;

        if param_names.len() != args.len() {
            return Err(format!(
                "La función '{}' espera {} argumento(s), pero recibió {}",
                name,
                param_names.len(),
                args.len()
            ));
        }

        let mut evaluated_args = Vec::with_capacity(args.len());
        for arg in args {
            evaluated_args.push(self.eval_expr(arg)?);
        }

        // Contrato de entrada: cada argumento contra su tipo
        // declarado (misma validación/coerción que `let x: tipo`).
        if let Some(contract) = &contract {
            for (i, value) in evaluated_args.iter_mut().enumerate() {
                let (param_name, declared) = &contract.params[i];
                if let Some(declared_type) = declared {
                    let got = value.type_name();
                    let raw = std::mem::replace(value, Value::Nil);
                    match validate_type(param_name, Some(declared_type), raw) {
                        Ok(validated) => *value = validated,
                        Err(_) => {
                            return Err(format!(
                                "Contrato roto en '{}': el parámetro '{}' esperaba {}, pero se obtuvo {}",
                                name, param_name, declared_type, got
                            ));
                        }
                    }
                }
            }
        }

        let mut param_scope: HashMap<String, Value> = HashMap::new();
        for (param, value) in param_names.iter().zip(evaluated_args) {
            param_scope.insert(param.clone(), value);
        }

        // Contrato de entrada `needs <expr>`: se evalúa con los
        // parámetros ligados en un scope temporal (sin tocar el
        // cuerpo todavía); debe dar `true`.
        if let Some(contract) = &contract {
            if !contract.needs.is_empty() {
                let saved = std::mem::take(&mut self.scopes);
                let global = if saved.is_empty() {
                    HashMap::new()
                } else {
                    saved[0].clone()
                };
                let mut check_scope = global;
                for (k, v) in &param_scope {
                    check_scope.insert(k.clone(), v.clone());
                }
                self.scopes = vec![check_scope];
                let mut needs_result: Result<(), String> = Ok(());
                for expr in &contract.needs {
                    match self.eval_expr(expr) {
                        Ok(Value::Bool(true)) => {}
                        Ok(other) => {
                            needs_result = Err(format!(
                                "Contrato roto en '{}' (needs): la condición no se cumplió (se obtuvo {})",
                                name, other
                            ));
                            break;
                        }
                        Err(e) => {
                            needs_result =
                                Err(format!("Contrato roto en '{}' (needs): {}", name, e));
                            break;
                        }
                    }
                }
                if saved.is_empty() {
                    self.scopes = vec![HashMap::new()];
                } else {
                    self.scopes = saved;
                }
                needs_result?;
            }
        }

        let mut saved_scopes = std::mem::take(&mut self.scopes);
        let global_scope = if saved_scopes.is_empty() {
            HashMap::new()
        } else {
            saved_scopes[0].clone()
        };
        self.scopes = vec![global_scope, param_scope.clone()];

        let depth = self.call_depth + 1;
        if depth > MAX_CALL_DEPTH {
            return Err(format!(
                "Límite de recursión alcanzado al llamar a '{}' (máximo {})",
                name, MAX_CALL_DEPTH
            ));
        }
        self.call_depth = depth;

        let result = self.exec_block(body);
        self.call_depth -= 1;

        let new_global = if self.scopes.is_empty() {
            HashMap::new()
        } else {
            self.scopes[0].clone()
        };
        if saved_scopes.is_empty() {
            self.scopes = vec![new_global];
        } else {
            saved_scopes[0] = new_global;
            self.scopes = saved_scopes;
        }

        match result {
            Ok(Flow::Return(value)) => {
                // Contrato de salida `gives <expr>`: se evalúa con
                // `out` = lo devuelto y los parámetros ligados.
                if let Some(contract) = &contract {
                    if let Some(gives_expr) = &contract.gives {
                        let mut check_scope_outer = self.scopes.clone();
                        if !check_scope_outer.is_empty() {
                            // Ligar parámetros originales + `out`:
                            // `gives` puede usar ambos (p. ej.
                            // `out.shape == [x.shape[0], w.shape[1]]`).
                            for param_name in &param_names {
                                if let Some(param_value) = param_scope.get(param_name) {
                                    check_scope_outer[0]
                                        .insert(param_name.clone(), param_value.clone());
                                }
                            }
                            check_scope_outer[0].insert("out".to_string(), value.clone());
                        }
                        let saved = std::mem::take(&mut self.scopes);
                        self.scopes = check_scope_outer;
                        let gives_result = self.eval_expr(gives_expr);
                        if saved.is_empty() {
                            self.scopes = vec![HashMap::new()];
                        } else {
                            self.scopes = saved;
                        }
                        match gives_result {
                            Ok(Value::Bool(true)) => {}
                            Ok(other) => {
                                return Err(format!(
                                    "Contrato roto en '{}' (gives): la condición no se cumplió (se obtuvo {})",
                                    name, other
                                ));
                            }
                            Err(e) => {
                                return Err(format!("Contrato roto en '{}' (gives): {}", name, e));
                            }
                        }
                    }
                }
                // Contrato de salida: lo devuelto contra lo prometido
                // con `-> tipo`. Sin `->` no hay chequeo (como `let`).
                if let Some(contract) = &contract {
                    if let Some(declared_type) = &contract.ret {
                        let got = value.type_name();
                        return match validate_type(name, Some(declared_type), value) {
                            Ok(validated) => Ok(validated),
                            Err(_) => Err(format!(
                                "Contrato roto en '{}': se esperaba {} al retornar, pero se obtuvo {}",
                                name, declared_type, got
                            )),
                        };
                    }
                }
                Ok(value)
            }
            Ok(Flow::Normal) => {
                if let Some(contract) = &contract {
                    if contract.ret.is_some() {
                        return Err(format!(
                            "Contrato roto en '{}': prometió retornar {} pero terminó sin return",
                            name,
                            contract.ret.as_deref().unwrap_or("")
                        ));
                    }
                }
                Ok(Value::Nil)
            }
            Ok(Flow::Break) => Err("break fuera de un bucle".to_string()),
            Ok(Flow::Continue) => Err("continue fuera de un bucle".to_string()),
            Err(e) => Err(e),
        }
    }

    fn eval_array(&mut self, elements: &[Expr]) -> Result<Value, String> {
        if elements.is_empty() {
            return Ok(Value::Tensor(Tensor::new(Vec::new(), vec![0])?));
        }
        let mut values: Vec<Value> = Vec::with_capacity(elements.len());
        for element in elements {
            values.push(self.eval_expr(element)?);
        }
        if values.iter().any(|v| matches!(v, Value::Var(_))) {
            // Lista de parámetros (p. ej. [w1, w2] para sgd_step).
            check_list_shape("El literal de lista", &values)?;
            return Ok(Value::List(values));
        }
        if values
            .iter()
            .all(|v| matches!(v, Value::Number(_) | Value::Decimal(_)))
        {
            let data: Vec<f64> = values.iter().filter_map(to_decimal).collect();
            let len = data.len();
            return Ok(Value::Tensor(Tensor::new(data, vec![len])?));
        }
        if values.iter().all(|v| matches!(v, Value::Tensor(_))) {
            let mut trailing: Option<Vec<usize>> = None;
            let mut data: Vec<f64> = Vec::new();
            for value in &values {
                if let Value::Tensor(tensor) = value {
                    match &trailing {
                        None => trailing = Some(tensor.shape().to_vec()),
                        Some(prev) if prev.as_slice() != tensor.shape() => {
                            return Err(format!(
                                "Todas las filas de un literal tensor deben tener la misma forma; se obtuvo {} y {}",
                                format_shape(prev),
                                format_shape(tensor.shape())
                            ));
                        }
                        _ => {}
                    }
                    data.extend(tensor.data().iter().cloned());
                }
            }
            let mut shape = vec![values.len()];
            shape.extend(trailing.unwrap_or_default());
            return Ok(Value::Tensor(Tensor::new(data, shape)?));
        }
        // Textos, bools, modelos, listas o mezclas: lista indexable.
        check_list_shape("El literal de lista", &values)?;
        Ok(Value::List(values))
    }

    fn slice_indices_from_exprs(
        &mut self,
        start_expr: &Option<Box<Expr>>,
        end_expr: &Option<Box<Expr>>,
        step_expr: &Option<Box<Expr>>,
        len: i64,
    ) -> Result<Vec<usize>, String> {
        let start_opt = match start_expr {
            Some(expr) => {
                let value = self.eval_expr(expr)?;
                Some(value_to_int(&value, "el inicio del slice")?)
            }
            None => None,
        };
        let end_opt = match end_expr {
            Some(expr) => {
                let value = self.eval_expr(expr)?;
                Some(value_to_int(&value, "el fin del slice")?)
            }
            None => None,
        };
        let step = match step_expr {
            Some(expr) => {
                let value = self.eval_expr(expr)?;
                value_to_int(&value, "el paso del slice")?
            }
            None => 1,
        };
        slice_indices(len, start_opt, end_opt, step)
    }

    fn eval_index(&mut self, receiver: &Expr, args: &[IndexArg]) -> Result<Value, String> {
        let receiver_value = self.eval_expr(receiver)?;
        if let Value::List(items) = &receiver_value {
            if args.len() > 1 {
                return Err(format!(
                    "Una lista solo admite un índice o un slice, pero se pasaron {}",
                    args.len()
                ));
            }
            if args.is_empty() {
                return Ok(Value::List(items.clone()));
            }
            let len = items.len() as i64;
            return match &args[0] {
                IndexArg::Single(index_expr) => {
                    let value = self.eval_expr(index_expr)?;
                    let raw = value_to_int(&value, "el índice de la lista")?;
                    let normalized = if raw < 0 {
                        raw.saturating_add(len)
                    } else {
                        raw
                    };
                    if normalized < 0 || normalized >= len {
                        return Err(format!(
                            "Índice {} fuera de rango para una lista de {} elemento(s)",
                            raw, len
                        ));
                    }
                    Ok(items[normalized as usize].clone())
                }
                IndexArg::Slice(start_expr, end_expr, step_expr) => {
                    let indices =
                        self.slice_indices_from_exprs(start_expr, end_expr, step_expr, len)?;
                    Ok(Value::List(
                        indices.iter().map(|&i| items[i].clone()).collect(),
                    ))
                }
            };
        }
        if let Value::Str(text) = &receiver_value {
            if args.len() > 1 {
                return Err(format!(
                    "Un stringt solo admite un índice o un slice, pero se pasaron {}",
                    args.len()
                ));
            }
            if args.is_empty() {
                return Ok(Value::Str(text.clone()));
            }
            let chars: Vec<char> = text.chars().collect();
            let len = chars.len() as i64;
            return match &args[0] {
                IndexArg::Single(index_expr) => {
                    let value = self.eval_expr(index_expr)?;
                    let raw = value_to_int(&value, "el índice del texto")?;
                    let normalized = if raw < 0 {
                        raw.saturating_add(len)
                    } else {
                        raw
                    };
                    if normalized < 0 || normalized >= len {
                        return Err(format!(
                            "Índice {} fuera de rango para un stringt de {} carácter(es)",
                            raw, len
                        ));
                    }
                    Ok(Value::Str(chars[normalized as usize].to_string()))
                }
                IndexArg::Slice(start_expr, end_expr, step_expr) => {
                    let indices =
                        self.slice_indices_from_exprs(start_expr, end_expr, step_expr, len)?;
                    let result: String = indices.iter().map(|&i| chars[i]).collect();
                    check_text_limit("El slice de texto", &result)?;
                    Ok(Value::Str(result))
                }
            };
        }
        let (tensor, parent) = match &receiver_value {
            Value::Tensor(tensor) => (tensor.clone(), None),
            Value::Var(handle) => (
                handle.borrow().data.clone(),
                Some(Value::Var(handle.clone())),
            ),
            other => {
                return Err(format!(
                    "Solo se puede indexar un tensor, pero se obtuvo {}",
                    other.type_name()
                ))
            }
        };
        if args.len() > tensor.ndim() {
            return Err(format!(
                "Demasiados índices para la forma {}",
                format_shape(tensor.shape())
            ));
        }
        let mut selections: Vec<Selection> = Vec::with_capacity(args.len());
        for (dim, arg) in args.iter().enumerate() {
            let len = tensor.shape()[dim] as i64;
            match arg {
                IndexArg::Single(index_expr) => {
                    let value = self.eval_expr(index_expr)?;
                    let raw = value_to_int(&value, "el índice")?;
                    let normalized = if raw < 0 {
                        raw.saturating_add(len)
                    } else {
                        raw
                    };
                    if normalized < 0 || normalized >= len {
                        return Err(format!(
                            "Índice {} fuera de rango para la forma {} (el índice debe ser 0 <= i < {})",
                            raw,
                            format_shape(tensor.shape()),
                            len
                        ));
                    }
                    selections.push(Selection::Index(normalized as usize));
                }
                IndexArg::Slice(start_expr, end_expr, step_expr) => {
                    let start_opt = match start_expr {
                        Some(expr) => {
                            let value = self.eval_expr(expr)?;
                            Some(value_to_int(&value, "el inicio del slice")?)
                        }
                        None => None,
                    };
                    let end_opt = match end_expr {
                        Some(expr) => {
                            let value = self.eval_expr(expr)?;
                            Some(value_to_int(&value, "el fin del slice")?)
                        }
                        None => None,
                    };
                    let step = match step_expr {
                        Some(expr) => {
                            let value = self.eval_expr(expr)?;
                            value_to_int(&value, "el paso del slice")?
                        }
                        None => 1,
                    };
                    let indices = slice_indices(len, start_opt, end_opt, step)?;
                    selections.push(Selection::Slice {
                        start: indices.first().copied().unwrap_or(0),
                        len: indices.len(),
                        step,
                    });
                }
            }
        }
        let selected = tensor.select(&selections)?;
        match parent {
            Some(parent_value) => Ok(self.make_var(
                selected,
                VarOp::Index {
                    selections,
                    in_shape: tensor.shape().to_vec(),
                },
                vec![parent_value],
            )),
            None => Ok(Value::Tensor(selected)),
        }
    }

    fn eval_member(&mut self, receiver: Value, member: &str) -> Result<Value, String> {
        match receiver {
            Value::Library(path) => {
                // Acceso a miembro = recién acá se resuelve (carga) esa parte.
                let value = crate::libraries::resolve_member(&path, member)?;
                self.loaded.insert(format!("{}.{}", path, member));
                Ok(value)
            }
            Value::Model(fields) => {
                for (field_name, field_value) in &fields {
                    if field_name == member {
                        return Ok(field_value.clone());
                    }
                }
                // Sin campo con ese nombre: propiedades builtin del Model.
                match member {
                    "keys" => Ok(Value::List(
                        fields
                            .iter()
                            .map(|(k, _)| Value::Str(k.clone()))
                            .collect(),
                    )),
                    "values" => Ok(Value::List(
                        fields.iter().map(|(_, v)| v.clone()).collect(),
                    )),
                    "len" | "length" | "size" => Ok(Value::Number(fields.len() as i64)),
                    _ => Err(format!(
                        "El modelo no tiene el campo '{}' (se esperaba un campo del modelo)",
                        member
                    )),
                }
            }
            Value::Str(text) => match member {
                "len" | "length" | "size" => Ok(Value::Number(text.chars().count() as i64)),
                "vacia" | "empty" => Ok(Value::Bool(text.is_empty())),
                _ => Err(format!(
                    "'stringt' no tiene la propiedad '{}'. Propiedades: len, vacia. Métodos: mayusculas, minusculas, trim, split, contains, starts_with, ends_with, replace, repeat, to_number, chars, contar/count",
                    member
                )),
            },
            Value::List(items) => match member {
                "len" | "length" | "size" => Ok(Value::Number(items.len() as i64)),
                "vacia" | "empty" => Ok(Value::Bool(items.is_empty())),
                _ => Err(format!(
                    "'lista' no tiene la propiedad '{}'. Propiedades: len, vacia. Se puede indexar con [i] o [inicio:fin:paso]; métodos: agregar, concatenar, reverso, ordenar, contiene, indice, contar, unir, tomar, saltar, primero, ultimo",
                    member
                )),
            },
            Value::Tokenizer(id) => match member {
                "vocab_size" => crate::libraries::tokenizer_method(id, "vocab_size", &[]),
                "merges" => crate::libraries::tokenizer_method(id, "merges", &[]),
                "vocab" | "tokens" => crate::libraries::tokenizer_method(id, "tokens", &[]),
                _ => Err(format!(
                    "'tokenizer' no tiene la propiedad '{}'. Propiedades: vocab_size, merges, vocab. Métodos: train, train_file, encode, encode_strict, decode, decode_strict, token, tokens, token_count, id, contains, merge_rules, save",
                    member
                )),
            },
            Value::Format(id) => match member {
                "extension" => crate::libraries::format_method(id, "extension", &[]),
                "nombre" => crate::libraries::format_method(id, "nombre", &[]),
                _ => Err(format!(
                    "'formato' no tiene la propiedad '{}'. Propiedades: extension, nombre. Métodos: guardar, guardar_int8, cargar, es_valido",
                    member
                )),
            },
            Value::File(id) => crate::files::property(id, member),
            Value::Image(id) => crate::libraries::vision::property(id, member),
            Value::LiveVideo(id) => crate::libraries::vision::live_property(id, member),
            Value::Cronometro(id) => match member {
                "transcurrido" | "elapsed" | "tiempo" => {
                    crate::libraries::time::cronometro_method(id, member, &[])
                }
                _ => Err(format!(
                    "'cronometro' no tiene la propiedad '{}'. Propiedades: transcurrido. Métodos: transcurrido, reiniciar, vuelta, duracion_modelo",
                    member
                )),
            },
            Value::Var(handle) => {
                let data = handle.borrow().data.clone();
                match member {
                    "shape" => {
                        let shape_data: Vec<f64> =
                            data.shape().iter().map(|d| *d as f64).collect();
                        let len = shape_data.len();
                        Ok(Value::Tensor(Tensor::new(shape_data, vec![len])?))
                    }
                    "ndim" => Ok(Value::Number(data.ndim() as i64)),
                    "numel" => Ok(Value::Number(data.numel() as i64)),
                    "dtype" => Ok(Value::Str(data.dtype().name().to_string())),
                    "device" => Ok(Value::Str(data.device().name().to_string())),
                    "T" => Ok(self.make_var(
                        data.transpose(),
                        VarOp::Transpose,
                        vec![Value::Var(handle.clone())],
                    )),
                    "grad" => Ok(Value::Tensor(
                        handle
                            .borrow()
                            .grad
                            .clone()
                            .unwrap_or_else(|| Tensor::zeros(data.shape().to_vec())),
                    )),
                    _ => Err(format!(
                        "'tensor' variable no tiene la propiedad '{}'. Propiedades: shape, ndim, numel, dtype, device, T, grad. Métodos diferenciables: reshape, transpose, sum, mean, abs, sqrt, exp, log, relu, gelu, sigmoid, softmax, layernorm, clone, backward, zero_grad, to, cpu",
                        member
                    )),
                }
            }
            Value::Tensor(tensor) => match member {
                "shape" => {
                    let data: Vec<f64> =
                        tensor.shape().iter().map(|d| *d as f64).collect();
                    let len = data.len();
                    Ok(Value::Tensor(Tensor::new(data, vec![len])?))
                }
                "ndim" => Ok(Value::Number(tensor.ndim() as i64)),
                "numel" => Ok(Value::Number(tensor.numel() as i64)),
                "dtype" => Ok(Value::Str(tensor.dtype().name().to_string())),
                "device" => Ok(Value::Str(tensor.device().name().to_string())),
                "T" => Ok(Value::Tensor(tensor.transpose())),
                _ => Err(format!(
                    "'tensor' no tiene la propiedad '{}'. Propiedades: shape, ndim, numel, dtype, device, T. Métodos: reshape, transpose, sum, mean, min, max, abs, sqrt, clone, relu, sigmoid, softmax, to, cpu",
                    member
                )),
            },
            other => Err(format!(
                "{} no tiene miembros ('{}')",
                other.type_name(),
                member
            )),
        }
    }

    fn call_value(&mut self, callee: Value, args: &[Value]) -> Result<Value, String> {
        match callee {
            Value::NativeFn(id) => {
                self.loaded.insert(id.clone());
                if id == "data.dataloader" {
                    return self.make_dataloader(args);
                }
                if id.starts_with("optimizers.ema_") {
                    return self.ema_call(&id, args);
                }
                if matches!(
                    id.as_str(),
                    "optimizers.guardia"
                        | "optimizers.actualizar"
                        | "optimizers.parar"
                        | "optimizers.restaurar_mejor"
                ) {
                    return self.guardia_call(&id, args);
                }
                if id == "optimizers.dropout" {
                    return self.dropout_call(args);
                }
                if id == "optimizers.guardar_int8" || id == "optimizers.cargar_int8" {
                    let is_save = id == "optimizers.guardar_int8";
                    return save_params_int8(args, is_save);
                }
                if id == "transformer.layernorm_params" || id == "transformer.batchnorm_params" {
                    return self.transformer_var_call(&id, args);
                }
                if id.starts_with("transformer.") && args.iter().any(|a| matches!(a, Value::Var(_)))
                {
                    return self.transformer_var_call(&id, args);
                }
                crate::libraries::call(&id, args)
            }
            other => Err(format!(
                "{} no se puede llamar como función",
                other.type_name()
            )),
        }
    }

    /// Builtin global `open(ruta[, modo])`.
    fn eval_open(&mut self, args: &[Expr]) -> Result<Value, String> {
        if args.is_empty() || args.len() > 2 {
            return Err(format!(
                "open espera (ruta) o (ruta, modo), pero recibió {} argumento(s)",
                args.len()
            ));
        }
        let path = match self.eval_expr(&args[0])? {
            Value::Str(text) => text,
            other => {
                return Err(format!(
                    "open espera la ruta como stringt, pero se obtuvo {}",
                    other.type_name()
                ))
            }
        };
        let mode = if args.len() == 2 {
            match self.eval_expr(&args[1])? {
                Value::Str(text) => text,
                other => {
                    return Err(format!(
                    "open espera el modo como stringt (por ejemplo \"r\" o rb), pero se obtuvo {}",
                    other.type_name()
                ))
                }
            }
        } else {
            "r".to_string()
        };
        crate::files::open(&path, &mode)
    }

    /// Texto que muestra `write(...)`: si un argumento es un archivo
    /// abierto y legible, se muestra su contenido restante.
    fn write_parts(&mut self, args: &[Expr]) -> Result<String, String> {
        let mut parts = Vec::with_capacity(args.len());
        for arg in args {
            let value = self.eval_expr(arg)?;
            if let Value::File(id) = value {
                match crate::files::value_for_write(id)? {
                    Some(content) => parts.push(content.to_string()),
                    None => parts.push(Value::File(id).to_string()),
                }
            } else {
                parts.push(value.to_string());
            }
        }
        Ok(parts.join(" "))
    }

    fn eval_input(&mut self, args: &[Expr]) -> Result<Value, String> {
        if args.len() > 1 {
            return Err(format!(
                "input espera como máximo 1 argumento, pero recibió {}",
                args.len()
            ));
        }

        if args.len() == 1 {
            let prompt = self.eval_expr(&args[0])?;
            match prompt {
                Value::Str(text) => {
                    print!("{}", text);
                }
                other => {
                    return Err(format!(
                        "input espera un argumento de tipo stringt, pero se obtuvo {}",
                        other.type_name()
                    ))
                }
            }
            if let Err(e) = io::stdout().flush() {
                return Err(format!("Error al mostrar el mensaje de entrada: {}", e));
            }
        }

        let stdin = io::stdin();
        let mut handle = stdin.lock();
        let mut line = String::new();
        match handle.read_line(&mut line) {
            Ok(_) => {
                if line.ends_with("\r\n") {
                    let new_len = line.len() - 2;
                    line.truncate(new_len);
                } else if line.ends_with('\n') || line.ends_with('\r') {
                    let new_len = line.len() - 1;
                    line.truncate(new_len);
                }
                Ok(Value::Str(line))
            }
            Err(e) => Err(format!("Error al leer la entrada: {}", e)),
        }
    }
}

fn value_to_int(value: &Value, what: &str) -> Result<i64, String> {
    match value {
        Value::Number(n) => Ok(*n),
        Value::Decimal(d) => {
            if d.is_finite() && d.fract() == 0.0 && *d >= i64::MIN as f64 && *d <= i64::MAX as f64 {
                Ok(*d as i64)
            } else {
                Err(format!(
                    "{} debe ser un número entero, pero se obtuvo {}",
                    what, value
                ))
            }
        }
        other => Err(format!(
            "{} debe ser un número entero, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

/// Índices de un slice estilo Python sobre una dimensión de largo `len`.
/// Con `step > 0` el recorrido va de `start` (def. 0) a `end` (def. len)
/// sin incluir el final; con `step < 0` baja desde `start` (def. len-1)
/// hasta `end` (def. "antes del primero") sin incluirlo. Los límites
/// negativos cuentan desde el final y todo se clampea, como hasta ahora.
fn slice_indices(
    len: i64,
    start: Option<i64>,
    end: Option<i64>,
    step: i64,
) -> Result<Vec<usize>, String> {
    if step == 0 {
        return Err("El paso del slice no puede ser 0".to_string());
    }
    let mut indices = Vec::new();
    if step > 0 {
        let from = start.map_or(0, |v| normalize_slice_bound(v, len) as i64);
        let to = end.map_or(len, |v| normalize_slice_bound(v, len) as i64);
        let mut at = from;
        while at < to {
            indices.push(at as usize);
            at = match at.checked_add(step) {
                Some(next) => next,
                None => break,
            };
        }
    } else {
        // Para pasos negativos el rango válido es [-1, len-1], donde
        // -1 significa "antes del primer elemento".
        let bound = |value: i64| -> i64 {
            if value < 0 {
                let shifted = len.saturating_add(value);
                if shifted < 0 {
                    -1
                } else {
                    shifted
                }
            } else if value >= len {
                len - 1
            } else {
                value
            }
        };
        let from = start.map_or(len - 1, bound);
        let to = end.map_or(-1, bound);
        let mut at = from;
        while at > to {
            indices.push(at as usize);
            at = match at.checked_add(step) {
                Some(next) => next,
                None => break,
            };
        }
    }
    Ok(indices)
}

fn normalize_slice_bound(value: i64, len: i64) -> usize {
    if value < 0 {
        len.saturating_add(value).max(0) as usize
    } else if value > len {
        len as usize
    } else {
        value as usize
    }
}

fn to_tensor(value: &Value) -> Result<Tensor, String> {
    match value {
        Value::Tensor(tensor) => Ok(tensor.clone()),
        Value::Number(n) => Ok(Tensor::scalar(*n as f64)),
        Value::Decimal(d) => Ok(Tensor::scalar(*d)),
        other => Err(format!(
            "Se esperaba un tensor o un número, pero se obtuvo {}",
            other.type_name()
        )),
    }
}

fn tensor_binary_op(op: &BinOp, left: &Value, right: &Value) -> Result<Value, String> {
    match op {
        BinOp::MatMul => match (left, right) {
            (Value::Tensor(a), Value::Tensor(b)) => Ok(Value::Tensor(a.matmul(b)?)),
            _ => Err(format!(
                "El operador '@' requiere dos tensores, pero se obtuvo {} y {}",
                left.type_name(),
                right.type_name()
            )),
        },
        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Pow => {
            let elem_op = match op {
                BinOp::Add => ElemOp::Add,
                BinOp::Sub => ElemOp::Sub,
                BinOp::Mul => ElemOp::Mul,
                BinOp::Div => ElemOp::Div,
                _ => ElemOp::Pow,
            };
            let a = to_tensor(left)?;
            let b = to_tensor(right)?;
            Ok(Value::Tensor(a.elementwise(&b, elem_op)?))
        }
        _ => Err(format!(
            "El operador '{}' no se puede usar con tensores",
            op_symbol(op)
        )),
    }
}

fn shape_spec_from_values(values: &[Value], func: &str) -> Result<Vec<i64>, String> {
    let expected = || {
        format!(
            "{}: se esperaba una forma como {}(2, 3) o {}([2, 3])",
            func, func, func
        )
    };
    if values.is_empty() {
        return Err(expected());
    }
    if values.len() == 1 {
        return match &values[0] {
            Value::Tensor(tensor) => {
                if tensor.ndim() != 1 {
                    return Err(format!("{}: la forma debe ser 1D, como [2, 3]", func));
                }
                let mut dims = Vec::with_capacity(tensor.data().len());
                for element in tensor.data() {
                    dims.push(value_to_int(&Value::Decimal(*element), "la forma")?);
                }
                Ok(dims)
            }
            Value::Number(_) | Value::Decimal(_) => Ok(vec![value_to_int(&values[0], "la forma")?]),
            _ => Err(expected()),
        };
    }
    let mut dims = Vec::with_capacity(values.len());
    for value in values {
        dims.push(value_to_int(value, "la forma")?);
    }
    Ok(dims)
}

fn shape_from_values(values: &[Value], func: &str) -> Result<Vec<usize>, String> {
    let spec = shape_spec_from_values(values, func)?;
    let mut dims = Vec::with_capacity(spec.len());
    for dim in spec {
        if dim < 0 {
            return Err(format!(
                "{}: las dimensiones no pueden ser negativas ({})",
                func, dim
            ));
        }
        dims.push(dim as usize);
    }
    check_shape_limit(func, &dims)?;
    Ok(dims)
}

fn collect_ids(value: &Value, what: &str) -> Result<Vec<usize>, String> {
    match value {
        Value::Tensor(tensor) if tensor.ndim() == 1 => {
            let mut ids = Vec::with_capacity(tensor.numel());
            for element in tensor.data() {
                if element.fract() != 0.0 || *element < 0.0 {
                    return Err(format!("{}: id inválido {}", what, element));
                }
                ids.push(*element as usize);
            }
            Ok(ids)
        }
        Value::List(items) => {
            let mut ids = Vec::with_capacity(items.len());
            for item in items {
                let id = value_to_int(item, what)?;
                if id < 0 {
                    return Err(format!("{}: id negativo {}", what, id));
                }
                ids.push(id as usize);
            }
            Ok(ids)
        }
        _ => Err(format!(
            "{} espera un tensor 1D de ids o una lista de números, pero se obtuvo {}",
            what,
            value.type_name()
        )),
    }
}

/// `optimizers.guardar_int8` / `cargar_int8` sobre valores ya
/// evaluados: 1 byte por peso + escala por tensor (formato `.tli`).
fn save_params_int8(args: &[Value], is_save: bool) -> Result<Value, String> {
    let name = if is_save {
        "guardar_int8"
    } else {
        "cargar_int8"
    };
    if args.len() != 2 {
        return Err(format!("{} espera (ruta, [params])", name));
    }
    let path = match &args[0] {
        Value::Str(text) => text.clone(),
        other => {
            return Err(format!(
                "{} espera la ruta como stringt, pero se obtuvo {}",
                name,
                other.type_name()
            ));
        }
    };
    save_params_int8_values(&path, &args[1], is_save)
}

fn save_params_int8_values(
    path: &str,
    params_value: &Value,
    is_save: bool,
) -> Result<Value, String> {
    let name = if is_save {
        "guardar_int8"
    } else {
        "cargar_int8"
    };
    let mut handles: Vec<VarHandle> = Vec::new();
    collect_var_handles(params_value, &mut handles);
    if handles.is_empty() {
        return Err(format!(
            "{} espera una variable var(...) o una lista de variables",
            name
        ));
    }
    if is_save {
        let tensors: Vec<Tensor> = handles.iter().map(|h| h.borrow().data.clone()).collect();
        let bytes = crate::libraries::optimizers::encode_int8_file(&tensors)
            .map_err(|e| format!("{}: {}", name, e))?;
        std::fs::write(path, bytes)
            .map_err(|e| format!("No se pudieron guardar los parámetros en '{}': {}", path, e))?;
        // Igual que `save_params`: al guardar los pesos se queman los
        // frames entregados por los streams `live.on` abiertos.
        let _ = crate::libraries::vision::burn_all_live_frames();
    } else {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("No se pudieron leer los parámetros de '{}': {}", path, e))?;
        let tensors = crate::libraries::optimizers::decode_int8_file(&bytes)
            .map_err(|e| format!("{}: {}", name, e))?;
        if tensors.len() != handles.len() {
            return Err(format!(
                "{}: el archivo tiene {} tensors pero se pasaron {} variables",
                name,
                tensors.len(),
                handles.len()
            ));
        }
        for (tensor, handle) in tensors.into_iter().zip(handles.iter()) {
            if tensor.shape() != handle.borrow().data.shape() {
                return Err(format!(
                    "{}: forma {} no coincide con la variable {}",
                    name,
                    format_shape(tensor.shape()),
                    format_shape(handle.borrow().data.shape())
                ));
            }
            handle.borrow_mut().data = tensor;
        }
    }
    Ok(Value::Bool(true))
}

/// Categoría de un error de runtime para los brazos `error` de
/// `trial`: clasificación por el texto del mensaje (el lenguaje no
/// tiene tipos de excepción; este mapa acota las familias obvias).
/// Devuelve la categoría fina (ZeroFault, ShapeMismatch, FileMissing…)
/// cuando el mensaje la delata; el resto cae en las genéricas
/// históricas. `error_group` mapea cada fina a su genérica, así un
/// brazo `error value` sigue atrapando un ZeroFault.
fn classify_error(msg: &str) -> &'static str {
    let m = msg.to_lowercase();
    if m.contains("librería no encontrada") {
        return "ModuleMissing";
    }
    if m.contains("la librería") {
        return "ImportFailure";
    }
    if m.starts_with("export") || m.contains("export '") || m.contains("export:") {
        return "export";
    }
    if m.contains("checksum") {
        return "WeightCorruption";
    }
    if m.contains("magic inválida")
        || m.contains("versión de formato")
        || m.contains("dtype desconocido")
    {
        return "FormatMismatch";
    }
    if m.contains("permission denied")
        || m.contains("acceso denegado")
        || m.contains("access is denied")
    {
        return "PermissionDenied";
    }
    if m.contains("cannot access the file") || m.contains("está siendo usado") {
        return "FileLocked";
    }
    if m.contains("no such file")
        || m.contains("no puede encontrar el archivo")
        || m.contains("cannot find the file")
    {
        return "FileMissing";
    }
    if m.contains("tiempo de compilación") {
        return "CompileFault";
    }
    if m.contains("error de sintaxis") {
        return "BrokenSyntax";
    }
    if m.starts_with("assembly") {
        return "AssemblyFault";
    }
    if m.contains("superó el tiempo") || m.contains("tiempo límite") {
        return "ExecutionTimeout";
    }
    if m.contains("recursión") || m.contains("profundidad máxima") {
        return "DeepRecursion";
    }
    if m.contains("desbordamiento") {
        return "OverflowFault";
    }
    if m.contains("división por cero")
        || m.contains("módulo por cero")
        || m.contains("modulo por cero")
    {
        return "ZeroFault";
    }
    if m.contains("dispositivo no disponible") || m.contains("sin gpu") || m.contains("no hay gpu")
    {
        return "DeviceLost";
    }
    if m.contains("dispositivo") {
        return "DeviceMismatch";
    }
    if m.contains("dtype") {
        return "DTypeCollision";
    }
    if m.contains("dimensiones internas no coinciden")
        || m.contains("no coinciden con la forma")
        || m.contains("dimensiones incompatibles")
    {
        return "ShapeMismatch";
    }
    if m.contains("optimizador inválido") {
        return "OptimizerFailure";
    }
    if m.contains("csv") {
        return "DatasetCorruption";
    }
    if m.contains("batch") {
        return "BatchMismatch";
    }
    if m.contains("gradiente") {
        if m.contains("no hay") || m.contains("sin gradiente") || m.contains("inexistente") {
            return "GradientMissing";
        }
        return "GradientCollapse";
    }
    if m.contains("no definida")
        || m.contains("no se definió")
        || m.contains("no existe una imagen")
        || m.contains("no existe un")
    {
        return "LostName";
    }
    if m.contains("no tiene el campo") {
        return "MissingKey";
    }
    if m.contains("no tiene el método")
        || m.contains("no tiene la propiedad")
        || m.contains("no tiene miembros")
    {
        return "attribution";
    }
    if m.contains("índice") || m.contains("indice") || m.contains("fuera de rango para") {
        return "BadIndex";
    }
    if m.contains("tipo incorrecto")
        || m.contains("pero se obtuvo")
        || m.contains("debe ser un ")
        || m.contains("espera")
    {
        return "WrongType";
    }
    "BadValue"
}

/// Grupo genérico de una categoría fina (para que `error value`
/// atrape un ZeroFault, `error name` un LostName, etc.).
fn error_group(category: &str) -> &'static str {
    match category {
        "ZeroFault" | "OverflowFault" | "UnderflowFault" | "BadValue" => "value",
        "WrongType" | "TypeCollision" | "DTypeCollision" => "nametype",
        "LostName" | "GhostVariable" | "UnknownSymbol" | "UnboundSymbol" => "name",
        "BadIndex" => "indexerror",
        "MissingKey" => "attribution",
        "ModuleMissing" | "ImportFailure" => "collect",
        other => match other {
            "value" => "value",
            "nametype" => "nametype",
            "name" => "name",
            "indexerror" => "indexerror",
            "attribution" => "attribution",
            "collect" => "collect",
            "export" => "export",
            "all" => "all",
            _ => "",
        },
    }
}

fn opt_kind_name(kind: OptKind) -> &'static str {
    match kind {
        OptKind::Adam => "adam",
        OptKind::Rmsprop => "rmsprop",
        OptKind::Sgd => "sgd",
        OptKind::Lion => "lion",
    }
}

/// Guarda el estado interno del optimizador (momentos y contadores)
/// para poder reanudar un entrenamiento después (`cargar_estado`).
fn save_optimizer_state(state: &AdamState, path: &str) -> Result<Value, String> {
    let mut out = format!(
        "optimizers-state-v1 {} {} {} {} {} {} {} {} {}\n",
        opt_kind_name(state.kind),
        state.lr,
        state.weight_decay,
        state.beta1,
        state.beta2,
        state.epsilon,
        state.alpha,
        state.momentum,
        state.t
    );
    for (prefix, tensors) in [("m", &state.m), ("v", &state.v), ("u", &state.velocity)] {
        for tensor in tensors {
            out.push_str(prefix);
            out.push(' ');
            out.push_str(&crate::libraries::notebooks::tensor_to_json(tensor));
            out.push('\n');
        }
    }
    std::fs::write(path, out)
        .map_err(|e| format!("guardar_estado: no se pudo escribir '{}': {}", path, e))?;
    Ok(Value::Bool(true))
}

fn load_optimizer_state(state: &mut AdamState, path: &str) -> Result<Value, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cargar_estado: no se pudo leer '{}': {}", path, e))?;
    let mut lines = text.lines();
    let first = lines.next().unwrap_or_default();
    let head: Vec<&str> = first.split_whitespace().collect();
    if head.len() != 10 || head[0] != "optimizers-state-v1" {
        return Err("cargar_estado: formato de estado no reconocido".to_string());
    }
    if head[1] != opt_kind_name(state.kind) {
        return Err(format!(
            "cargar_estado: el archivo es de '{}' y este optimizador es '{}'",
            head[1],
            opt_kind_name(state.kind)
        ));
    }
    let parse_f64 = |s: &str| -> Result<f64, String> {
        s.parse::<f64>()
            .map_err(|_| format!("cargar_estado: número inválido '{}'", s))
    };
    let lr = parse_f64(head[2])?;
    let weight_decay = parse_f64(head[3])?;
    let beta1 = parse_f64(head[4])?;
    let beta2 = parse_f64(head[5])?;
    let epsilon = parse_f64(head[6])?;
    let alpha = parse_f64(head[7])?;
    let momentum = parse_f64(head[8])?;
    let t: i64 = head[9]
        .parse()
        .map_err(|_| format!("cargar_estado: paso inválido '{}'", head[9]))?;
    let mut parsed: Vec<(char, Tensor)> = Vec::new();
    for line in lines {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut chars = line.chars();
        let prefix = chars.next().unwrap_or_default();
        let payload: Vec<char> = chars.skip(1).collect();
        let mut pos = 0;
        let value = crate::libraries::notebooks::parse_json_value(&payload, &mut pos)
            .ok_or_else(|| "cargar_estado: tensor corrupto en el archivo de estado".to_string())?;
        let tensor = crate::libraries::notebooks::json_val_to_tensor(&value)?;
        parsed.push((prefix, tensor));
    }
    let take_tensors = |parsed: &mut Vec<(char, Tensor)>, prefix: char| -> Vec<Tensor> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < parsed.len() {
            if parsed[i].0 == prefix {
                out.push(parsed.remove(i).1);
            } else {
                i += 1;
            }
        }
        out
    };
    let m = take_tensors(&mut parsed, 'm');
    let v = take_tensors(&mut parsed, 'v');
    let velocity = take_tensors(&mut parsed, 'u');
    let n = state.params.len();
    if m.len() != n || v.len() != n || velocity.len() != n || !parsed.is_empty() {
        return Err("cargar_estado: el archivo no coincide con los parámetros".to_string());
    }
    for (i, tensor) in m.iter().chain(v.iter()).chain(velocity.iter()).enumerate() {
        let shape = state.params[i % n].borrow().data.shape().to_vec();
        if tensor.shape() != shape.as_slice() {
            return Err(format!(
                "cargar_estado: forma {} no coincide con el parámetro {}",
                format_shape(tensor.shape()),
                i % n
            ));
        }
    }
    state.lr = lr;
    state.weight_decay = weight_decay;
    state.beta1 = beta1;
    state.beta2 = beta2;
    state.epsilon = epsilon;
    state.alpha = alpha;
    state.momentum = momentum;
    state.m = m;
    state.v = v;
    state.velocity = velocity;
    state.t = t;
    Ok(Value::Bool(true))
}

fn collect_var_handles(value: &Value, out: &mut Vec<VarHandle>) {
    match value {
        Value::Var(handle) => out.push(handle.clone()),
        Value::List(items) => {
            for item in items {
                collect_var_handles(item, out);
            }
        }
        _ => {}
    }
}

/// Igual que `collect_var_handles`, pero sin repetir una misma variable
/// (útil para contar parámetros y medir la norma de gradientes).
fn collect_unique_var_handles(value: &Value, out: &mut Vec<VarHandle>) {
    fn walk(value: &Value, seen: &mut HashSet<u64>, out: &mut Vec<VarHandle>) {
        match value {
            Value::Var(handle) => {
                let id = handle.borrow().id;
                if seen.insert(id) {
                    out.push(handle.clone());
                }
            }
            Value::List(items) => {
                for item in items {
                    walk(item, seen, out);
                }
            }
            _ => {}
        }
    }
    walk(value, &mut HashSet::new(), out);
}

fn tensor_builtin(name: &str, args: &[Value]) -> Result<Value, String> {
    match name {
        "tensor" => {
            if args.is_empty() || args.len() > 2 {
                return Err(format!(
                    "tensor espera 1 o 2 argumentos (valor[, f32|f64|\"cuda\"|\"cpu\"]), pero recibió {}",
                    args.len()
                ));
            }
            let tensor = to_tensor(&args[0])?;
            if args.len() == 2 {
                let (dtype, device) = parse_to_target(&args[1], tensor.dtype(), tensor.device())?;
                check_cuda_target(device)?;
                return Ok(Value::Tensor(tensor.to_dtype_device(dtype, device)));
            }
            Ok(Value::Tensor(tensor))
        }
        "zeros" => Ok(Value::Tensor(Tensor::zeros(shape_from_values(args, name)?))),
        "ones" => Ok(Value::Tensor(Tensor::ones(shape_from_values(args, name)?))),
        "rand" => Ok(Value::Tensor(Tensor::rand(shape_from_values(args, name)?))),
        "randn" => Ok(Value::Tensor(Tensor::randn(shape_from_values(args, name)?))),
        "eye" => {
            if args.len() != 1 {
                return Err(format!(
                    "eye espera 1 argumento (el tamaño), pero recibió {}",
                    args.len()
                ));
            }
            let n = value_to_int(&args[0], "el tamaño de eye")?;
            if n < 0 {
                return Err("eye: el tamaño no puede ser negativo".to_string());
            }
            let n = n as usize;
            check_shape_limit("eye", &[n, n])?;
            Ok(Value::Tensor(Tensor::eye(n)))
        }
        "arange" => {
            let (start, end, step) = match args.len() {
                1 => (Some(0.0), to_decimal(&args[0]), Some(1.0)),
                2 => (to_decimal(&args[0]), to_decimal(&args[1]), Some(1.0)),
                3 => (
                    to_decimal(&args[0]),
                    to_decimal(&args[1]),
                    to_decimal(&args[2]),
                ),
                _ => {
                    return Err(
                        "arange espera 1 a 3 argumentos: arange(fin), arange(inicio, fin) o arange(inicio, fin, paso)"
                            .to_string(),
                    )
                }
            };
            let (start, end, step) = match (start, end, step) {
                (Some(a), Some(b), Some(c)) => (a, b, c),
                _ => return Err("arange requiere argumentos numéricos".to_string()),
            };
            Ok(Value::Tensor(Tensor::arange(start, end, step)?))
        }
        _ => Err(format!(
            "Función no definida: '{}' (se esperaba que existiera)",
            name
        )),
    }
}

fn check_no_args(method: &str, args: &[Value]) -> Result<(), String> {
    if args.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "'{}' espera 0 argumentos, pero recibió {}",
            method,
            args.len()
        ))
    }
}

fn check_arity(method: &str, args: &[Value], expected: usize) -> Result<(), String> {
    if args.len() == expected {
        Ok(())
    } else {
        Err(format!(
            "'{}' espera {} argumento(s), pero recibió {}",
            method,
            expected,
            args.len()
        ))
    }
}

fn string_arg(value: &Value, method: &str, what: &str) -> Result<String, String> {
    match value {
        Value::Str(text) => Ok(text.clone()),
        other => Err(format!(
            "{}: '{}' debe ser stringt, pero se obtuvo {}",
            method,
            what,
            other.type_name()
        )),
    }
}

/// Límite de texto resultante (en caracteres). El chequeo rápido por bytes
/// evita contar caracteres en cada concatenación chica.
fn check_text_limit(what: &str, text: &str) -> Result<(), String> {
    if text.len() > MAX_STRING_CHARS && text.chars().count() > MAX_STRING_CHARS {
        Err(format!(
            "{}: el texto resultante es demasiado grande (máximo {} caracteres)",
            what, MAX_STRING_CHARS
        ))
    } else {
        Ok(())
    }
}

/// Mide una lista raíz (profundidad 1) de forma iterativa: total de
/// elementos (incluidos los de sublistas) y profundidad máxima.
fn measure_list(items: &[Value]) -> (usize, usize) {
    let mut total = items.len();
    let mut max_depth = 1usize;
    let mut stack: Vec<(&[Value], usize)> = Vec::new();
    for item in items {
        if let Value::List(nested) = item {
            stack.push((nested.as_slice(), 2));
        }
    }
    while let Some((nested, depth)) = stack.pop() {
        total = total.saturating_add(nested.len());
        if depth > max_depth {
            max_depth = depth;
        }
        for item in nested {
            if let Value::List(deeper) = item {
                stack.push((deeper.as_slice(), depth + 1));
            }
        }
    }
    (total, max_depth)
}

fn check_list_limits(what: &str, total: usize, depth: usize) -> Result<(), String> {
    if total > MAX_LIST_ITEMS {
        return Err(format!(
            "{}: la lista resultante es demasiado grande ({} elementos en total, máximo {})",
            what, total, MAX_LIST_ITEMS
        ));
    }
    if depth > MAX_LIST_DEPTH {
        return Err(format!(
            "{}: la lista está anidada demasiado profundo ({} niveles, máximo {})",
            what, depth, MAX_LIST_DEPTH
        ));
    }
    Ok(())
}

fn check_list_shape(what: &str, items: &[Value]) -> Result<(), String> {
    let (total, depth) = measure_list(items);
    check_list_limits(what, total, depth)
}

/// Métodos integrados de `stringt`. No hace falta `collect`.
fn string_method(text: &str, name: &str, args: &[Value]) -> Result<Value, String> {
    match name {
        "len" | "length" | "size" => {
            check_no_args(name, args)?;
            Ok(Value::Number(text.chars().count() as i64))
        }
        "vacia" | "empty" => {
            check_no_args(name, args)?;
            Ok(Value::Bool(text.is_empty()))
        }
        "mayusculas" | "upper" => {
            check_no_args(name, args)?;
            let result = text.to_uppercase();
            check_text_limit(name, &result)?;
            Ok(Value::Str(result))
        }
        "minusculas" | "lower" => {
            check_no_args(name, args)?;
            let result = text.to_lowercase();
            check_text_limit(name, &result)?;
            Ok(Value::Str(result))
        }
        "sin_espacios" | "trim" => {
            check_no_args(name, args)?;
            Ok(Value::Str(text.trim().to_string()))
        }
        "recortar_inicio" | "trim_start" => {
            check_no_args(name, args)?;
            Ok(Value::Str(text.trim_start().to_string()))
        }
        "recortar_fin" | "trim_end" => {
            check_no_args(name, args)?;
            Ok(Value::Str(text.trim_end().to_string()))
        }
        "lineas" | "lines" => {
            check_no_args(name, args)?;
            let mut lines: Vec<Value> = Vec::new();
            for line in text.lines() {
                if lines.len() >= MAX_LIST_ITEMS {
                    return Err(format!(
                        "{}: la lista resultante es demasiado grande (máximo {} elementos)",
                        name, MAX_LIST_ITEMS
                    ));
                }
                lines.push(Value::Str(line.to_string()));
            }
            Ok(Value::List(lines))
        }
        "indice" | "index_of" => {
            check_arity(name, args, 1)?;
            let needle = string_arg(&args[0], name, "el texto buscado")?;
            let index = match text.find(&needle) {
                Some(byte_index) => text[..byte_index].chars().count() as i64,
                None => -1,
            };
            Ok(Value::Number(index))
        }
        "contar" | "count" => {
            check_arity(name, args, 1)?;
            let needle = string_arg(&args[0], name, "el texto a contar")?;
            if needle.is_empty() {
                return Err(format!("{}: el texto a contar no puede ser vacío", name));
            }
            // Ocurrencias sin solapar, como `str.count` de Python:
            // "aaa".count("aa") == 1.
            Ok(Value::Number(text.matches(needle.as_str()).count() as i64))
        }
        "dividir" | "split" => {
            check_arity(name, args, 1)?;
            let separator = string_arg(&args[0], name, "el separador")?;
            if separator.is_empty() {
                return Err(format!(
                    "{}: el separador no puede ser vacío (usá 'a_lista' para separar en caracteres)",
                    name
                ));
            }
            let mut parts: Vec<Value> = Vec::new();
            for part in text.split(separator.as_str()) {
                if parts.len() >= MAX_LIST_ITEMS {
                    return Err(format!(
                        "{}: la lista resultante es demasiado grande (máximo {} elementos)",
                        name, MAX_LIST_ITEMS
                    ));
                }
                parts.push(Value::Str(part.to_string()));
            }
            Ok(Value::List(parts))
        }
        "contiene" | "contains" => {
            check_arity(name, args, 1)?;
            let needle = string_arg(&args[0], name, "el texto buscado")?;
            Ok(Value::Bool(text.contains(&needle)))
        }
        "empieza_con" | "starts_with" => {
            check_arity(name, args, 1)?;
            let prefix = string_arg(&args[0], name, "el prefijo")?;
            Ok(Value::Bool(text.starts_with(&prefix)))
        }
        "termina_con" | "ends_with" => {
            check_arity(name, args, 1)?;
            let suffix = string_arg(&args[0], name, "el sufijo")?;
            Ok(Value::Bool(text.ends_with(&suffix)))
        }
        "reemplazar" | "replace" => {
            check_arity(name, args, 2)?;
            let from = string_arg(&args[0], name, "el texto a reemplazar")?;
            let to = string_arg(&args[1], name, "el reemplazo")?;
            // Calcular el tamaño resultante antes de asignar: un `replace`
            // que multiplica mucho el texto no debe intentar reservar
            // memoria gigante antes de dar el error.
            let text_chars = text.chars().count() as i128;
            let from_chars = from.chars().count() as i128;
            let to_chars = to.chars().count() as i128;
            let occurrences: i128 = if from.is_empty() {
                text_chars + 1
            } else {
                text.matches(from.as_str()).count() as i128
            };
            let resulting_chars =
                text_chars + occurrences.saturating_mul(to_chars - from_chars);
            if resulting_chars > MAX_STRING_CHARS as i128 {
                return Err(format!(
                    "{}: el texto resultante es demasiado grande (máximo {} caracteres)",
                    name, MAX_STRING_CHARS
                ));
            }
            let result = text.replace(&from, &to);
            check_text_limit(name, &result)?;
            Ok(Value::Str(result))
        }
        "repetir" | "repeat" => {
            check_arity(name, args, 1)?;
            let times = value_to_int(&args[0], "la cantidad de repeticiones")?;
            if times < 0 {
                return Err(format!("{}: la cantidad no puede ser negativa", name));
            }
            let total = text
                .chars()
                .count()
                .checked_mul(times as usize)
                .ok_or_else(|| format!("{}: el texto resultante es demasiado grande", name))?;
            if total > MAX_STRING_CHARS {
                return Err(format!(
                    "{}: el texto resultante es demasiado grande (máximo {} caracteres)",
                    name, MAX_STRING_CHARS
                ));
            }
            Ok(Value::Str(text.repeat(times as usize)))
        }
        "a_numero" | "to_number" => {
            check_no_args(name, args)?;
            let trimmed = text.trim();
            if let Ok(integer) = trimmed.parse::<i64>() {
                return Ok(Value::Number(integer));
            }
            match trimmed.parse::<f64>() {
                Ok(decimal) if decimal.is_finite() => Ok(Value::Decimal(decimal)),
                _ => Err(format!(
                    "{}: '{}' no es un número válido",
                    name, text
                )),
            }
        }
        "a_lista" | "chars" => {
            check_no_args(name, args)?;
            // Un texto más largo que el límite de listas se corta antes de
            // construir millones de valores.
            if text.chars().take(MAX_LIST_ITEMS + 1).count() > MAX_LIST_ITEMS {
                return Err(format!(
                    "{}: la lista resultante es demasiado grande (máximo {} elementos)",
                    name, MAX_LIST_ITEMS
                ));
            }
            Ok(Value::List(
                text.chars()
                    .map(|c| Value::Str(c.to_string()))
                    .collect(),
            ))
        }
        _ => Err(format!(
            "'stringt' no tiene el método '{}'. Métodos: len, vacia, mayusculas/upper, minusculas/lower, sin_espacios/trim, recortar_inicio/trim_start, recortar_fin/trim_end, lineas/lines, indice/index_of, contar/count, dividir/split, contiene/contains, empieza_con/starts_with, termina_con/ends_with, reemplazar/replace, repetir/repeat, a_numero/to_number, a_lista/chars",
            name
        )),
    }
}

/// Métodos integrados de `lista`. Devuelven listas nuevas (no mutan).
fn list_method(items: &[Value], name: &str, args: &[Value]) -> Result<Value, String> {
    match name {
        "agregar" | "push" => {
            check_arity(name, args, 1)?;
            // Validar tamaño/profundidad antes de clonar la lista: evita
            // bombas como `xs = xs.push(xs)`.
            let (base_total, base_depth) = measure_list(items);
            let (extra_total, extra_depth) = match &args[0] {
                Value::List(nested) => {
                    let (total, depth) = measure_list(nested);
                    (total.saturating_add(1), depth.saturating_add(1))
                }
                _ => (1, 1),
            };
            check_list_limits(
                name,
                base_total.saturating_add(extra_total),
                base_depth.max(extra_depth),
            )?;
            let mut result = Vec::with_capacity(items.len() + 1);
            result.extend(items.iter().cloned());
            result.push(args[0].clone());
            Ok(Value::List(result))
        }
        "insertar" | "insert" => {
            check_arity(name, args, 2)?;
            let raw_index = value_to_int(&args[0], "el índice")?;
            if raw_index < 0 || raw_index as usize > items.len() {
                return Err(format!(
                    "{}: índice {} fuera de rango (la lista tiene {} elementos; se admite 0..={})",
                    name,
                    raw_index,
                    items.len(),
                    items.len()
                ));
            }
            let index = raw_index as usize;
            let (base_total, base_depth) = measure_list(items);
            let (extra_total, extra_depth) = match &args[1] {
                Value::List(nested) => {
                    let (total, depth) = measure_list(nested);
                    (total.saturating_add(1), depth.saturating_add(1))
                }
                _ => (1, 1),
            };
            check_list_limits(
                name,
                base_total.saturating_add(extra_total),
                base_depth.max(extra_depth),
            )?;
            let mut result = Vec::with_capacity(items.len() + 1);
            result.extend_from_slice(&items[..index]);
            result.push(args[1].clone());
            result.extend_from_slice(&items[index..]);
            Ok(Value::List(result))
        }
        "quitar" | "remove" => {
            check_arity(name, args, 1)?;
            check_list_shape(name, items)?;
            if items.is_empty() {
                return Err(format!("{}: no se puede quitar de una lista vacía", name));
            }
            let raw_index = value_to_int(&args[0], "el índice")?;
            let normalized = if raw_index < 0 {
                raw_index + items.len() as i64
            } else {
                raw_index
            };
            if normalized < 0 || normalized as usize >= items.len() {
                return Err(format!(
                    "{}: índice {} fuera de rango (la lista tiene {} elementos)",
                    name,
                    raw_index,
                    items.len()
                ));
            }
            let index = normalized as usize;
            let mut result = Vec::with_capacity(items.len() - 1);
            result.extend_from_slice(&items[..index]);
            result.extend_from_slice(&items[index + 1..]);
            Ok(Value::List(result))
        }
        "aplanar" | "flatten" => {
            check_no_args(name, args)?;
            // Aplana un solo nivel: las sublistas aportan sus elementos y los
            // valores sueltos se conservan tal cual.
            let mut total: usize = 0;
            let mut max_depth: usize = 1;
            for item in items {
                match item {
                    Value::List(nested) => {
                        let (nested_total, nested_depth) = measure_list(nested);
                        total = total.saturating_add(nested_total);
                        max_depth = max_depth.max(nested_depth);
                    }
                    _ => total = total.saturating_add(1),
                }
            }
            check_list_limits(name, total, max_depth)?;
            let mut result = Vec::with_capacity(total.min(MAX_LIST_ITEMS));
            for item in items {
                match item {
                    Value::List(nested) => result.extend(nested.iter().cloned()),
                    other => result.push(other.clone()),
                }
            }
            Ok(Value::List(result))
        }
        "concatenar" | "concat" => {
            check_arity(name, args, 1)?;
            match &args[0] {
                Value::List(other) => {
                    let (base_total, base_depth) = measure_list(items);
                    let (other_total, other_depth) = measure_list(other);
                    check_list_limits(
                        name,
                        base_total.saturating_add(other_total),
                        base_depth.max(other_depth),
                    )?;
                    let mut result = Vec::with_capacity(items.len() + other.len());
                    result.extend(items.iter().cloned());
                    result.extend(other.iter().cloned());
                    Ok(Value::List(result))
                }
                other => Err(format!(
                    "{}: el argumento debe ser una lista, pero se obtuvo {}",
                    name,
                    other.type_name()
                )),
            }
        }
        "reverso" | "reverse" => {
            check_no_args(name, args)?;
            check_list_shape(name, items)?;
            let mut result = items.to_vec();
            result.reverse();
            Ok(Value::List(result))
        }
        "ordenar" | "sort" => {
            check_no_args(name, args)?;
            check_list_shape(name, items)?;
            let mut result = items.to_vec();
            sort_list_values(&mut result)?;
            Ok(Value::List(result))
        }
        "contiene" | "contains" => {
            check_arity(name, args, 1)?;
            Ok(Value::Bool(items.iter().any(|item| item == &args[0])))
        }
        "indice" | "index_of" => {
            check_arity(name, args, 1)?;
            let index = items
                .iter()
                .position(|item| item == &args[0])
                .map(|index| index as i64)
                .unwrap_or(-1);
            Ok(Value::Number(index))
        }
        "contar" | "count" => {
            check_arity(name, args, 1)?;
            // Misma igualdad que `contains`/`index_of`.
            let found = items.iter().filter(|item| *item == &args[0]).count();
            Ok(Value::Number(found as i64))
        }
        "unir" | "join" => {
            check_arity(name, args, 1)?;
            let separator = string_arg(&args[0], name, "el separador")?;
            let sep_chars = separator.chars().count();
            let mut total_chars: usize = 0;
            let mut result = String::new();
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    total_chars = total_chars.saturating_add(sep_chars);
                    if total_chars > MAX_STRING_CHARS {
                        return Err(format!(
                            "{}: el texto resultante es demasiado grande (máximo {} caracteres)",
                            name, MAX_STRING_CHARS
                        ));
                    }
                    result.push_str(&separator);
                }
                let piece = format!("{}", item);
                total_chars = total_chars.saturating_add(piece.chars().count());
                if total_chars > MAX_STRING_CHARS {
                    return Err(format!(
                        "{}: el texto resultante es demasiado grande (máximo {} caracteres)",
                        name, MAX_STRING_CHARS
                    ));
                }
                result.push_str(&piece);
            }
            Ok(Value::Str(result))
        }
        "tomar" | "take" => {
            check_arity(name, args, 1)?;
            check_list_shape(name, items)?;
            let count = value_to_int(&args[0], "la cantidad a tomar")?;
            let count = count.clamp(0, items.len() as i64) as usize;
            Ok(Value::List(items.iter().take(count).cloned().collect()))
        }
        "saltar" | "skip" => {
            check_arity(name, args, 1)?;
            check_list_shape(name, items)?;
            let count = value_to_int(&args[0], "la cantidad a saltar")?;
            let count = count.clamp(0, items.len() as i64) as usize;
            Ok(Value::List(items.iter().skip(count).cloned().collect()))
        }
        "primero" | "first" => {
            check_no_args(name, args)?;
            Ok(items.first().cloned().unwrap_or(Value::Nil))
        }
        "ultimo" | "last" => {
            check_no_args(name, args)?;
            Ok(items.last().cloned().unwrap_or(Value::Nil))
        }
        _ => Err(format!(
            "'lista' no tiene el método '{}'. Métodos: agregar/push, insertar/insert, quitar/remove, aplanar/flatten, concatenar/concat, reverso/reverse, ordenar/sort, contiene/contains, indice/index_of, contar/count, unir/join, tomar/take, saltar/skip, primero/first, ultimo/last. Propiedades: len, vacia",
            name
        )),
    }
}

fn sort_list_values(items: &mut [Value]) -> Result<(), String> {
    if items
        .iter()
        .all(|item| matches!(item, Value::Number(_) | Value::Decimal(_)))
    {
        items.sort_by(|a, b| {
            to_decimal(a)
                .unwrap_or(f64::NAN)
                .total_cmp(&to_decimal(b).unwrap_or(f64::NAN))
        });
        return Ok(());
    }
    if items.iter().all(|item| matches!(item, Value::Str(_))) {
        items.sort_by(|a, b| match (a, b) {
            (Value::Str(left), Value::Str(right)) => left.cmp(right),
            _ => std::cmp::Ordering::Equal,
        });
        return Ok(());
    }
    if items.iter().all(|item| matches!(item, Value::Bool(_))) {
        items.sort_by(|a, b| match (a, b) {
            (Value::Bool(left), Value::Bool(right)) => left.cmp(right),
            _ => std::cmp::Ordering::Equal,
        });
        return Ok(());
    }
    Err("ordenar solo admite listas de números, textos o bool".to_string())
}

fn operand_tensor(value: &Value) -> Option<Tensor> {
    match value {
        Value::Var(handle) => Some(handle.borrow().data.clone()),
        Value::Tensor(tensor) => Some(tensor.clone()),
        Value::Number(number) => Some(Tensor::scalar(*number as f64)),
        Value::Decimal(dec) => Some(Tensor::scalar(*dec)),
        _ => None,
    }
}

fn unravel_idx(mut flat: usize, shape: &[usize]) -> Vec<usize> {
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

fn flat_idx(index: &[usize], shape: &[usize]) -> usize {
    let mut stride = 1usize;
    let mut flat = 0usize;
    for i in (0..shape.len()).rev() {
        flat += index[i] * stride;
        stride *= shape[i];
    }
    flat
}

fn reduce_grad_to_shape(grad: &Tensor, target: &[usize]) -> Result<Tensor, String> {
    let mut current = grad.clone();
    while current.ndim() > target.len() {
        current = current.reduce(Some(0), ReduceKind::Sum)?;
    }
    for dim in 0..target.len() {
        if target[dim] == 1 && current.shape()[dim] > 1 {
            let reduced = current.reduce(Some(dim), ReduceKind::Sum)?;
            let mut new_shape = current.shape().to_vec();
            new_shape[dim] = 1;
            let new_spec: Vec<i64> = new_shape.iter().map(|d| *d as i64).collect();
            current = reduced.reshape(&new_spec)?;
        }
    }
    if current.shape() != target {
        let spec: Vec<i64> = target.iter().map(|d| *d as i64).collect();
        current = current.reshape(&spec)?;
    }
    Ok(current)
}

fn expand_grad(grad: &Tensor, axis: Option<usize>, in_shape: &[usize]) -> Tensor {
    let stamped = |tensor: Tensor| {
        tensor.with_meta(grad.dtype(), grad.device(), crate::tensor::next_tensor_id())
    };
    match axis {
        None => stamped(
            Tensor::new(
                vec![grad.data()[0]; in_shape.iter().product()],
                in_shape.to_vec(),
            )
            .unwrap_or_else(|_| grad.clone()),
        ),
        Some(axis) => {
            let total: usize = in_shape.iter().product();
            let mut out = vec![0.0; total];
            for (flat, slot) in out.iter_mut().enumerate() {
                let mut idx = unravel_idx(flat, in_shape);
                idx.remove(axis);
                *slot = grad.data()[flat_idx(&idx, grad.shape())];
            }
            stamped(Tensor::new(out, in_shape.to_vec()).unwrap_or_else(|_| grad.clone()))
        }
    }
}

fn softmax_axis_tensor(data: &Tensor, axis: usize) -> Tensor {
    let shape = data.shape();
    let n = shape[axis];
    if n == 0 || data.numel() == 0 {
        return data.clone();
    }
    let mut out = data.data().to_vec();
    let inner: usize = shape[axis + 1..].iter().product();
    let outer: usize = shape[..axis].iter().product();
    let block = n * inner;
    for o in 0..outer {
        let base = o * block;
        for i in 0..inner {
            let mut max_value = f64::NEG_INFINITY;
            for j in 0..n {
                let value = data.data()[base + j * inner + i];
                if value > max_value {
                    max_value = value;
                }
            }
            let mut sum = 0.0;
            for j in 0..n {
                let idx = base + j * inner + i;
                let exp = (data.data()[idx] - max_value).exp();
                out[idx] = exp;
                sum += exp;
            }
            if sum != 0.0 {
                for j in 0..n {
                    let idx = base + j * inner + i;
                    out[idx] /= sum;
                }
            }
        }
    }
    Tensor::new(out, shape.to_vec()).unwrap_or_else(|_| data.clone())
}

fn backward_contributions(
    op: &VarOp,
    data: &Tensor,
    grad: &Tensor,
    parents: &[Value],
) -> Result<Vec<(usize, Tensor)>, String> {
    let parent_data = |idx: usize| -> Tensor {
        operand_tensor(&parents[idx]).unwrap_or_else(|| Tensor::scalar(0.0))
    };
    let elem = |a: &Tensor, b: &Tensor, elem_op: ElemOp| -> Result<Tensor, String> {
        a.elementwise(b, elem_op)
    };

    match op {
        VarOp::Leaf => Ok(Vec::new()),
        VarOp::Add => {
            let a = parent_data(0);
            let b = parent_data(1);
            Ok(vec![
                (0, reduce_grad_to_shape(grad, a.shape())?),
                (1, reduce_grad_to_shape(grad, b.shape())?),
            ])
        }
        VarOp::Sub => {
            let a = parent_data(0);
            let b = parent_data(1);
            Ok(vec![
                (0, reduce_grad_to_shape(grad, a.shape())?),
                (1, reduce_grad_to_shape(&grad.map(|v| -v), b.shape())?),
            ])
        }
        VarOp::Mul => {
            let a = parent_data(0);
            let b = parent_data(1);
            Ok(vec![
                (
                    0,
                    reduce_grad_to_shape(&elem(grad, &b, ElemOp::Mul)?, a.shape())?,
                ),
                (
                    1,
                    reduce_grad_to_shape(&elem(grad, &a, ElemOp::Mul)?, b.shape())?,
                ),
            ])
        }
        VarOp::Div => {
            let a = parent_data(0);
            let b = parent_data(1);
            let ga = reduce_grad_to_shape(&elem(grad, &b, ElemOp::Div)?, a.shape())?;
            let factor = elem(&a.map(|v| -v), &elem(&b, &b, ElemOp::Mul)?, ElemOp::Div)?;
            let gb = reduce_grad_to_shape(&elem(grad, &factor, ElemOp::Mul)?, b.shape())?;
            Ok(vec![(0, ga), (1, gb)])
        }
        VarOp::Pow => {
            let a = parent_data(0);
            let b = parent_data(1);
            let b_minus_1 = elem(&b, &Tensor::scalar(-1.0), ElemOp::Add)?;
            let pow_ab_m1 = elem(&a, &b_minus_1, ElemOp::Pow)?;
            let factor_a = elem(&b, &pow_ab_m1, ElemOp::Mul)?;
            let ga = reduce_grad_to_shape(&elem(grad, &factor_a, ElemOp::Mul)?, a.shape())?;
            let pow_ab = elem(&a, &b, ElemOp::Pow)?;
            let ln_a = a.map(|v| if v > 0.0 { v.ln() } else { 0.0 });
            let factor_b = elem(&pow_ab, &ln_a, ElemOp::Mul)?;
            let gb = reduce_grad_to_shape(&elem(grad, &factor_b, ElemOp::Mul)?, b.shape())?;
            Ok(vec![(0, ga), (1, gb)])
        }
        VarOp::MatMul => {
            let a = parent_data(0);
            let b = parent_data(1);
            let a_1d = a.ndim() == 1;
            let b_1d = b.ndim() == 1;
            let a2 = if a_1d {
                a.reshape(&[1, a.shape()[0] as i64])?
            } else {
                a.clone()
            };
            let b2 = if b_1d {
                b.reshape(&[b.shape()[0] as i64, 1])?
            } else {
                b.clone()
            };
            let grad2 = if a_1d && b_1d {
                Tensor::new(vec![grad.data()[0]], vec![1, 1])?
            } else if a_1d {
                let mut spec: Vec<i64> = grad.shape().iter().map(|d| *d as i64).collect();
                let at = spec.len() - 1;
                spec.insert(at, 1);
                grad.reshape(&spec)?
            } else if b_1d {
                let mut spec: Vec<i64> = grad.shape().iter().map(|d| *d as i64).collect();
                spec.push(1);
                grad.reshape(&spec)?
            } else {
                grad.clone()
            };
            let ga = reduce_grad_to_shape(&grad2.matmul(&b2.transpose_last2()?)?, a.shape())?;
            let gb = reduce_grad_to_shape(&a2.transpose_last2()?.matmul(&grad2)?, b.shape())?;
            Ok(vec![(0, ga), (1, gb)])
        }
        VarOp::TransposeLast2 => Ok(vec![(0, grad.transpose_last2()?)]),
        VarOp::Neg => Ok(vec![(0, grad.map(|v| -v))]),
        VarOp::Transpose => Ok(vec![(0, grad.transpose())]),
        VarOp::Reshape(in_shape) => {
            let spec: Vec<i64> = in_shape.iter().map(|d| *d as i64).collect();
            Ok(vec![(0, grad.reshape(&spec)?)])
        }
        VarOp::Sum(axis, in_shape) => Ok(vec![(0, expand_grad(grad, *axis, in_shape))]),
        VarOp::Mean(axis, in_shape) => {
            let count = match axis {
                Some(ax) => in_shape[*ax] as f64,
                None => in_shape.iter().product::<usize>() as f64,
            };
            let scaled = grad.map(|v| v / count);
            Ok(vec![(0, expand_grad(&scaled, *axis, in_shape))])
        }
        VarOp::Abs => {
            let a = parent_data(0);
            let factor = a.map(|v| {
                if v > 0.0 {
                    1.0
                } else if v < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            });
            Ok(vec![(0, elem(grad, &factor, ElemOp::Mul)?)])
        }
        VarOp::Relu => {
            let a = parent_data(0);
            let factor = a.map(|v| if v > 0.0 { 1.0 } else { 0.0 });
            Ok(vec![(0, elem(grad, &factor, ElemOp::Mul)?)])
        }
        VarOp::Gelu => {
            let a = parent_data(0);
            let factor = a.map(|x| {
                let u = 0.7978845608028654 * (x + 0.044715 * x * x * x);
                let t = u.tanh();
                0.5 * (1.0 + t)
                    + 0.5 * x * (1.0 - t * t) * 0.7978845608028654 * (1.0 + 0.134145 * x * x)
            });
            Ok(vec![(0, elem(grad, &factor, ElemOp::Mul)?)])
        }
        VarOp::Sigmoid => {
            // `data` ya es sigmoid(entrada): derivada = s * (1 - s).
            let factor = data.map(|s| s * (1.0 - s));
            Ok(vec![(0, elem(grad, &factor, ElemOp::Mul)?)])
        }
        VarOp::Sqrt => {
            let a = parent_data(0);
            let factor = a.map(|v| if v > 0.0 { 0.5 / v.sqrt() } else { 0.0 });
            Ok(vec![(0, elem(grad, &factor, ElemOp::Mul)?)])
        }
        VarOp::Exp => Ok(vec![(0, elem(grad, data, ElemOp::Mul)?)]),
        VarOp::Log => {
            let a = parent_data(0);
            let factor = a.map(|v| if v != 0.0 { 1.0 / v } else { 0.0 });
            Ok(vec![(0, elem(grad, &factor, ElemOp::Mul)?)])
        }
        VarOp::Softmax(axis) => {
            let shape = data.shape();
            let axis = *axis;
            let n = shape[axis];
            let mut out = vec![0.0; data.numel()];
            if n > 0 && data.numel() > 0 {
                let inner: usize = shape[axis + 1..].iter().product();
                let outer: usize = shape[..axis].iter().product();
                let block = n * inner;
                for o in 0..outer {
                    let base = o * block;
                    for i in 0..inner {
                        let mut sum = 0.0;
                        for j in 0..n {
                            let idx = base + j * inner + i;
                            sum += grad.data()[idx] * data.data()[idx];
                        }
                        for j in 0..n {
                            let idx = base + j * inner + i;
                            out[idx] = data.data()[idx] * (grad.data()[idx] - sum);
                        }
                    }
                }
            }
            Ok(vec![(0, Tensor::new(out, shape.to_vec())?)])
        }
        VarOp::Layernorm(eps) => {
            let x = parent_data(0);
            let shape = x.shape();
            let last = *shape.last().unwrap_or(&0);
            if last == 0 {
                return Ok(vec![(0, grad.clone())]);
            }
            let rows = x.numel() / last;
            let mut out = vec![0.0; x.numel()];
            for row in 0..rows {
                let start = row * last;
                let xs = &x.data()[start..start + last];
                let gs = &grad.data()[start..start + last];
                let ys = &data.data()[start..start + last];
                let mean = xs.iter().sum::<f64>() / last as f64;
                let var = xs.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / last as f64;
                let inv_std = 1.0 / (var + *eps).sqrt();
                let sum_g: f64 = gs.iter().sum();
                let sum_gy: f64 = gs.iter().zip(ys.iter()).map(|(g, y)| g * y).sum();
                for i in 0..last {
                    out[start + i] =
                        inv_std / last as f64 * (last as f64 * gs[i] - sum_g - ys[i] * sum_gy);
                }
            }
            Ok(vec![(0, Tensor::new(out, shape.to_vec())?)])
        }
        VarOp::LayernormAffine(eps) => {
            // Padres: [x, gamma, beta]. y = gamma ⊙ LN(x) + beta.
            // dx: igual que Layernorm pero con grad_out·gamma por fila.
            // dgamma_j = Σ_filas grad·xhat_j ; dbeta_j = Σ_filas grad.
            let x = parent_data(0);
            let gamma = parent_data(1);
            let beta = parent_data(2);
            let _ = &beta;
            let shape = x.shape();
            let last = *shape.last().unwrap_or(&0);
            if last == 0 {
                return Ok(vec![(0, grad.clone())]);
            }
            let rows = x.numel() / last;
            let xhat = crate::transformer::layernorm_last_eps(&x, *eps)?;
            let mut dx = vec![0.0; x.numel()];
            let mut dgamma = vec![0.0; last];
            let mut dbeta = vec![0.0; last];
            for row in 0..rows {
                let start = row * last;
                let xs = &x.data()[start..start + last];
                let xhats = &xhat.data()[start..start + last];
                let gs = &grad.data()[start..start + last];
                let mean = xs.iter().sum::<f64>() / last as f64;
                let var = xs.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / last as f64;
                let inv_std = 1.0 / (var + *eps).sqrt();
                let dnorm: Vec<f64> = gs
                    .iter()
                    .zip(gamma.data().iter())
                    .map(|(g, gam)| g * gam)
                    .collect();
                let sum_g: f64 = dnorm.iter().sum();
                let sum_gy: f64 = dnorm.iter().zip(xhats.iter()).map(|(g, y)| g * y).sum();
                for i in 0..last {
                    dx[start + i] = inv_std / last as f64
                        * (last as f64 * dnorm[i] - sum_g - xhats[i] * sum_gy);
                    dgamma[i] += gs[i] * xhats[i];
                    dbeta[i] += gs[i];
                }
            }
            Ok(vec![
                (0, Tensor::new(dx, shape.to_vec())?),
                (1, Tensor::new(dgamma, gamma.shape().to_vec())?),
                (2, Tensor::new(dbeta, beta.shape().to_vec())?),
            ])
        }
        VarOp::BatchNormTrain(eps) => {
            // Padres: [x, gamma, beta] (las running no diferencian).
            // Por columna: xhat = (x - μ)/√(σ²+eps); dx = γ/(N·σ)·(N·g - Σg - xhat·Σ(g·xhat)).
            let x = parent_data(0);
            let gamma = parent_data(1);
            let beta = parent_data(2);
            let _ = &beta;
            let shape = x.shape().to_vec();
            let rows = shape[0];
            let cols = shape[1];
            let inner: usize = shape[2..].iter().product();
            let n = (rows * inner.max(1)) as f64;
            let (mean, var) = crate::transformer::batch_stats_columns(&x)?;
            let mut dx = vec![0.0; x.numel()];
            let mut dgamma = vec![0.0; cols];
            let mut dbeta = vec![0.0; cols];
            for c in 0..cols {
                let inv_std = 1.0 / (var[c] + *eps).sqrt();
                let mut sum_g = 0.0;
                let mut sum_gy = 0.0;
                for r in 0..rows {
                    for k in 0..inner.max(1) {
                        let idx = (r * cols + c) * inner.max(1) + k;
                        let xhat = (x.data()[idx] - mean[c]) * inv_std;
                        let g = grad.data()[idx];
                        sum_g += g * gamma.data()[c];
                        sum_gy += g * gamma.data()[c] * xhat;
                        dgamma[c] += g * xhat;
                        dbeta[c] += g;
                    }
                }
                for r in 0..rows {
                    for k in 0..inner.max(1) {
                        let idx = (r * cols + c) * inner.max(1) + k;
                        let xhat = (x.data()[idx] - mean[c]) * inv_std;
                        let g = grad.data()[idx] * gamma.data()[c];
                        dx[idx] = inv_std / n * (n * g - sum_g - xhat * sum_gy);
                    }
                }
            }
            Ok(vec![
                (0, Tensor::new(dx, shape.clone())?),
                (1, Tensor::new(dgamma, gamma.shape().to_vec())?),
                (2, Tensor::new(dbeta, beta.shape().to_vec())?),
            ])
        }
        VarOp::BatchNormEval(eps) => {
            // Padres: [x, gamma, beta, media_run, var_run];
            // y = gamma⊙(x - μ_run)/σ_run + beta.
            // dx = grad·gamma/σ_run ; dgamma = Σ grad·xhat ; dbeta = Σ grad.
            let x = parent_data(0);
            let gamma = parent_data(1);
            let beta = parent_data(2);
            let _ = &beta;
            let shape = x.shape().to_vec();
            let cols = shape[1];
            let inner: usize = shape[2..].iter().product();
            let rows = shape[0];
            let run_mean = parent_data(3);
            let run_var = parent_data(4);
            let eps = *eps;
            let mut dx = vec![0.0; x.numel()];
            let mut dgamma = vec![0.0; cols];
            let mut dbeta = vec![0.0; cols];
            for c in 0..cols {
                let denom = (run_var.data()[c] + eps).sqrt();
                for r in 0..rows {
                    for k in 0..inner.max(1) {
                        let idx = (r * cols + c) * inner.max(1) + k;
                        let xhat = (x.data()[idx] - run_mean.data()[c]) / denom;
                        let g = grad.data()[idx];
                        dx[idx] = g * gamma.data()[c] / denom;
                        dgamma[c] += g * xhat;
                        dbeta[c] += g;
                    }
                }
            }
            Ok(vec![
                (0, Tensor::new(dx, shape.clone())?),
                (1, Tensor::new(dgamma, gamma.shape().to_vec())?),
                (2, Tensor::new(dbeta, beta.shape().to_vec())?),
            ])
        }
        VarOp::Index {
            selections,
            in_shape,
        } => {
            let out_shape = data.shape().to_vec();
            let mut grad_in = vec![0.0; in_shape.iter().product::<usize>()];
            for flat in 0..data.numel() {
                let out_index = unravel_idx(flat, &out_shape);
                let mut in_index: Vec<usize> = Vec::with_capacity(in_shape.len());
                let mut pos = 0usize;
                for dim in 0..in_shape.len() {
                    let selection = if dim < selections.len() {
                        Some(&selections[dim])
                    } else {
                        None
                    };
                    match selection {
                        Some(Selection::Index(i)) => in_index.push(*i),
                        Some(Selection::Slice { start, step, .. }) => {
                            let at = *start as i64 + out_index[pos] as i64 * *step;
                            in_index.push(at as usize);
                            pos += 1;
                        }
                        None => {
                            in_index.push(out_index[pos]);
                            pos += 1;
                        }
                    }
                }
                grad_in[flat_idx(&in_index, in_shape)] += grad.data()[flat];
            }
            let parent = parent_data(0);
            Ok(vec![(
                0,
                Tensor::new(grad_in, in_shape.clone())?.with_meta(
                    parent.dtype(),
                    parent.device(),
                    crate::tensor::next_tensor_id(),
                ),
            )])
        }
        VarOp::Embed(indices) => {
            let table = parent_data(0);
            let d = table.shape()[1];
            let mut grad_table = vec![0.0; table.numel()];
            for (row, idx) in indices.iter().enumerate() {
                for k in 0..d {
                    grad_table[*idx * d + k] += grad.data()[row * d + k];
                }
            }
            Ok(vec![(0, Tensor::new(grad_table, table.shape().to_vec())?)])
        }
        VarOp::CrossEntropy(targets, smoothing) => {
            let logits = parent_data(0);
            let probs = softmax_axis_tensor(&logits, 1);
            let (rows, cols) = (logits.shape()[0], logits.shape()[1]);
            let mut grad_logits = probs.data().to_vec();
            for (row, target) in targets.iter().enumerate() {
                for c in 0..cols {
                    let y = if c == *target { 1.0 } else { 0.0 };
                    let u = 1.0 / cols as f64;
                    let smooth_y = (1.0 - *smoothing) * y + *smoothing * u;
                    grad_logits[row * cols + c] -= smooth_y;
                }
            }
            for value in grad_logits.iter_mut() {
                *value /= rows as f64;
            }
            Ok(vec![(
                0,
                Tensor::new(grad_logits, logits.shape().to_vec())?,
            )])
        }
        VarOp::BinaryCrossEntropy(targets) => {
            let logits = parent_data(0);
            let n = logits.numel();
            if n == 0 {
                return Ok(Vec::new());
            }
            let scale = grad.data().first().copied().unwrap_or(0.0) / n as f64;
            let mut grad_logits = Vec::with_capacity(n);
            for (&x, &y) in logits.data().iter().zip(targets.data()) {
                let sigmoid = if x >= 0.0 {
                    1.0 / (1.0 + (-x).exp())
                } else {
                    let exp = x.exp();
                    exp / (1.0 + exp)
                };
                grad_logits.push((sigmoid - y) * scale);
            }
            Ok(vec![(
                0,
                Tensor::new(grad_logits, logits.shape().to_vec())?,
            )])
        }
        VarOp::Dropout(mask) => {
            // El gradiente pasa por la misma máscara del forward.
            let scaled = grad.elementwise(mask, ElemOp::Mul)?;
            Ok(vec![(0, scaled)])
        }
    }
}

/// Destino de `.to(...)` / `tensor(x, ... )`: un dtype (`f32`/`f64`,
/// también como identifiers sueltos) o un dispositivo (`"cuda"`/`"cpu"`;
/// `cuda` sin comillas también vale y si la librería está colectada
/// llega como proxy `Value::Library("cuda")`).
fn parse_to_target(
    value: &Value,
    current_dtype: DType,
    current_device: Device,
) -> Result<(DType, Device), String> {
    let text: Option<String> = match value {
        Value::Str(s) => Some(s.clone()),
        Value::Library(s) => Some(s.clone()),
        _ => None,
    };
    match text.as_deref().map(str::to_ascii_lowercase).as_deref() {
        Some("f32") => Ok((DType::F32, current_device)),
        Some("f64") => Ok((DType::F64, current_device)),
        Some("cuda") => Ok((current_dtype, Device::Cuda)),
        Some("cpu") => Ok((current_dtype, Device::Cpu)),
        _ => Err(format!(
            "to: destino no reconocido (usá f32, f64, \"cuda\" o \"cpu\"), pero se obtuvo {}",
            value
        )),
    }
}

fn check_cuda_target(device: Device) -> Result<(), String> {
    if device == Device::Cuda && !crate::cuda::available() {
        return Err(
            "to(\"cuda\"): no hay GPU usable (compilá con --features cuda y un driver NVIDIA presente)"
                .to_string(),
        );
    }
    Ok(())
}

fn tensor_method(tensor: &Tensor, name: &str, args: &[Value]) -> Result<Value, String> {
    match name {
        "reshape" => {
            let spec = shape_spec_from_values(args, name)?;
            Ok(Value::Tensor(tensor.reshape(&spec)?))
        }
        "transpose" => {
            check_no_args(name, args)?;
            Ok(Value::Tensor(tensor.transpose()))
        }
        "contar" | "count" => {
            check_arity(name, args, 1)?;
            let target = to_decimal(&args[0]).ok_or_else(|| {
                format!(
                    "{}: el valor a contar debe ser un número, pero se obtuvo {}",
                    name,
                    args[0].type_name()
                )
            })?;
            let found = tensor.data().iter().filter(|value| **value == target).count();
            Ok(Value::Number(found as i64))
        }
        "sum" | "mean" | "min" | "max" => {
            let kind = match name {
                "sum" => ReduceKind::Sum,
                "mean" => ReduceKind::Mean,
                "min" => ReduceKind::Min,
                _ => ReduceKind::Max,
            };
            let axis = match args.len() {
                0 => None,
                1 => {
                    let raw = value_to_int(&args[0], "el eje")?;
                    let normalized = if raw < 0 {
                        raw + tensor.ndim() as i64
                    } else {
                        raw
                    };
                    if normalized < 0 || normalized >= tensor.ndim() as i64 {
                        return Err(format!(
                            "Eje {} fuera de rango para la forma {}",
                            raw,
                            format_shape(tensor.shape())
                        ));
                    }
                    Some(normalized as usize)
                }
                _ => {
                    return Err(format!(
                        "'{}' espera 0 o 1 argumento (el eje es opcional)",
                        name
                    ))
                }
            };
            let reduced = tensor.reduce(axis, kind)?;
            if axis.is_none() {
                Ok(Value::Decimal(reduced.data()[0]))
            } else {
                Ok(Value::Tensor(reduced))
            }
        }
        "abs" => {
            check_no_args(name, args)?;
            Ok(Value::Tensor(tensor.map(|v| v.abs())))
        }
        "sqrt" => {
            check_no_args(name, args)?;
            Ok(Value::Tensor(tensor.sqrt()?))
        }
        "clone" => {
            check_no_args(name, args)?;
            Ok(Value::Tensor(tensor.clone()))
        }
        "relu" => {
            check_no_args(name, args)?;
            Ok(Value::Tensor(crate::transformer::relu(tensor)))
        }
        "sigmoid" => {
            check_no_args(name, args)?;
            Ok(Value::Tensor(tensor.sigmoid()))
        }
        "to" => {
            check_arity(name, args, 1)?;
            let (dtype, device) = parse_to_target(&args[0], tensor.dtype(), tensor.device())?;
            check_cuda_target(device)?;
            Ok(Value::Tensor(tensor.to_dtype_device(dtype, device)))
        }
        "cpu" => {
            check_no_args(name, args)?;
            Ok(Value::Tensor(
                tensor.to_dtype_device(tensor.dtype(), Device::Cpu),
            ))
        }
        "softmax" => {
            check_no_args(name, args)?;
            Ok(Value::Tensor(crate::transformer::softmax_last(tensor)))
        }
        "argmax" => {
            check_no_args(name, args)?;
            let mut best = 0usize;
            for i in 1..tensor.numel() {
                if tensor.data()[i] > tensor.data()[best] {
                    best = i;
                }
            }
            Ok(Value::Number(best as i64))
        }
        "item" => {
            check_no_args(name, args)?;
            if tensor.numel() != 1 {
                return Err(format!(
                    "item() solo funciona con tensores de 1 elemento, pero la forma es {}",
                    format_shape(tensor.shape())
                ));
            }
            Ok(Value::Decimal(tensor.data()[0]))
        }
        "detach" => {
            check_no_args(name, args)?;
            Ok(Value::Tensor(tensor.clone()))
        }
        "summary" | "resumen" => {
            check_no_args(name, args)?;
            let data = tensor.data();
            let (min, max, mean) = if data.is_empty() {
                (f64::NAN, f64::NAN, f64::NAN)
            } else {
                let mut min = data[0];
                let mut max = data[0];
                let mut sum = 0.0;
                for &value in data {
                    if value < min {
                        min = value;
                    }
                    if value > max {
                        max = value;
                    }
                    sum += value;
                }
                (min, max, sum / data.len() as f64)
            };
            let shape_values: Vec<Value> = tensor
                .shape()
                .iter()
                .map(|&dim| Value::Number(dim as i64))
                .collect();
            Ok(Value::Model(vec![
                ("shape".to_string(), Value::List(shape_values)),
                ("ndim".to_string(), Value::Number(tensor.ndim() as i64)),
                ("numel".to_string(), Value::Number(tensor.numel() as i64)),
                ("min".to_string(), Value::Decimal(min)),
                ("max".to_string(), Value::Decimal(max)),
                ("mean".to_string(), Value::Decimal(mean)),
            ]))
        }
        _ => Err(format!(
            "'tensor' no tiene el método '{}'. Métodos disponibles: reshape, transpose, sum, mean, min, max, abs, sqrt, clone, relu, sigmoid, softmax, argmax, item, detach, summary, contar/count, to, cpu",
            name
        )),
    }
}

fn validate_type(name: &str, declared_type: Option<&str>, value: Value) -> Result<Value, String> {
    let declared = match declared_type {
        Some(t) => t.trim().to_ascii_lowercase(),
        None => return Ok(value),
    };
    if declared.is_empty() {
        return Ok(value);
    }

    match declared.as_str() {
        "number" => match value {
            Value::Number(n) => Ok(Value::Number(n)),
            other => Err(format!(
                "Tipo incorrecto para '{}': se esperaba number, pero se obtuvo {}",
                name,
                other.type_name()
            )),
        },
        "decimal" => match value {
            Value::Decimal(d) => Ok(Value::Decimal(d)),
            Value::Number(n) => Ok(Value::Decimal(n as f64)),
            other => Err(format!(
                "Tipo incorrecto para '{}': se esperaba decimal, pero se obtuvo {}",
                name,
                other.type_name()
            )),
        },
        "stringt" => match value {
            Value::Str(s) => Ok(Value::Str(s)),
            other => Err(format!(
                "Tipo incorrecto para '{}': se esperaba stringt, pero se obtuvo {}",
                name,
                other.type_name()
            )),
        },
        "bool" => match value {
            Value::Bool(b) => Ok(Value::Bool(b)),
            other => Err(format!(
                "Tipo incorrecto para '{}': se esperaba bool, pero se obtuvo {}",
                name,
                other.type_name()
            )),
        },
        "model" => match value {
            Value::Model(fields) => Ok(Value::Model(fields)),
            other => Err(format!(
                "Tipo incorrecto para '{}': se esperaba model, pero se obtuvo {}",
                name,
                other.type_name()
            )),
        },
        "tensor" => match value {
            Value::Tensor(tensor) => Ok(Value::Tensor(tensor)),
            other => Err(format!(
                "Tipo incorrecto para '{}': se esperaba tensor, pero se obtuvo {}",
                name,
                other.type_name()
            )),
        },
        "video" => match value {
            Value::LiveVideo(id) => Ok(Value::LiveVideo(id)),
            other => Err(format!(
                "Tipo incorrecto para '{}': se esperaba video, pero se obtuvo {}",
                name,
                other.type_name()
            )),
        },
        "imagen" => match value {
            Value::Image(id) => Ok(Value::Image(id)),
            other => Err(format!(
                "Tipo incorrecto para '{}': se esperaba imagen, pero se obtuvo {}",
                name,
                other.type_name()
            )),
        },
        _ => Err(format!(
            "Tipo desconocido '{}' en la declaración de '{}'",
            declared, name
        )),
    }
}

fn to_decimal(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => Some(*n as f64),
        Value::Decimal(d) => Some(*d),
        _ => None,
    }
}

fn numeric_pair(left: &Value, right: &Value) -> Option<(f64, f64)> {
    Some((to_decimal(left)?, to_decimal(right)?))
}

fn compare_numeric(left: &Value, right: &Value) -> Option<Ordering> {
    match (left, right) {
        (Value::Number(a), Value::Number(b)) => Some(a.cmp(b)),
        _ => {
            let a = to_decimal(left)?;
            let b = to_decimal(right)?;
            a.partial_cmp(&b)
        }
    }
}

fn values_equal(left: &Value, right: &Value) -> bool {
    if let (Value::Number(a), Value::Number(b)) = (left, right) {
        return a == b;
    }
    if let Some((a, b)) = numeric_pair(left, right) {
        return a == b;
    }
    if left.type_name() != right.type_name() {
        return false;
    }
    left == right
}

fn op_symbol(op: &BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::Mod => "%",
        BinOp::MatMul => "@",
        BinOp::Pow => "**",
        BinOp::Eq => "==",
        BinOp::Ne => "!=",
        BinOp::Lt => "<",
        BinOp::Gt => ">",
        BinOp::Le => "<=",
        BinOp::Ge => ">=",
        BinOp::And => "&&",
        BinOp::Or => "||",
    }
}
