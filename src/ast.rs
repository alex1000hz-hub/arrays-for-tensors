pub type Program = Vec<Stmt>;

/// Un brazo `error ... {}` de un `trial`: categoría opcional
/// (`None` = atrapa todo) y variable opcional que liga el mensaje.
#[derive(Debug, Clone, PartialEq)]
pub struct ErrorHandler {
    pub category: Option<String>,
    pub bind: Option<String>,
    pub body: Vec<Stmt>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Let {
        name: String,
        declared_type: Option<String>,
        value: Expr,
    },
    FnDecl {
        name: String,
        params: Vec<String>,
        body: Vec<Stmt>,
    },
    TreeDecl {
        name: String,
        params: Vec<(String, Option<String>)>,
        ret: Option<String>,
        needs: Vec<Expr>,
        gives: Option<Box<Expr>>,
        body: Vec<Stmt>,
    },
    Expr(Expr),
    When {
        arms: Vec<(Expr, Vec<Stmt>)>,
        else_body: Option<Vec<Stmt>>,
    },
    ModelDecl {
        section: Option<String>,
        items: Vec<ModelItem>,
    },
    DgenDecl {
        fields: Vec<(String, Expr)>,
    },
    CompiledBlock {
        body: Vec<Stmt>,
    },
    CompiledCall {
        expr: Expr,
    },
    LaunchBlock {
        body: Vec<Stmt>,
    },
    LaunchSource {
        expr: Expr,
    },
    Trial {
        body: Vec<Stmt>,
        handlers: Vec<ErrorHandler>,
        final_body: Option<Vec<Stmt>>,
    },
    AssemblyBlock {
        instrs: Vec<AssemblyInstr>,
    },
    Export(String),
    ImportFromFile {
        path: String,
        members: Vec<(String, Option<String>)>,
    },
    ConfigsBlock {
        sections: Vec<String>,
    },
    ConstDecl {
        name: String,
        value: Expr,
    },
    TestBlock {
        name: String,
        body: Vec<Stmt>,
    },
    Collect {
        name: String,
        alias: Option<String>,
    },
    CollectFrom {
        library: String,
        wildcard: bool,
        members: Vec<(String, Option<String>)>,
    },
    Return(Expr),
    For {
        var: String,
        start: Expr,
        end: Expr,
        step: Option<Expr>,
        body: Vec<Stmt>,
    },
    ForEach {
        var: String,
        iterable: Expr,
        body: Vec<Stmt>,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
    },
    Break,
    Continue,
    Assign(String, Expr),
}

/// Ítem dentro de un bloque `model { ... }` (o de sección):
/// un campo `nombre := valor` o la fusión de otra sección
/// ya declarada (`model.configs()` adentro de `model.general`).
#[derive(Debug, Clone, PartialEq)]
pub enum ModelItem {
    Field(String, Expr),
    Merge(String),
}

/// Instrucción de un bloque `assembly { ... }` (etapa de ensamblado:
/// no se compila, se ensambla a instrucciones ejecutables).
#[derive(Debug, Clone, PartialEq)]
pub enum AssemblyInstr {
    Mov(String, AssemblyOperand),
    Add(String, AssemblyOperand),
    Sub(String, AssemblyOperand),
    Print(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum AssemblyOperand {
    Imm(i64),
    Reg(String),
}

/// Generador de una comprehension: `for x in iterable` o un filtro
/// `if cond`. Varios `for` anidan como bucles anidados.
#[derive(Debug, Clone, PartialEq)]
pub enum CompGen {
    For(String, Box<Expr>),
    If(Box<Expr>),
}

/// Parte de un string interpolado `i"..."`: texto literal o una
/// expresión entre `[]` (con formato opcional `:.Nf`).
#[derive(Debug, Clone, PartialEq)]
pub enum InterpPart {
    Lit(String),
    Value(Expr, Option<usize>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Number(i64),
    Decimal(f64),
    Str(String),
    InterpStr(Vec<InterpPart>),
    ModelLit(Vec<(String, Expr)>),
    Comprehension {
        value: Box<Expr>,
        gens: Vec<CompGen>,
    },
    Bool(bool),
    Var(String),
    Binary(Box<Expr>, BinOp, Box<Expr>),
    Unary(UnOp, Box<Expr>),
    Call(String, Vec<Expr>),
    Member(Box<Expr>, String),
    MethodCall(Box<Expr>, String, Vec<Expr>),
    Array(Vec<Expr>),
    Index(Box<Expr>, Vec<IndexArg>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum IndexArg {
    Single(Expr),
    Slice(Option<Box<Expr>>, Option<Box<Expr>>, Option<Box<Expr>>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    MatMul,
    Pow,
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
    And,
    Or,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UnOp {
    Neg,
    Not,
}
