pub type Program = Vec<Stmt>;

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
        fields: Vec<(String, Expr)>,
    },
    Collect {
        name: String,
        alias: Option<String>,
    },
    CollectFrom {
        library: String,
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

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Number(i64),
    Decimal(f64),
    Str(String),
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
