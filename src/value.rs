use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::tensor::Selection;

/// Operación que creó una variable (para el backward del autograd).
#[derive(Debug, Clone)]
pub enum VarOp {
    Leaf,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    MatMul,
    Neg,
    Transpose,
    TransposeLast2,
    Reshape(Vec<usize>),
    Sum(Option<usize>, Vec<usize>),
    Mean(Option<usize>, Vec<usize>),
    Abs,
    Relu,
    Gelu,
    Sigmoid,
    Sqrt,
    Exp,
    Log,
    Softmax(usize),
    Layernorm(f64),
    LayernormAffine(f64),
    BatchNormTrain(f64),
    BatchNormEval(f64),
    Index {
        selections: Vec<Selection>,
        in_shape: Vec<usize>,
    },
    CrossEntropy(Vec<usize>, f64),
    BinaryCrossEntropy(crate::tensor::Tensor),
    Dropout(crate::tensor::Tensor),
    Embed(Vec<usize>),
}

/// Estado compartido de una variable diferenciable (handle `Rc`:
/// clonar el Value comparte la misma variable, como un parámetro).
#[derive(Debug)]
pub struct VarState {
    pub id: u64,
    pub data: crate::tensor::Tensor,
    pub grad: Option<crate::tensor::Tensor>,
    pub op: VarOp,
    pub parents: Vec<Value>,
}

pub type VarHandle = Rc<RefCell<VarState>>;

static NEXT_VAR_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_var_id() -> u64 {
    NEXT_VAR_ID.fetch_add(1, Ordering::Relaxed)
}

#[derive(Debug, Clone)]
pub enum Value {
    Number(i64),
    Decimal(f64),
    Str(String),
    Bool(bool),
    Model(Vec<(String, Value)>),
    Tensor(crate::tensor::Tensor),
    Var(VarHandle),
    List(Vec<Value>),
    Library(String),
    NativeFn(String),
    Tokenizer(usize),
    File(usize),
    Image(usize),
    LiveVideo(usize),
    Cronometro(usize),
    Format(usize),
    Nil,
}

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Value::Number(a), Value::Number(b)) => a == b,
            (Value::Decimal(a), Value::Decimal(b)) => a == b,
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Model(a), Value::Model(b)) => a == b,
            (Value::Tensor(a), Value::Tensor(b)) => a == b,
            (Value::Var(a), Value::Var(b)) => a.borrow().data == b.borrow().data,
            (Value::List(a), Value::List(b)) => a == b,
            (Value::Library(a), Value::Library(b)) => a == b,
            (Value::NativeFn(a), Value::NativeFn(b)) => a == b,
            (Value::Tokenizer(a), Value::Tokenizer(b)) => a == b,
            (Value::Format(a), Value::Format(b)) => a == b,
            (Value::File(a), Value::File(b)) => a == b,
            (Value::Image(a), Value::Image(b)) => a == b,
            (Value::LiveVideo(a), Value::LiveVideo(b)) => a == b,
            (Value::Cronometro(a), Value::Cronometro(b)) => a == b,
            (Value::Nil, Value::Nil) => true,
            _ => false,
        }
    }
}

impl Value {
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Number(_) => "number",
            Value::Decimal(_) => "decimal",
            Value::Str(_) => "stringt",
            Value::Bool(_) => "bool",
            Value::Model(_) => "model",
            Value::Tensor(_) => "tensor",
            Value::Var(_) => "tensor",
            Value::List(_) => "lista",
            Value::Library(_) => "libreria",
            Value::NativeFn(_) => "funcion",
            Value::Tokenizer(_) => "tokenizer",
            Value::Format(_) => "formato",
            Value::File(_) => "archivo",
            Value::Image(_) => "imagen",
            Value::LiveVideo(_) => "video",
            Value::Cronometro(_) => "cronometro",
            Value::Nil => "nil",
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Number(n) => write!(f, "{}", n),
            Value::Decimal(d) => write!(f, "{}", d),
            Value::Str(s) => write!(f, "{}", s),
            Value::Bool(b) => write!(f, "{}", b),
            Value::Model(fields) => {
                for (name, value) in fields {
                    if name == "name" {
                        if let Value::Str(s) = value {
                            return write!(f, "{}", s);
                        }
                    }
                }
                write!(f, "model(")?;
                for (index, (name, value)) in fields.iter().enumerate() {
                    if index > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}={}", name, value)?;
                }
                write!(f, ")")
            }
            Value::Tensor(tensor) => write!(f, "{}", tensor),
            Value::Var(handle) => write!(f, "{}", handle.borrow().data),
            Value::List(items) => {
                write!(f, "[")?;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", item)?;
                }
                write!(f, "]")
            }
            Value::Library(path) => write!(f, "{}", path),
            Value::NativeFn(id) => write!(f, "{}", id),
            Value::Tokenizer(id) => write!(f, "tokenizer({})", id),
            Value::Format(id) => write!(f, "formato({})", id),
            Value::File(id) => write!(f, "{}", crate::files::describe(*id)),
            Value::Image(id) => write!(f, "{}", crate::libraries::vision::describe_handle(*id)),
            Value::LiveVideo(id) => {
                write!(f, "{}", crate::libraries::vision::describe_live_handle(*id))
            }
            Value::Cronometro(id) => {
                write!(f, "{}", crate::libraries::time::describe_cronometro(*id))
            }
            Value::Nil => Ok(()),
        }
    }
}
