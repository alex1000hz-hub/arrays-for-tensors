use crate::ast::{
    AssemblyInstr, AssemblyOperand, BinOp, CompGen, Expr, IndexArg, InterpPart, ModelItem, Program,
    Stmt, UnOp,
};
use crate::lexer::{Token, TokenKind};

const MAX_PARSE_DEPTH: usize = 128;
const MAX_EXPR_CHAIN: usize = 256;

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
    chain_ops: usize,
}

/// Separa `[expr]` de `[expr:.Nf]`: busca el `:` de nivel superior
/// (fuera de `[]`/`()`/strings anidados) y parsea el formato
/// `:.Nf` si está. Devuelve (fuente de la expresión, decimales).
fn split_interp_spec(inner: &str) -> Result<(&str, Option<usize>), String> {
    let bytes = inner.as_bytes();
    let mut depth_bracket = 0i32;
    let mut depth_paren = 0i32;
    let mut in_str = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let c = bytes[i];
        if in_str {
            if c == b'"' {
                in_str = false;
            }
        } else {
            match c {
                b'"' => in_str = true,
                b'[' => depth_bracket += 1,
                b']' => depth_bracket -= 1,
                b'(' => depth_paren += 1,
                b')' => depth_paren -= 1,
                b':' if depth_bracket == 0 && depth_paren == 0 => {
                    let spec = inner[i + 1..].trim();
                    let decimals = spec
                        .strip_prefix('.')
                        .and_then(|r| r.strip_suffix('f'))
                        .and_then(|digits| digits.parse::<usize>().ok());
                    return match decimals {
                        Some(n) => Ok((&inner[..i], Some(n))),
                        None => Err(format!(
                            "formato no soportado en interpolación: ':{}' (soportado: :.Nf, ej.: :.2f)",
                            spec
                        )),
                    };
                }
                _ => {}
            }
        }
        i += 1;
    }
    Ok((inner, None))
}

impl Parser {
    pub fn new(mut tokens: Vec<Token>) -> Self {
        if tokens.is_empty() {
            tokens.push(Token {
                kind: TokenKind::Eof,
                line: 1,
            });
        }
        Self {
            tokens,
            pos: 0,
            depth: 0,
            chain_ops: 0,
        }
    }

    fn enter_depth(&mut self) -> Result<(), String> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err(
                self.error("la expresión está anidada demasiado profundo (máximo 128 niveles)")
            );
        }
        self.depth += 1;
        Ok(())
    }

    fn leave_depth(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn bump_expr_chain(&mut self) -> Result<(), String> {
        self.chain_ops += 1;
        if self.chain_ops > MAX_EXPR_CHAIN {
            return Err(
                self.error("la expresión tiene demasiadas operaciones encadenadas (máximo 256)")
            );
        }
        Ok(())
    }

    pub fn parse_program(&mut self) -> Result<Program, String> {
        let (stmts, _) = self.parse_program_with_lines()?;
        Ok(stmts)
    }

    /// Igual que `parse_program`, pero también devuelve la línea (1-based)
    /// del primer token de cada statement de nivel superior.
    pub fn parse_program_with_lines(&mut self) -> Result<(Program, Vec<usize>), String> {
        let mut stmts: Vec<Stmt> = Vec::new();
        let mut lines: Vec<usize> = Vec::new();
        loop {
            self.skip_semicolons();
            if self.consume_if(&TokenKind::End) {
                if !self.at_eof() {
                    return Err(self.error("después de '<end>' no puede haber más código"));
                }
                break;
            }
            if self.at_eof() {
                return Err(self.error("se esperaba '<end>' al final del programa"));
            }
            let line = self.peek_line();
            stmts.push(self.parse_statement()?);
            lines.push(line);
        }
        Ok((stmts, lines))
    }

    fn at_eof(&self) -> bool {
        matches!(self.peek_kind(), TokenKind::Eof)
    }

    fn peek_kind(&self) -> &TokenKind {
        let idx = self.pos.min(self.tokens.len() - 1);
        &self.tokens[idx].kind
    }

    fn peek_line(&self) -> usize {
        let idx = self.pos.min(self.tokens.len() - 1);
        self.tokens[idx].line
    }

    fn peek_kind_at(&self, offset: usize) -> &TokenKind {
        let idx = (self.pos + offset).min(self.tokens.len() - 1);
        &self.tokens[idx].kind
    }

    fn advance(&mut self) -> Token {
        let token = self.tokens[self.pos].clone();
        if self.pos < self.tokens.len() - 1 {
            self.pos += 1;
        }
        token
    }

    fn is(&self, kind: &TokenKind) -> bool {
        self.peek_kind() == kind
    }

    fn consume_if(&mut self, kind: &TokenKind) -> bool {
        if self.is(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokenKind, message: &str) -> Result<Token, String> {
        if self.is(kind) {
            Ok(self.advance())
        } else {
            Err(self.error(message))
        }
    }

    fn error(&self, message: &str) -> String {
        format!("Error en línea {}: {}", self.peek_line(), message)
    }

    fn skip_semicolons(&mut self) {
        while self.consume_if(&TokenKind::Semicolon) {}
    }

    fn expect_identifier(&mut self, message: &str) -> Result<String, String> {
        match self.peek_kind().clone() {
            TokenKind::Identifier(name) => {
                self.advance();
                Ok(name)
            }
            _ => Err(self.error(message)),
        }
    }

    /// Nombre de miembro después de un `.`: además de identificadores,
    /// acepta palabras clave (`model`, `in`, `for`, ...), porque tras el
    /// punto el nombre es inequívoco (ej. `hugging_face.model("gpt2")`).
    fn expect_member_name(&mut self, message: &str) -> Result<String, String> {
        let name = match self.peek_kind().clone() {
            TokenKind::Identifier(name) => name,
            TokenKind::Let => "let".to_string(),
            TokenKind::When => "when".to_string(),
            TokenKind::These => "these".to_string(),
            TokenKind::Didnt => "didnt".to_string(),
            TokenKind::Model => "model".to_string(),
            TokenKind::Collect => "collect".to_string(),
            TokenKind::Return => "return".to_string(),
            TokenKind::For => "for".to_string(),
            TokenKind::In => "in".to_string(),
            TokenKind::While => "while".to_string(),
            TokenKind::Break => "break".to_string(),
            TokenKind::Continue => "continue".to_string(),
            TokenKind::True => "true".to_string(),
            TokenKind::False => "false".to_string(),
            _ => return Err(self.error(message)),
        };
        self.advance();
        Ok(name)
    }

    fn parse_statement(&mut self) -> Result<Stmt, String> {
        self.chain_ops = 0;
        match self.peek_kind().clone() {
            TokenKind::Let => self.parse_let(),
            TokenKind::Tree => self.parse_tree(),
            TokenKind::When => self.parse_when(),
            TokenKind::Model => self.parse_model_decl(),
            TokenKind::Collect => self.parse_collect(),
            TokenKind::Return => self.parse_return(),
            TokenKind::For => self.parse_for(),
            TokenKind::While => self.parse_while(),
            TokenKind::Break => {
                self.advance();
                Ok(Stmt::Break)
            }
            TokenKind::Continue => {
                self.advance();
                Ok(Stmt::Continue)
            }
            TokenKind::Identifier(word)
                if (word == "of" || word == "from")
                    && matches!(self.peek_kind_at(1), TokenKind::Identifier(_))
                    && matches!(self.peek_kind_at(2), TokenKind::Collect) =>
            {
                self.parse_collect_from()
            }
            TokenKind::Identifier(word)
                if word == "dgen" && matches!(self.peek_kind_at(1), TokenKind::LBrace) =>
            {
                self.parse_dgen_decl()
            }
            TokenKind::Identifier(word)
                if (word == "of" || word == "from")
                    && matches!(self.peek_kind_at(1), TokenKind::Str(_)) =>
            {
                self.parse_import_from_file()
            }
            TokenKind::Identifier(word)
                if word == "test" && matches!(self.peek_kind_at(1), TokenKind::Str(_)) =>
            {
                self.parse_test_block()
            }
            TokenKind::Identifier(word)
                if word == "compiled" && matches!(self.peek_kind_at(1), TokenKind::LBrace) =>
            {
                self.parse_compiled_block()
            }
            TokenKind::Identifier(word)
                if word == "compiled" && matches!(self.peek_kind_at(1), TokenKind::LParen) =>
            {
                self.parse_compiled_call()
            }
            TokenKind::Identifier(word)
                if word == "trial" && matches!(self.peek_kind_at(1), TokenKind::LBrace) =>
            {
                self.parse_trial()
            }
            TokenKind::Identifier(word)
                if word == "launch" && matches!(self.peek_kind_at(1), TokenKind::LBrace) =>
            {
                self.parse_launch_block()
            }
            TokenKind::Identifier(word)
                if word == "launch"
                    && matches!(self.peek_kind_at(1), TokenKind::LParen)
                    && matches!(self.peek_kind_at(2), TokenKind::Str(_)) =>
            {
                self.parse_launch_source()
            }
            TokenKind::Identifier(word)
                if word == "assembly" && matches!(self.peek_kind_at(1), TokenKind::LBrace) =>
            {
                self.parse_assembly_block()
            }
            TokenKind::Lt => {
                if self.at_configs_start() {
                    self.parse_configs_block()
                } else {
                    Ok(Stmt::Expr(self.parse_expr()?))
                }
            }
            TokenKind::Identifier(word)
                if word == "export" && matches!(self.peek_kind_at(1), TokenKind::Str(_)) =>
            {
                self.advance(); // export
                match self.peek_kind().clone() {
                    TokenKind::Str(path) => {
                        self.advance();
                        Ok(Stmt::Export(path))
                    }
                    _ => unreachable!("el guard ya verificó el stringt"),
                }
            }
            TokenKind::Identifier(word)
                if word == "const"
                    && matches!(self.peek_kind_at(1), TokenKind::Identifier(_))
                    && matches!(self.peek_kind_at(2), TokenKind::Assign) =>
            {
                self.parse_const_decl()
            }
            TokenKind::Identifier(_) if matches!(self.peek_kind_at(1), TokenKind::Assign) => {
                self.parse_assign()
            }
            _ => Ok(Stmt::Expr(self.parse_expr()?)),
        }
    }

    fn parse_assign(&mut self) -> Result<Stmt, String> {
        let name = self.expect_identifier("se esperaba el nombre de la variable")?;
        self.expect(
            &TokenKind::Assign,
            "se esperaba '=' después del nombre de la variable",
        )?;
        let value = self.parse_expr()?;
        Ok(Stmt::Assign(name, value))
    }

    fn parse_for(&mut self) -> Result<Stmt, String> {
        self.advance(); // for
        let var =
            self.expect_identifier("se esperaba el nombre de la variable después de 'for'")?;
        self.expect(
            &TokenKind::In,
            "se esperaba 'in' después de la variable del bucle 'for'",
        )?;
        let first = self.parse_expr()?;
        // `for i in 0..5` (rango) o `for x in lista` (iterable).
        if self.consume_if(&TokenKind::DotDot) {
            let end = self.parse_expr()?;
            // `for i in 0..10 step 2`: `step`/`paso` es contextual, no una
            // palabra reservada. Así `for step in 0..10` sigue funcionando.
            let step = if matches!(
                self.peek_kind(),
                TokenKind::Identifier(word) if word == "step" || word == "paso"
            ) {
                self.advance();
                Some(self.parse_expr()?)
            } else {
                None
            };
            let body = self.parse_block()?;
            return Ok(Stmt::For {
                var,
                start: first,
                end,
                step,
                body,
            });
        }
        let body = self.parse_block()?;
        Ok(Stmt::ForEach {
            var,
            iterable: first,
            body,
        })
    }

    fn parse_while(&mut self) -> Result<Stmt, String> {
        self.advance(); // while
        let cond = self.parse_expr()?;
        let body = self.parse_block()?;
        Ok(Stmt::While { cond, body })
    }

    fn parse_collect(&mut self) -> Result<Stmt, String> {
        self.advance(); // collect
        let name = match self.peek_kind().clone() {
            TokenKind::Identifier(name) => {
                self.advance();
                name
            }
            TokenKind::Str(name) => {
                self.advance();
                name
            }
            _ => {
                return Err(self.error("se esperaba el nombre de la librería después de 'collect'"))
            }
        };
        // `collect <lib> alias <corto>` (o `as <corto>`), estilo Python.
        // `alias`/`as` son identificadores contextuales: solo abren la
        // cláusula si sigue un nombre; `alias = 5` a secas no se consume.
        let alias = match self.peek_kind().clone() {
            TokenKind::Identifier(word) if word == "alias" || word == "as" => {
                match self.peek_kind_at(1).clone() {
                    TokenKind::Identifier(alias_name) => {
                        self.advance();
                        self.advance();
                        Some(alias_name)
                    }
                    TokenKind::Assign => None,
                    _ => {
                        self.advance();
                        return Err(
                            self.error("se esperaba el nombre del alias después de 'alias'")
                        );
                    }
                }
            }
            _ => None,
        };
        Ok(Stmt::Collect { name, alias })
    }

    /// `of <librería> collect <miembro>[, <miembro>...]` (alias
    /// `from`): importa miembros sueltos sin prefijo, estilo Python
    /// `from ... import ...`. `of`/`from` son contextuales: el parser
    /// solo entra acá si sigue `<identificador> collect`, así que
    /// siguen valiendo como nombres de variable en cualquier otro uso.
    fn parse_collect_from(&mut self) -> Result<Stmt, String> {
        self.advance(); // of | from
        let library = self.expect_identifier(
            "se esperaba el nombre de la librería después de 'of' (ej.: of hugging_face collect dataset)",
        )?;
        self.expect(
            &TokenKind::Collect,
            "se esperaba 'collect' después de la librería (ej.: of hugging_face collect dataset)",
        )?;
        // Comodín: `of <lib> collect *` importa todos los miembros.
        if self.consume_if(&TokenKind::Star) {
            match self.peek_kind().clone() {
                TokenKind::Identifier(word) if word == "alias" || word == "as" => {
                    return Err(self.error(
                        "el comodín '*' no admite 'alias'; importá miembros puntuales (ej.: of time collect sleep alias dorminar)",
                    ));
                }
                _ => {}
            }
            return Ok(Stmt::CollectFrom {
                library,
                wildcard: true,
                members: Vec::new(),
            });
        }
        let mut members = vec![self.parse_collect_from_member()?];
        while self.consume_if(&TokenKind::Comma) {
            members.push(self.parse_collect_from_member()?);
        }
        Ok(Stmt::CollectFrom {
            library,
            wildcard: false,
            members,
        })
    }

    /// Un miembro del `of ... collect`, con su `alias <nombre>`
    /// opcional (o `as <nombre>`), igual que en `collect <lib> alias x`:
    /// `of time collect sleep alias dorminar`.
    fn parse_collect_from_member(&mut self) -> Result<(String, Option<String>), String> {
        let member = self.expect_member_name(
            "se esperaba el nombre de un miembro a importar después de 'collect'",
        )?;
        let alias = match self.peek_kind().clone() {
            TokenKind::Identifier(word) if word == "alias" || word == "as" => {
                match self.peek_kind_at(1).clone() {
                    TokenKind::Identifier(alias_name) => {
                        self.advance();
                        self.advance();
                        Some(alias_name)
                    }
                    TokenKind::Assign => None,
                    _ => {
                        self.advance();
                        return Err(
                            self.error("se esperaba el nombre del alias después de 'alias'")
                        );
                    }
                }
            }
            _ => None,
        };
        Ok((member, alias))
    }

    /// `of "archivo.tlang" export fn1, fn2 alias x`: importa funciones
    /// puntuales desde un archivo hermano (sin ejecutar el resto).
    fn parse_import_from_file(&mut self) -> Result<Stmt, String> {
        self.advance(); // of | from
        let path = match self.peek_kind().clone() {
            TokenKind::Str(s) => {
                self.advance();
                s
            }
            _ => {
                return Err(self.error(
                    "se esperaba la ruta del archivo entre comillas (ej.: of \"main.tlang\" export main)",
                ));
            }
        };
        let kw = self.expect_identifier(
            "se esperaba 'export' después de la ruta (ej.: of \"main.tlang\" export main)",
        )?;
        if kw != "export" {
            return Err(self.error(&format!(
                "se esperaba 'export' después de la ruta, pero se obtuvo '{}'",
                kw
            )));
        }
        let mut members = vec![self.parse_collect_from_member()?];
        while self.consume_if(&TokenKind::Comma) {
            members.push(self.parse_collect_from_member()?);
        }
        Ok(Stmt::ImportFromFile { path, members })
    }

    /// `test "nombre" { ... }`: bloque de test inline. Al correr el
    /// archivo normalmente solo se registra (no ejecuta); con
    /// `tensorlang test <archivo>` cada bloque corre aislado y se
    /// reporta PASS/FAIL.
    fn parse_test_block(&mut self) -> Result<Stmt, String> {
        self.advance(); // test
        let name = match self.peek_kind().clone() {
            TokenKind::Str(s) => {
                self.advance();
                s
            }
            _ => {
                return Err(self.error(
                    "se esperaba el nombre del test como stringt (ej.: test \"suma\" { ... })",
                ));
            }
        };
        let body = self.parse_block()?;
        Ok(Stmt::TestBlock { name, body })
    }

    /// `const NOMBRE = valor`: como `let`, pero el nombre queda fijo
    /// (reasignar o redeclarar con `let` es error en runtime).
    /// Contextual: `const` solo abre esto si sigue `<nombre> =`.
    fn parse_const_decl(&mut self) -> Result<Stmt, String> {
        self.advance(); // const
        let name =
            self.expect_identifier("se esperaba el nombre de la constante después de 'const'")?;
        self.expect(
            &TokenKind::Assign,
            "se esperaba '=' después del nombre de la constante",
        )?;
        let value = self.parse_expr()?;
        Ok(Stmt::ConstDecl { name, value })
    }

    /// `<<configs>>` … `<<end>>`: bloque de configuración para la CLI
    /// (y el REPL): adentro van secciones como `/environment`.
    /// Contextual: solo abre con la secuencia exacta `<<configs>>`.
    fn at_configs_start(&self) -> bool {
        matches!(self.peek_kind_at(0), TokenKind::Lt)
            && matches!(self.peek_kind_at(1), TokenKind::Lt)
            && matches!(self.peek_kind_at(2), TokenKind::Identifier(w) if w == "configs")
            && matches!(self.peek_kind_at(3), TokenKind::Gt)
            && matches!(self.peek_kind_at(4), TokenKind::Gt)
    }

    fn at_configs_end(&self) -> bool {
        // `<end>` es un único token del lexer (TokenKind::End), así
        // que `<<end>>` son 3 tokens: <, End, >.
        matches!(self.peek_kind_at(0), TokenKind::Lt)
            && matches!(self.peek_kind_at(1), TokenKind::End)
            && matches!(self.peek_kind_at(2), TokenKind::Gt)
    }

    fn parse_configs_block(&mut self) -> Result<Stmt, String> {
        for _ in 0..5 {
            self.advance(); // << configs >>
        }
        let mut sections: Vec<String> = Vec::new();
        loop {
            self.skip_semicolons();
            if self.at_configs_end() {
                for _ in 0..3 {
                    self.advance();
                }
                break;
            }
            if self.at_eof() {
                return Err(self.error("se esperaba '<<end>>' para cerrar configs"));
            }
            self.expect(
                &TokenKind::Slash,
                "se esperaba una sección de configs como /environment",
            )?;
            let raw =
                self.expect_identifier("se esperaba el nombre de la sección después de '/'")?;
            let normalized = match raw.as_str() {
                "environment" | "envoriment" | "entorno" => "environment".to_string(),
                other => {
                    return Err(self.error(&format!(
                        "sección de configs desconocida '/{}' (soportada: /environment)",
                        other
                    )));
                }
            };
            sections.push(normalized);
        }
        Ok(Stmt::ConfigsBlock { sections })
    }

    fn parse_let(&mut self) -> Result<Stmt, String> {
        self.advance(); // let
        let name = self
            .expect_identifier("se esperaba el nombre de la variable o función después de 'let'")?;

        // let f(a, b) { ... }
        if self.consume_if(&TokenKind::LParen) {
            let mut params: Vec<String> = Vec::new();
            if !self.is(&TokenKind::RParen) {
                loop {
                    let param = self.expect_identifier("se esperaba el nombre de un parámetro")?;
                    params.push(param);
                    if !self.consume_if(&TokenKind::Comma) {
                        break;
                    }
                }
            }
            self.expect(
                &TokenKind::RParen,
                "se esperaba ')' después de los parámetros",
            )?;
            let body = self.parse_block()?;
            return Ok(Stmt::FnDecl { name, params, body });
        }

        // `let f { ... }`: función sin parámetros, sin paréntesis.
        if self.is(&TokenKind::LBrace) {
            let body = self.parse_block()?;
            return Ok(Stmt::FnDecl {
                name,
                params: Vec::new(),
                body,
            });
        }

        let declared_type = if self.consume_if(&TokenKind::Colon) {
            let type_line = self.peek_line();
            let type_name = self.expect_identifier(
                "se esperaba un tipo después de ':' (number, decimal, stringt o tensor)",
            )?;
            if !matches!(
                type_name.as_str(),
                "number" | "decimal" | "stringt" | "tensor"
            ) {
                return Err(format!(
                    "Error en línea {}: tipo inválido '{}' (tipos válidos: number, decimal, stringt, tensor)",
                    type_line, type_name
                ));
            }
            Some(type_name)
        } else {
            None
        };

        self.expect(
            &TokenKind::Assign,
            "se esperaba '=' después del nombre de la variable",
        )?;
        let value = self.parse_expr()?;
        Ok(Stmt::Let {
            name,
            declared_type,
            value,
        })
    }

    /// Tipo válido en un contrato `tree` (los mismos que acepta
    /// `validate_type` para `let x: tipo`).
    fn expect_contract_type(&mut self, what: &str) -> Result<String, String> {
        if self.consume_if(&TokenKind::Colon) {
            let type_line = self.peek_line();
            let type_name = self.expect_identifier(what)?;
            if !matches!(
                type_name.as_str(),
                "number" | "decimal" | "stringt" | "bool" | "tensor" | "model" | "imagen"
            ) {
                return Err(format!(
                    "Error en línea {}: tipo inválido '{}' (tipos válidos: number, decimal, stringt, bool, tensor, model, imagen)",
                    type_line, type_name
                ));
            }
            Ok(type_name)
        } else {
            Err("sin tipo".to_string())
        }
    }

    /// `tree nombre(param[: tipo], ...) [-> tipo] { ... }`
    ///
    /// Árbol de contrato: lo que la función necesita recibir (tipos
    /// de parámetros) y lo que promete devolver (tipo de retorno).
    /// A diferencia de `let f(...)`, cada parámetro puede declarar
    /// su tipo y el retorno se promete con `-> tipo`.
    fn parse_tree(&mut self) -> Result<Stmt, String> {
        self.advance(); // tree
        let name =
            self.expect_identifier("se esperaba el nombre de la función después de 'tree'")?;
        self.expect(
            &TokenKind::LParen,
            "se esperaba '(' después del nombre en la declaración 'tree'",
        )?;
        let mut params: Vec<(String, Option<String>)> = Vec::new();
        if !self.is(&TokenKind::RParen) {
            loop {
                let param = self.expect_identifier("se esperaba el nombre de un parámetro")?;
                if params.iter().any(|(existing, _)| existing == &param) {
                    return Err(format!(
                        "Error en línea {}: parámetro repetido '{}' en 'tree {}'",
                        self.peek_line(),
                        param,
                        name
                    ));
                }
                let declared = if self.is(&TokenKind::Colon) {
                    Some(self.expect_contract_type(
                        "se esperaba un tipo después de ':' en el parámetro",
                    )?)
                } else {
                    None
                };
                params.push((param, declared));
                if !self.consume_if(&TokenKind::Comma) {
                    break;
                }
            }
        }
        self.expect(
            &TokenKind::RParen,
            "se esperaba ')' después de los parámetros",
        )?;
        let ret = if self.consume_if(&TokenKind::Arrow) {
            let type_line = self.peek_line();
            let type_name = self.expect_identifier("se esperaba un tipo después de '->'")?;
            if !matches!(
                type_name.as_str(),
                "number" | "decimal" | "stringt" | "bool" | "tensor" | "model" | "imagen"
            ) {
                return Err(format!(
                    "Error en línea {}: tipo inválido '{}' (tipos válidos: number, decimal, stringt, bool, tensor, model, imagen)",
                    type_line, type_name
                ));
            }
            Some(type_name)
        } else {
            None
        };
        let mut needs: Vec<Expr> = Vec::new();
        while self.consume_if(&TokenKind::Needs) {
            needs.push(self.parse_expr()?);
        }
        let gives = if self.consume_if(&TokenKind::Gives) {
            Some(Box::new(self.parse_expr()?))
        } else {
            None
        };
        let body = self.parse_block()?;
        Ok(Stmt::TreeDecl {
            name,
            params,
            ret,
            needs,
            gives,
            body,
        })
    }

    fn parse_when(&mut self) -> Result<Stmt, String> {
        self.advance(); // when
        let mut arms: Vec<(Expr, Vec<Stmt>)> = Vec::new();
        let cond = self.parse_expr()?;
        let body = self.parse_block()?;
        arms.push((cond, body));

        while self.consume_if(&TokenKind::These) {
            let cond = self.parse_expr()?;
            let body = self.parse_block()?;
            arms.push((cond, body));
        }

        let else_body = if self.consume_if(&TokenKind::Didnt) {
            Some(self.parse_block()?)
        } else {
            None
        };

        Ok(Stmt::When { arms, else_body })
    }

    fn parse_model_decl(&mut self) -> Result<Stmt, String> {
        self.advance(); // model
                        // `model.configs { ... }` / `model.general { ... }`: sección
                        // con nombre que convive adentro de model; sin punto es el
                        // `model { ... }` clásico (define model completo).
        let section = if self.consume_if(&TokenKind::Dot) {
            Some(self.expect_identifier(
                "se esperaba el nombre de la sección después de 'model.' (ej.: model.configs)",
            )?)
        } else {
            None
        };
        self.expect(&TokenKind::LBrace, "se esperaba '{' después de 'model'")?;

        let mut items: Vec<ModelItem> = Vec::new();
        loop {
            self.skip_semicolons();
            if self.consume_if(&TokenKind::RBrace) {
                break;
            }
            if self.at_eof() {
                return Err(self.error("se esperaba '}' para cerrar el modelo"));
            }
            // Fusión de sección: `model.configs()` como ítem suelto.
            if self.at_model_merge() {
                items.push(self.parse_model_merge()?);
                continue;
            }
            let field_name =
                self.expect_identifier("se esperaba el nombre de un campo del modelo")?;
            self.expect(
                &TokenKind::ColonAssign,
                "se esperaba ':=' después del nombre del campo",
            )?;
            let value = self.parse_expr()?;
            items.push(ModelItem::Field(field_name, value));
        }

        Ok(Stmt::ModelDecl { section, items })
    }

    /// ¿Arranca un merge `model.<sección>()`? Tokens:
    /// Model Dot Identifier LParen RParen.
    fn at_model_merge(&self) -> bool {
        matches!(self.peek_kind_at(0), TokenKind::Model)
            && matches!(self.peek_kind_at(1), TokenKind::Dot)
            && matches!(self.peek_kind_at(2), TokenKind::Identifier(_))
            && matches!(self.peek_kind_at(3), TokenKind::LParen)
            && matches!(self.peek_kind_at(4), TokenKind::RParen)
    }

    fn parse_model_merge(&mut self) -> Result<ModelItem, String> {
        self.advance(); // model
        self.advance(); // .
        let section = self.expect_identifier("se esperaba el nombre de la sección")?;
        self.advance(); // (
        self.advance(); // )
        Ok(ModelItem::Merge(section))
    }

    /// `dgen { campo := valor, ... }`: declaraciones independientes
    /// del modelo (nombres, formatos, etiquetas...). A diferencia de
    /// `model`, no lo lee ningún `constructors.*`: queda como un
    /// Model en la variable `dgen` para usar con `dgen.campo`.
    /// `dgen` es contextual: solo abre el bloque si sigue `{`.
    fn parse_dgen_decl(&mut self) -> Result<Stmt, String> {
        self.advance(); // dgen
        self.expect(&TokenKind::LBrace, "se esperaba '{' después de 'dgen'")?;

        let mut fields: Vec<(String, Expr)> = Vec::new();
        loop {
            self.skip_semicolons();
            if self.consume_if(&TokenKind::RBrace) {
                break;
            }
            if self.at_eof() {
                return Err(self.error("se esperaba '}' para cerrar dgen"));
            }
            let field_name =
                self.expect_identifier("se esperaba el nombre de una declaración en dgen")?;
            self.expect(
                &TokenKind::ColonAssign,
                "se esperaba ':=' después del nombre",
            )?;
            let value = self.parse_expr()?;
            fields.push((field_name, value));
        }

        Ok(Stmt::DgenDecl { fields })
    }

    /// `compiled { ... }`: bloque que pasa por la etapa de compilación
    /// (chequeos estáticos) y recién entonces se ejecuta. Contextual:
    /// `compiled` solo abre esto si sigue `{`.
    fn parse_compiled_block(&mut self) -> Result<Stmt, String> {
        self.advance(); // compiled
        let body = self.parse_block()?;
        Ok(Stmt::CompiledBlock { body })
    }

    /// `compiled(<expr>)`: compila y ejecuta una expresión (pensado
    /// para `compiled(main())`: fija a `main` como función compilada).
    fn parse_compiled_call(&mut self) -> Result<Stmt, String> {
        self.advance(); // compiled
        self.expect(&TokenKind::LParen, "se esperaba '(' después de 'compiled'")?;
        let expr = self.parse_expr()?;
        self.expect(
            &TokenKind::RParen,
            "se esperaba ')' después de la expresión de 'compiled'",
        )?;
        Ok(Stmt::CompiledCall { expr })
    }

    /// `launch { ... }`: ejecuta el bloque enseguida, en el scope
    /// actual (como el `exec` de Python pero con bloque). Contextual:
    /// `launch` solo abre esto si sigue `{`.
    fn parse_launch_block(&mut self) -> Result<Stmt, String> {
        self.advance(); // launch
        let body = self.parse_block()?;
        Ok(Stmt::LaunchBlock { body })
    }

    /// `launch("codigo")`: ejecuta el código del stringt (se parsea al
    /// correr). Contextual: solo con literal stringt entre paréntesis,
    /// para no pisar una función propia llamada `launch`.
    fn parse_launch_source(&mut self) -> Result<Stmt, String> {
        self.advance(); // launch
        self.expect(&TokenKind::LParen, "se esperaba '(' después de 'launch'")?;
        let expr = self.parse_expr()?;
        self.expect(
            &TokenKind::RParen,
            "se esperaba ')' después del código de 'launch'",
        )?;
        Ok(Stmt::LaunchSource { expr })
    }

    /// `trial { ... } [error ... { ... }]... [final { ... }]`:
    /// el `try` de TensorLang. Cada `error` puede ser pelado
    /// (atrapa todo), con categoría (`error value`, `error name`,
    /// `error indexerror`, `error attribution`, `error nametype`,
    /// `error export`, `error collect`, `error all`), con variable
    /// (`error e {}` o `error value as e {}`) como el `except` de
    /// Python. `final` es el `finally`: corre siempre.
    fn parse_trial(&mut self) -> Result<Stmt, String> {
        self.advance(); // trial
        let body = self.parse_block()?;
        let mut handlers: Vec<crate::ast::ErrorHandler> = Vec::new();
        loop {
            self.skip_semicolons();
            if !matches!(self.peek_kind(), TokenKind::Identifier(w) if w == "error") {
                break;
            }
            self.advance(); // error
            let mut category: Option<String> = None;
            let mut bind: Option<String> = None;
            if !matches!(self.peek_kind(), TokenKind::LBrace) {
                let word = self
                    .expect_identifier("se esperaba la categoría del error, una variable, o '{'")?;
                if word == "as" {
                    bind = Some(
                        self.expect_identifier("se esperaba el nombre de la variable del error")?,
                    );
                } else if let Some(cat) = Self::error_category(&word) {
                    category = Some(cat.to_string());
                    if matches!(self.peek_kind(), TokenKind::Identifier(w) if w == "as") {
                        self.advance(); // as
                        bind =
                            Some(self.expect_identifier(
                                "se esperaba el nombre de la variable del error",
                            )?);
                    }
                } else {
                    // `error e {}`: atrapa todo y liga el mensaje en `e`.
                    bind = Some(word);
                }
            }
            let hbody = self.parse_block()?;
            handlers.push(crate::ast::ErrorHandler {
                category,
                bind,
                body: hbody,
            });
        }
        let final_body = if matches!(self.peek_kind(), TokenKind::Identifier(w) if w == "final") {
            self.advance(); // final
            Some(self.parse_block()?)
        } else {
            None
        };
        Ok(Stmt::Trial {
            body,
            handlers,
            final_body,
        })
    }

    /// Categorías de `error` aceptadas (normaliza alias y mayúsculas
    /// a su forma canónica). Además de las genéricas históricas
    /// (`value`, `nametype`, `name`, `indexerror`, `attribution`,
    /// `export`, `collect`, `all`), se aceptan los nombres finos de
    /// la taxonomía de errores (BadValue, ZeroFault, ShapeMismatch,
    /// FileMissing, BrokenSyntax, NativeCrash…): se escriben tal
    /// cual, sin importar mayúsculas/minúsculas.
    fn error_category(word: &str) -> Option<&'static str> {
        match word.to_lowercase().as_str() {
            "value" | "valor" => Some("value"),
            "nametype" | "type" | "tipo" => Some("nametype"),
            "name" | "nombre" => Some("name"),
            "indexerror" | "index" => Some("indexerror"),
            "attribution" | "atribution" | "attribute" | "atribucion" | "atribución" => {
                Some("attribution")
            }
            "export" => Some("export"),
            "collect" => Some("collect"),
            "all" | "todo" => Some("all"),
            "badvalue" => Some("BadValue"),
            "wrongtype" => Some("WrongType"),
            "lostname" => Some("LostName"),
            "ghostvariable" => Some("GhostVariable"),
            "badindex" => Some("BadIndex"),
            "missingkey" => Some("MissingKey"),
            "zerofault" => Some("ZeroFault"),
            "overflowfault" => Some("OverflowFault"),
            "underflowfault" => Some("UnderflowFault"),
            "deeprecursion" => Some("DeepRecursion"),
            "stackcollapse" => Some("StackCollapse"),
            "memorycollapse" => Some("MemoryCollapse"),
            "resourceleak" => Some("ResourceLeak"),
            "brokensyntax" => Some("BrokenSyntax"),
            "indentfault" => Some("IndentFault"),
            "unknownsymbol" => Some("UnknownSymbol"),
            "symbolconflict" => Some("SymbolConflict"),
            "unboundsymbol" => Some("UnboundSymbol"),
            "invalidscope" => Some("InvalidScope"),
            "typecollision" => Some("TypeCollision"),
            "compilefault" => Some("CompileFault"),
            "linkfailure" => Some("LinkFailure"),
            "targetmismatch" => Some("TargetMismatch"),
            "assemblyfault" => Some("AssemblyFault"),
            "shapemismatch" => Some("ShapeMismatch"),
            "tensorcorruption" => Some("TensorCorruption"),
            "dtypecollision" => Some("DTypeCollision"),
            "gradientcollapse" => Some("GradientCollapse"),
            "gradientmissing" => Some("GradientMissing"),
            "graphbroken" => Some("GraphBroken"),
            "graphcycle" => Some("GraphCycle"),
            "modelcollapse" => Some("ModelCollapse"),
            "weightcorruption" => Some("WeightCorruption"),
            "optimizerfailure" => Some("OptimizerFailure"),
            "convergencefailure" => Some("ConvergenceFailure"),
            "datasetcorruption" => Some("DatasetCorruption"),
            "batchmismatch" => Some("BatchMismatch"),
            "numericalinstability" => Some("NumericalInstability"),
            "precisionloss" => Some("PrecisionLoss"),
            "devicelost" => Some("DeviceLost"),
            "devicemismatch" => Some("DeviceMismatch"),
            "kernelfailure" => Some("KernelFailure"),
            "bufferoverflow" => Some("BufferOverflow"),
            "memoryalignment" => Some("MemoryAlignment"),
            "executiontimeout" => Some("ExecutionTimeout"),
            "parallelconflict" => Some("ParallelConflict"),
            "threadcollision" => Some("ThreadCollision"),
            "deadexecution" => Some("DeadExecution"),
            "backendfailure" => Some("BackendFailure"),
            "filemissing" => Some("FileMissing"),
            "filelocked" => Some("FileLocked"),
            "filedamaged" => Some("FileDamaged"),
            "modulemissing" => Some("ModuleMissing"),
            "moduleconflict" => Some("ModuleConflict"),
            "importfailure" => Some("ImportFailure"),
            "formatmismatch" => Some("FormatMismatch"),
            "permissiondenied" => Some("PermissionDenied"),
            "realitycheck" => Some("RealityCheck"),
            "impossibleoperation" => Some("ImpossibleOperation"),
            "stateviolation" => Some("StateViolation"),
            "invariantbroken" => Some("InvariantBroken"),
            "unexpectedstate" => Some("UnexpectedState"),
            "unreachablecode" => Some("UnreachableCode"),
            "executionparadox" => Some("ExecutionParadox"),
            "nativecrash" => Some("NativeCrash"),
            _ => None,
        }
    }

    /// `assembly { ... }`: instrucciones tipo ensamblador (mov, add,
    /// sub, print) sobre registros rax/rbx/rcx/rdx. Esto NO compila:
    /// se ensambla (cada instrucción pasa a su forma ejecutable).
    fn parse_assembly_block(&mut self) -> Result<Stmt, String> {
        self.advance(); // assembly
        self.expect(&TokenKind::LBrace, "se esperaba '{' después de 'assembly'")?;

        let mut instrs: Vec<AssemblyInstr> = Vec::new();
        loop {
            self.skip_semicolons();
            if self.consume_if(&TokenKind::RBrace) {
                break;
            }
            if self.at_eof() {
                return Err(self.error("se esperaba '}' para cerrar assembly"));
            }
            let mnemonic = self.expect_identifier(
                "se esperaba una instrucción de ensamblador (mov, add, sub, print)",
            )?;
            match mnemonic.as_str() {
                "mov" | "add" | "sub" => {
                    let reg = self.expect_assembly_register()?;
                    self.expect(
                        &TokenKind::Comma,
                        "se esperaba ',' entre el registro y el operando",
                    )?;
                    let operand = self.parse_assembly_operand()?;
                    instrs.push(match mnemonic.as_str() {
                        "mov" => AssemblyInstr::Mov(reg, operand),
                        "add" => AssemblyInstr::Add(reg, operand),
                        _ => AssemblyInstr::Sub(reg, operand),
                    });
                }
                "print" => {
                    let reg = self.expect_assembly_register()?;
                    instrs.push(AssemblyInstr::Print(reg));
                }
                other => {
                    return Err(self.error(&format!(
                        "instrucción de ensamblador desconocida '{}' (mov, add, sub, print)",
                        other
                    )));
                }
            }
        }

        Ok(Stmt::AssemblyBlock { instrs })
    }

    fn expect_assembly_register(&mut self) -> Result<String, String> {
        let name = self.expect_identifier("se esperaba un registro (rax, rbx, rcx, rdx)")?;
        if matches!(name.as_str(), "rax" | "rbx" | "rcx" | "rdx") {
            Ok(name)
        } else {
            Err(self.error(&format!(
                "registro desconocido '{}' (rax, rbx, rcx, rdx)",
                name
            )))
        }
    }

    fn parse_assembly_operand(&mut self) -> Result<AssemblyOperand, String> {
        let negative = self.consume_if(&TokenKind::Minus);
        match self.peek_kind().clone() {
            TokenKind::Number(n) => {
                self.advance();
                Ok(AssemblyOperand::Imm(if negative { -n } else { n }))
            }
            TokenKind::Decimal(_) => {
                Err(self.error("el inmediato de assembly debe ser un entero (sin decimales)"))
            }
            TokenKind::Identifier(_) => {
                if negative {
                    return Err(self.error("un registro no puede llevar signo '-'"));
                }
                Ok(AssemblyOperand::Reg(self.expect_assembly_register()?))
            }
            _ => {
                Err(self
                    .error("se esperaba un inmediato entero o un registro (rax, rbx, rcx, rdx)"))
            }
        }
    }

    /// Parte un template `i"..."` en texto literal y expresiones
    /// entre `[...]`. `[[` es un corchete literal. Cada expresión se
    /// sub-parsea con el parser real (tokenize + parse_expr).
    fn parse_interp_str(&self, template: &str) -> Result<Expr, String> {
        let bytes = template.as_bytes();
        let mut parts: Vec<InterpPart> = Vec::new();
        let mut lit = String::new();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'[' {
                if bytes.get(i + 1) == Some(&b'[') {
                    lit.push('[');
                    i += 2;
                    continue;
                }
                // Buscar el `]` que cierra (respetando anidados y strings).
                let start = i + 1;
                let mut depth = 1usize;
                let mut j = start;
                let mut in_str = false;
                while j < bytes.len() {
                    let c = bytes[j];
                    if in_str {
                        if c == b'"' {
                            in_str = false;
                        }
                    } else if c == b'"' {
                        in_str = true;
                    } else if c == b'[' {
                        depth += 1;
                    } else if c == b']' {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    j += 1;
                }
                if depth != 0 {
                    return Err(self.error(
                        "corchete '[' sin cerrar en string interpolado i\"...\" (falta ']')",
                    ));
                }
                if !lit.is_empty() {
                    parts.push(InterpPart::Lit(std::mem::take(&mut lit)));
                }
                parts.push(self.parse_interp_part(&template[start..j])?);
                i = j + 1;
            } else {
                let ch_len = template[i..].chars().next().unwrap().len_utf8();
                lit.push_str(&template[i..i + ch_len]);
                i += ch_len;
            }
        }
        if !lit.is_empty() || parts.is_empty() {
            parts.push(InterpPart::Lit(lit));
        }
        Ok(Expr::InterpStr(parts))
    }

    /// Una parte `[expr]` o `[expr:.Nf]` ya extraída del template.
    fn parse_interp_part(&self, inner: &str) -> Result<InterpPart, String> {
        let (expr_src, decimals) = split_interp_spec(inner).map_err(|e| self.error(&e))?;
        let tokens = crate::lexer::tokenize(expr_src)
            .map_err(|e| self.error(&format!("expresión inválida en interpolación: {}", e)))?;
        let mut sub = Parser::new(tokens);
        let expr = sub
            .parse_expr()
            .map_err(|e| self.error(&format!("expresión inválida en interpolación: {}", e)))?;
        if !sub.at_eof() {
            return Err(self.error(&format!(
                "expresión inválida en interpolación: '{}' (sobra texto después de la expresión)",
                expr_src.trim()
            )));
        }
        Ok(InterpPart::Value(expr, decimals))
    }

    fn parse_return(&mut self) -> Result<Stmt, String> {
        self.advance(); // return
        let value = self.parse_expr()?;
        Ok(Stmt::Return(value))
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, String> {
        self.enter_depth()?;
        let result = self.parse_block_inner();
        self.leave_depth();
        result
    }

    fn parse_block_inner(&mut self) -> Result<Vec<Stmt>, String> {
        self.expect(&TokenKind::LBrace, "se esperaba '{'")?;
        let mut stmts: Vec<Stmt> = Vec::new();
        loop {
            self.skip_semicolons();
            if self.consume_if(&TokenKind::RBrace) {
                break;
            }
            if self.at_eof() {
                return Err(self.error("se esperaba '}' para cerrar el bloque"));
            }
            stmts.push(self.parse_statement()?);
        }
        Ok(stmts)
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        self.enter_depth()?;
        let result = self.parse_or();
        self.leave_depth();
        result
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_and()?;
        while self.consume_if(&TokenKind::OrOr) {
            self.bump_expr_chain()?;
            let right = self.parse_and()?;
            left = Expr::Binary(Box::new(left), BinOp::Or, Box::new(right));
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_equality()?;
        while self.consume_if(&TokenKind::AndAnd) {
            self.bump_expr_chain()?;
            let right = self.parse_equality()?;
            left = Expr::Binary(Box::new(left), BinOp::And, Box::new(right));
        }
        Ok(left)
    }

    fn parse_equality(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_comparison()?;
        while matches!(self.peek_kind(), TokenKind::EqEq | TokenKind::NotEq) {
            let op = match self.peek_kind().clone() {
                TokenKind::EqEq => BinOp::Eq,
                _ => BinOp::Ne,
            };
            self.advance();
            self.bump_expr_chain()?;
            let right = self.parse_comparison()?;
            left = Expr::Binary(Box::new(left), op, Box::new(right));
        }
        Ok(left)
    }

    fn parse_comparison(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_additive()?;
        while matches!(
            self.peek_kind(),
            TokenKind::Lt | TokenKind::Gt | TokenKind::Le | TokenKind::Ge
        ) {
            // `<<configs>>` tras una expresión es una sentencia nueva,
            // no el operador `<` dos veces: cortar acá.
            if matches!(self.peek_kind(), TokenKind::Lt) && self.at_configs_start() {
                break;
            }
            let op = match self.peek_kind().clone() {
                TokenKind::Lt => BinOp::Lt,
                TokenKind::Gt => BinOp::Gt,
                TokenKind::Le => BinOp::Le,
                _ => BinOp::Ge,
            };
            self.advance();
            self.bump_expr_chain()?;
            let right = self.parse_additive()?;
            left = Expr::Binary(Box::new(left), op, Box::new(right));
        }
        Ok(left)
    }

    fn parse_additive(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_multiplicative()?;
        while matches!(self.peek_kind(), TokenKind::Plus | TokenKind::Minus) {
            let op = match self.peek_kind().clone() {
                TokenKind::Plus => BinOp::Add,
                _ => BinOp::Sub,
            };
            self.advance();
            self.bump_expr_chain()?;
            let right = self.parse_multiplicative()?;
            left = Expr::Binary(Box::new(left), op, Box::new(right));
        }
        Ok(left)
    }

    fn parse_multiplicative(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_unary()?;
        while matches!(
            self.peek_kind(),
            TokenKind::Star | TokenKind::Slash | TokenKind::Percent | TokenKind::At
        ) {
            let op = match self.peek_kind().clone() {
                TokenKind::Star => BinOp::Mul,
                TokenKind::Slash => BinOp::Div,
                TokenKind::At => BinOp::MatMul,
                _ => BinOp::Mod,
            };
            self.advance();
            self.bump_expr_chain()?;
            let right = self.parse_unary()?;
            left = Expr::Binary(Box::new(left), op, Box::new(right));
        }
        Ok(left)
    }

    fn parse_power(&mut self) -> Result<Expr, String> {
        let base = self.parse_primary()?;
        if self.consume_if(&TokenKind::Pow) {
            self.bump_expr_chain()?;
            let exponent = self.parse_unary()?;
            Ok(Expr::Binary(Box::new(base), BinOp::Pow, Box::new(exponent)))
        } else {
            Ok(base)
        }
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        self.enter_depth()?;
        let result = if self.consume_if(&TokenKind::Minus) {
            self.bump_expr_chain().and_then(|_| {
                self.parse_unary()
                    .map(|expr| Expr::Unary(UnOp::Neg, Box::new(expr)))
            })
        } else if self.consume_if(&TokenKind::Bang) {
            self.bump_expr_chain().and_then(|_| {
                self.parse_unary()
                    .map(|expr| Expr::Unary(UnOp::Not, Box::new(expr)))
            })
        } else {
            self.parse_power()
        };
        self.leave_depth();
        result
    }

    fn parse_atom(&mut self) -> Result<Expr, String> {
        match self.peek_kind().clone() {
            TokenKind::Number(value) => {
                self.advance();
                Ok(Expr::Number(value))
            }
            TokenKind::Decimal(value) => {
                self.advance();
                Ok(Expr::Decimal(value))
            }
            TokenKind::Str(value) => {
                self.advance();
                Ok(Expr::Str(value))
            }
            TokenKind::True => {
                self.advance();
                Ok(Expr::Bool(true))
            }
            TokenKind::False => {
                self.advance();
                Ok(Expr::Bool(false))
            }
            TokenKind::Model => {
                // `model` also names the declared model value: write(model)
                self.advance();
                Ok(Expr::Var("model".to_string()))
            }
            TokenKind::Identifier(name) => {
                self.advance();
                // Interpolación: `i"..."` (la `i` pegada al string).
                // Solo aplica cuando sigue un stringt; una variable
                // llamada `i` en cualquier otro contexto sigue igual.
                if name == "i" {
                    if let TokenKind::Str(template) = self.peek_kind().clone() {
                        self.advance();
                        return self.parse_interp_str(&template);
                    }
                }
                if self.consume_if(&TokenKind::LParen) {
                    // `open(ruta, r)`, `open(ruta, rb+)`, etc.: el segundo
                    // argumento puede ser un modo sin comillas. Las formas
                    // con stringt (`open(ruta, "r")`) o variables siguen
                    // funcionando como expresiones normales.
                    let args = if name == "open" {
                        self.parse_open_arguments()?
                    } else {
                        self.parse_arguments()?
                    };
                    Ok(Expr::Call(name, args))
                } else {
                    Ok(Expr::Var(name))
                }
            }
            TokenKind::LBracket => {
                self.advance();
                if self.is(&TokenKind::RBracket) {
                    self.advance();
                    return Ok(Expr::Array(Vec::new()));
                }
                let first = self.parse_expr()?;
                if matches!(self.peek_kind(), TokenKind::For) {
                    // Comprehension: [valor for x in it (if c) (for y in it2 ...)]
                    let mut gens: Vec<CompGen> = Vec::new();
                    while matches!(self.peek_kind(), TokenKind::For) {
                        self.advance(); // for
                        let var = self.expect_identifier(
                            "se esperaba el nombre de la variable del 'for' en la comprehension",
                        )?;
                        self.expect(
                            &TokenKind::In,
                            "se esperaba 'in' después de la variable (ej.: [x * 2 for x in xs])",
                        )?;
                        let iterable = self.parse_expr()?;
                        gens.push(CompGen::For(var, Box::new(iterable)));
                        while matches!(self.peek_kind(), TokenKind::Identifier(w) if w == "if") {
                            self.advance();
                            gens.push(CompGen::If(Box::new(self.parse_expr()?)));
                        }
                    }
                    self.expect(
                        &TokenKind::RBracket,
                        "se esperaba ']' para cerrar la comprehension",
                    )?;
                    return Ok(Expr::Comprehension {
                        value: Box::new(first),
                        gens,
                    });
                }
                let mut elements: Vec<Expr> = vec![first];
                while self.consume_if(&TokenKind::Comma) {
                    if self.is(&TokenKind::RBracket) {
                        break;
                    }
                    elements.push(self.parse_expr()?);
                }
                self.expect(
                    &TokenKind::RBracket,
                    "se esperaba ']' para cerrar el literal tensor",
                )?;
                Ok(Expr::Array(elements))
            }
            TokenKind::LBrace => {
                // Diccionario literal: `{ clave := valor, ... }` →
                // un Model inline (el equivalente en expresión de los
                // bloques model{}/dgen{}). Coma final opcional.
                self.advance();
                let mut fields: Vec<(String, Expr)> = Vec::new();
                loop {
                    self.skip_semicolons();
                    if self.consume_if(&TokenKind::RBrace) {
                        break;
                    }
                    if self.at_eof() {
                        return Err(self.error("se esperaba '}' para cerrar el diccionario"));
                    }
                    let field_name = self
                        .expect_member_name("se esperaba el nombre de un campo del diccionario")?;
                    self.expect(
                        &TokenKind::ColonAssign,
                        "se esperaba ':=' después del nombre del campo",
                    )?;
                    let value = self.parse_expr()?;
                    fields.push((field_name, value));
                    self.consume_if(&TokenKind::Comma);
                }
                Ok(Expr::ModelLit(fields))
            }
            TokenKind::LParen => {
                self.advance();
                let expr = self.parse_expr()?;
                self.expect(
                    &TokenKind::RParen,
                    "se esperaba ')' para cerrar la expresión",
                )?;
                Ok(expr)
            }
            _ => Err(self.error("se esperaba una expresión")),
        }
    }

    fn parse_arguments(&mut self) -> Result<Vec<Expr>, String> {
        let mut args: Vec<Expr> = Vec::new();
        if !self.is(&TokenKind::RParen) {
            loop {
                args.push(self.parse_expr()?);
                if !self.consume_if(&TokenKind::Comma) {
                    break;
                }
            }
        }
        self.expect(
            &TokenKind::RParen,
            "se esperaba ')' después de los argumentos",
        )?;
        Ok(args)
    }

    fn parse_open_arguments(&mut self) -> Result<Vec<Expr>, String> {
        let mut args: Vec<Expr> = Vec::new();
        if !self.is(&TokenKind::RParen) {
            loop {
                if args.len() == 1 {
                    match self.try_parse_bare_mode()? {
                        Some(mode) => args.push(mode),
                        None => args.push(self.parse_expr()?),
                    }
                } else {
                    args.push(self.parse_expr()?);
                }
                if !self.consume_if(&TokenKind::Comma) {
                    break;
                }
            }
        }
        self.expect(
            &TokenKind::RParen,
            "se esperaba ')' después de los argumentos",
        )?;
        Ok(args)
    }

    /// Reconoce un modo sin comillas como segundo argumento de `open`:
    /// `r`, `rb`, `r+`, `rb+`, `w+b`, etc. Solo consume tokens si el modo
    /// ocupa todo el argumento (le sigue `,` o `)`).
    fn try_parse_bare_mode(&mut self) -> Result<Option<Expr>, String> {
        let first = self.peek_kind().clone();
        let second = self.peek_kind_at(1).clone();
        let third = self.peek_kind_at(2).clone();
        let fourth = self.peek_kind_at(3).clone();
        let is_delimiter = |kind: &TokenKind| matches!(kind, TokenKind::Comma | TokenKind::RParen);
        let word = match first {
            TokenKind::Identifier(word) => word,
            _ => return Ok(None),
        };
        if is_delimiter(&second) && is_mode_word(&word) {
            self.advance();
            return Ok(Some(Expr::Str(word)));
        }
        if second == TokenKind::Plus && is_mode_word(&word) && is_delimiter(&third) {
            self.advance();
            self.advance();
            return Ok(Some(Expr::Str(format!("{}+", word))));
        }
        if second == TokenKind::Plus && is_base_mode_word(&word) {
            if let TokenKind::Identifier(modifier) = &third {
                if (modifier == "b" || modifier == "t") && is_delimiter(&fourth) {
                    self.advance();
                    self.advance();
                    self.advance();
                    return Ok(Some(Expr::Str(format!("{}+{}", word, modifier))));
                }
            }
        }
        Ok(None)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_atom()?;
        loop {
            if self.consume_if(&TokenKind::Dot) {
                self.bump_expr_chain()?;
                let member = self.expect_member_name("se esperaba un nombre después de '.'")?;
                if self.consume_if(&TokenKind::LParen) {
                    let mut args: Vec<Expr> = Vec::new();
                    if !self.is(&TokenKind::RParen) {
                        loop {
                            // `live.on(video, buffer=60)`: argumento nombrado
                            // solo para `.on(...)`, se vuelve el model de
                            // opciones {buffer := 60}.
                            let arg = if member == "on"
                                && matches!(self.peek_kind(), TokenKind::Identifier(w) if w == "buffer")
                                && matches!(self.peek_kind_at(1), TokenKind::Assign)
                            {
                                self.advance(); // buffer
                                self.advance(); // =
                                let value = self.parse_expr()?;
                                Expr::ModelLit(vec![("buffer".to_string(), value)])
                            } else {
                                self.parse_expr()?
                            };
                            args.push(arg);
                            if !self.consume_if(&TokenKind::Comma) {
                                break;
                            }
                        }
                    }
                    self.expect(
                        &TokenKind::RParen,
                        "se esperaba ')' después de los argumentos",
                    )?;
                    expr = Expr::MethodCall(Box::new(expr), member, args);
                } else {
                    expr = Expr::Member(Box::new(expr), member);
                }
            } else if self.consume_if(&TokenKind::LBracket) {
                self.bump_expr_chain()?;
                let mut parts: Vec<IndexArg> = Vec::new();
                if !self.is(&TokenKind::RBracket) {
                    loop {
                        if self.consume_if(&TokenKind::Colon) {
                            let end = if self.is(&TokenKind::Comma)
                                || self.is(&TokenKind::RBracket)
                                || self.is(&TokenKind::Colon)
                            {
                                None
                            } else {
                                Some(Box::new(self.parse_expr()?))
                            };
                            let step = if self.consume_if(&TokenKind::Colon) {
                                if self.is(&TokenKind::Comma) || self.is(&TokenKind::RBracket) {
                                    None
                                } else {
                                    Some(Box::new(self.parse_expr()?))
                                }
                            } else {
                                None
                            };
                            parts.push(IndexArg::Slice(None, end, step));
                        } else {
                            let first = self.parse_expr()?;
                            if self.consume_if(&TokenKind::Colon) {
                                let end = if self.is(&TokenKind::Comma)
                                    || self.is(&TokenKind::RBracket)
                                    || self.is(&TokenKind::Colon)
                                {
                                    None
                                } else {
                                    Some(Box::new(self.parse_expr()?))
                                };
                                let step = if self.consume_if(&TokenKind::Colon) {
                                    if self.is(&TokenKind::Comma) || self.is(&TokenKind::RBracket) {
                                        None
                                    } else {
                                        Some(Box::new(self.parse_expr()?))
                                    }
                                } else {
                                    None
                                };
                                parts.push(IndexArg::Slice(Some(Box::new(first)), end, step));
                            } else {
                                parts.push(IndexArg::Single(first));
                            }
                        }
                        if !self.consume_if(&TokenKind::Comma) {
                            break;
                        }
                    }
                }
                if parts.is_empty() {
                    return Err(self.error("se esperaba un índice dentro de '[]'"));
                }
                self.expect(
                    &TokenKind::RBracket,
                    "se esperaba ']' después de los índices",
                )?;
                expr = Expr::Index(Box::new(expr), parts);
            } else {
                break;
            }
        }
        Ok(expr)
    }
}

/// Base de un modo de archivo sin modificadores: `r`, `w`, `a` o `x`.
fn is_base_mode_word(word: &str) -> bool {
    matches!(word, "r" | "w" | "a" | "x")
}

/// Modo sin `+` que se puede escribir sin comillas: base y, opcionalmente,
/// un modificador de tipo (`b` o `t`), por ejemplo `r`, `rb` o `wt`.
fn is_mode_word(word: &str) -> bool {
    let mut chars = word.chars();
    let Some(base) = chars.next() else {
        return false;
    };
    if !matches!(base, 'r' | 'w' | 'a' | 'x') {
        return false;
    }
    match chars.next() {
        None => true,
        Some('b' | 't') => chars.next().is_none(),
        Some(_) => false,
    }
}
