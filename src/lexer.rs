#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub line: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    Identifier(String),
    Number(i64),
    Decimal(f64),
    Str(String),
    Let,
    Tree,
    Needs,
    Gives,
    When,
    These,
    Didnt,
    Model,
    Collect,
    Return,
    For,
    In,
    While,
    Break,
    Continue,
    True,
    False,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Dot,
    DotDot,
    Colon,
    ColonAssign,
    Arrow,
    Assign,
    EqEq,
    NotEq,
    Lt,
    Gt,
    Le,
    Ge,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Pow,
    At,
    AndAnd,
    OrOr,
    Bang,
    End,
    Semicolon,
    Eof,
}

pub fn tokenize(src: &str) -> Result<Vec<Token>, String> {
    let chars: Vec<char> = src.chars().collect();
    let mut tokens: Vec<Token> = Vec::new();
    let mut i: usize = 0;
    let mut line: usize = 1;

    // Shebang al inicio del archivo (`#!/usr/bin/env tensorlang`):
    // se salta hasta el fin de la primera línea.
    if chars.len() >= 2 && chars[0] == '#' && chars[1] == '!' {
        while i < chars.len() && chars[i] != '\n' {
            i += 1;
        }
    }

    while i < chars.len() {
        let c = chars[i];

        // Comentario hasta fin de línea (el '\n' lo procesa el loop principal).
        if c == '/' && chars.get(i + 1) == Some(&'/') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }

        match c {
            '\n' => {
                line += 1;
                i += 1;
            }
            ' ' | '\t' | '\r' => {
                i += 1;
            }
            '"' => {
                let start_line = line;
                i += 1;
                let mut value = String::new();
                loop {
                    if i >= chars.len() {
                        return Err(format!(
                            "Error en línea {}: cadena de texto sin terminar",
                            start_line
                        ));
                    }
                    match chars[i] {
                        '"' => {
                            i += 1;
                            break;
                        }
                        '\n' => {
                            return Err(format!(
                                "Error en línea {}: cadena de texto sin terminar",
                                start_line
                            ));
                        }
                        '\\' => {
                            i += 1;
                            if i >= chars.len() {
                                return Err(format!(
                                    "Error en línea {}: cadena de texto sin terminar",
                                    start_line
                                ));
                            }
                            match chars[i] {
                                '"' => value.push('"'),
                                '\\' => value.push('\\'),
                                'n' => value.push('\n'),
                                't' => value.push('\t'),
                                'r' => value.push('\r'),
                                other => {
                                    return Err(format!(
                                        "Error en línea {}: escape inválido '\\{}' en la cadena de texto",
                                        start_line, other
                                    ));
                                }
                            }
                            i += 1;
                        }
                        ch => {
                            value.push(ch);
                            i += 1;
                        }
                    }
                }
                tokens.push(Token {
                    kind: TokenKind::Str(value),
                    line: start_line,
                });
            }
            _ if c.is_ascii_digit() => {
                let start = i;
                if c == '0'
                    && i + 1 < chars.len()
                    && matches!(chars[i + 1], 'x' | 'X' | 'b' | 'B' | 'o' | 'O')
                {
                    // Literal con radix: 0xFF, 0b1010, 0o17.
                    let (radix, prefix) = match chars[i + 1] {
                        'x' | 'X' => (16, 'x'),
                        'b' | 'B' => (2, 'b'),
                        _ => (8, 'o'),
                    };
                    i += 2;
                    let dstart = i;
                    while i < chars.len() && chars[i].is_ascii_alphanumeric() {
                        i += 1;
                    }
                    let text: String = chars[dstart..i].iter().collect();
                    if text.is_empty() || !text.chars().all(|ch| ch.is_digit(radix)) {
                        return Err(format!(
                            "Error en línea {}: literal inválido '0{}{}'",
                            line, prefix, text
                        ));
                    }
                    if i < chars.len() && chars[i] == '.' {
                        return Err(format!(
                            "Error en línea {}: notación con punto no soportada en literales 0x/0b/0o",
                            line
                        ));
                    }
                    let value = i64::from_str_radix(&text, radix).map_err(|_| {
                        format!(
                            "Error en línea {}: número entero fuera de rango '0{}{}'",
                            line, prefix, text
                        )
                    })?;
                    tokens.push(Token {
                        kind: TokenKind::Number(value),
                        line,
                    });
                } else {
                    while i < chars.len() && chars[i].is_ascii_digit() {
                        i += 1;
                    }
                    let is_decimal = i < chars.len()
                        && chars[i] == '.'
                        && chars.get(i + 1).is_some_and(|next| next.is_ascii_digit());
                    if is_decimal {
                        i += 1;
                        while i < chars.len() && chars[i].is_ascii_digit() {
                            i += 1;
                        }
                        let text: String = chars[start..i].iter().collect();
                        let value: f64 = text.parse().map_err(|_| {
                            format!(
                                "Error en línea {}: número decimal inválido '{}'",
                                line, text
                            )
                        })?;
                        tokens.push(Token {
                            kind: TokenKind::Decimal(value),
                            line,
                        });
                    } else {
                        let text: String = chars[start..i].iter().collect();
                        let value: i64 = text.parse().map_err(|_| {
                            format!(
                                "Error en línea {}: número entero fuera de rango '{}'",
                                line, text
                            )
                        })?;
                        tokens.push(Token {
                            kind: TokenKind::Number(value),
                            line,
                        });
                    }
                }
            }
            _ if c.is_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let text: String = chars[start..i].iter().collect();
                let kind = if text == "let" {
                    TokenKind::Let
                } else if text == "tree" {
                    TokenKind::Tree
                } else if text == "needs" {
                    TokenKind::Needs
                } else if text == "gives" {
                    TokenKind::Gives
                } else if text == "when" {
                    TokenKind::When
                } else if text == "these" {
                    TokenKind::These
                } else if text == "didnt" {
                    TokenKind::Didnt
                } else if text == "model" {
                    TokenKind::Model
                } else if text == "collect" {
                    TokenKind::Collect
                } else if text == "return" {
                    TokenKind::Return
                } else if text == "for" {
                    TokenKind::For
                } else if text == "in" {
                    TokenKind::In
                } else if text == "while" {
                    TokenKind::While
                } else if text == "break" {
                    TokenKind::Break
                } else if text == "continue" {
                    TokenKind::Continue
                } else if text == "true" {
                    TokenKind::True
                } else if text == "false" {
                    TokenKind::False
                } else {
                    TokenKind::Identifier(text)
                };
                tokens.push(Token { kind, line });
            }
            '.' => {
                if chars.get(i + 1) == Some(&'.') {
                    tokens.push(Token {
                        kind: TokenKind::DotDot,
                        line,
                    });
                    i += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Dot,
                        line,
                    });
                    i += 1;
                }
            }
            '(' => {
                tokens.push(Token {
                    kind: TokenKind::LParen,
                    line,
                });
                i += 1;
            }
            ')' => {
                tokens.push(Token {
                    kind: TokenKind::RParen,
                    line,
                });
                i += 1;
            }
            '{' => {
                tokens.push(Token {
                    kind: TokenKind::LBrace,
                    line,
                });
                i += 1;
            }
            '}' => {
                tokens.push(Token {
                    kind: TokenKind::RBrace,
                    line,
                });
                i += 1;
            }
            ',' => {
                tokens.push(Token {
                    kind: TokenKind::Comma,
                    line,
                });
                i += 1;
            }
            ';' => {
                tokens.push(Token {
                    kind: TokenKind::Semicolon,
                    line,
                });
                i += 1;
            }
            ':' => {
                if chars.get(i + 1) == Some(&'=') {
                    tokens.push(Token {
                        kind: TokenKind::ColonAssign,
                        line,
                    });
                    i += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Colon,
                        line,
                    });
                    i += 1;
                }
            }
            '=' => {
                if chars.get(i + 1) == Some(&'=') {
                    tokens.push(Token {
                        kind: TokenKind::EqEq,
                        line,
                    });
                    i += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Assign,
                        line,
                    });
                    i += 1;
                }
            }
            '!' => {
                if chars.get(i + 1) == Some(&'=') {
                    tokens.push(Token {
                        kind: TokenKind::NotEq,
                        line,
                    });
                    i += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Bang,
                        line,
                    });
                    i += 1;
                }
            }
            '<' => {
                if chars.get(i + 1) == Some(&'e')
                    && chars.get(i + 2) == Some(&'n')
                    && chars.get(i + 3) == Some(&'d')
                    && chars.get(i + 4) == Some(&'>')
                {
                    tokens.push(Token {
                        kind: TokenKind::End,
                        line,
                    });
                    i += 5;
                } else if chars.get(i + 1) == Some(&'=') {
                    tokens.push(Token {
                        kind: TokenKind::Le,
                        line,
                    });
                    i += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Lt,
                        line,
                    });
                    i += 1;
                }
            }
            '>' => {
                if chars.get(i + 1) == Some(&'=') {
                    tokens.push(Token {
                        kind: TokenKind::Ge,
                        line,
                    });
                    i += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Gt,
                        line,
                    });
                    i += 1;
                }
            }
            '+' => {
                tokens.push(Token {
                    kind: TokenKind::Plus,
                    line,
                });
                i += 1;
            }
            '-' => {
                if chars.get(i + 1) == Some(&'>') {
                    tokens.push(Token {
                        kind: TokenKind::Arrow,
                        line,
                    });
                    i += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Minus,
                        line,
                    });
                    i += 1;
                }
            }
            '*' => {
                if chars.get(i + 1) == Some(&'*') {
                    tokens.push(Token {
                        kind: TokenKind::Pow,
                        line,
                    });
                    i += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Star,
                        line,
                    });
                    i += 1;
                }
            }
            '@' => {
                tokens.push(Token {
                    kind: TokenKind::At,
                    line,
                });
                i += 1;
            }
            '[' => {
                tokens.push(Token {
                    kind: TokenKind::LBracket,
                    line,
                });
                i += 1;
            }
            ']' => {
                tokens.push(Token {
                    kind: TokenKind::RBracket,
                    line,
                });
                i += 1;
            }
            '/' => {
                tokens.push(Token {
                    kind: TokenKind::Slash,
                    line,
                });
                i += 1;
            }
            '%' => {
                tokens.push(Token {
                    kind: TokenKind::Percent,
                    line,
                });
                i += 1;
            }
            '&' => {
                if chars.get(i + 1) == Some(&'&') {
                    tokens.push(Token {
                        kind: TokenKind::AndAnd,
                        line,
                    });
                    i += 2;
                } else {
                    return Err(format!(
                        "Error en línea {}: carácter inesperado '&' (¿quisiste decir '&&'?)",
                        line
                    ));
                }
            }
            '|' => {
                if chars.get(i + 1) == Some(&'|') {
                    tokens.push(Token {
                        kind: TokenKind::OrOr,
                        line,
                    });
                    i += 2;
                } else {
                    return Err(format!(
                        "Error en línea {}: carácter inesperado '|' (¿quisiste decir '||'?)",
                        line
                    ));
                }
            }
            _ => {
                return Err(format!(
                    "Error en línea {}: carácter inesperado '{}'",
                    line, c
                ));
            }
        }
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        line,
    });
    Ok(tokens)
}
