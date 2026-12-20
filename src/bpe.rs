//! Tokenizer BPE (byte pair encoding) puro, sin dependencias del
//! interprete: solo trabaja con `String`/`Vec<usize>`.
//!
//! Algoritmo educativo y determinista:
//! - El vocabulario inicial son los caracteres unicos del texto de
//!   entrenamiento, en orden de primera aparicion (id = indice).
//! - Se cuentan los pares adyacentes de simbolos en todo el texto, se
//!   elige el mas frecuente (desempate: el par lexicograficamente
//!   menor), se fusiona en todo el corpus y el token fusionado se
//!   agrega al vocabulario. Se repite hasta llegar a `vocab_size`
//!   tokens o hasta que no quedan pares.
//!
//! Formato de `save`/`load` (texto plano, una entrada por linea):
//!
//! ```text
//! TENSORLANG-BPE-1
//! vocab<TAB><cantidad de tokens>
//! token<TAB><token escapado>          (una linea por token, en orden de id)
//! merges<TAB><cantidad de merges>
//! merge<TAB><izquierda escapada><TAB><derecha escapada>   (orden aprendido)
//! ```
//!
//! Escape dentro de tokens (los tokens nunca contienen TAB literal, por
//! eso TAB sirve de separador): `\` -> `\\`, newline -> `\n`,
//! carriage return -> `\r`, tab -> `\t`. El resto de caracteres
//! (incluidos los espacios) se guardan tal cual. El roundtrip
//! save -> load preserva `encode`/`decode`.

use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub struct BpeTokenizer {
    /// Tokens en orden de id (el indice es el id).
    vocab: Vec<String>,
    /// Pares fusionados en el orden en que se aprendieron.
    merges: Vec<(String, String)>,
    /// token -> id, derivado de `vocab`.
    token_to_id: HashMap<String, usize>,
}

/// Reemplaza todas las apariciones adyacentes de `left` seguido de
/// `right` por el simbolo concatenado `left + right` (de izquierda a
/// derecha, sin solapamientos).
fn apply_merge(symbols: &[String], left: &str, right: &str) -> Vec<String> {
    let merged = format!("{}{}", left, right);
    let mut result = Vec::with_capacity(symbols.len());
    let mut i = 0;
    while i < symbols.len() {
        if i + 1 < symbols.len() && symbols[i] == left && symbols[i + 1] == right {
            result.push(merged.clone());
            i += 2;
        } else {
            result.push(symbols[i].clone());
            i += 1;
        }
    }
    result
}

fn escape_token(token: &str) -> String {
    let mut escaped = String::with_capacity(token.len());
    for ch in token.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            _ => escaped.push(ch),
        }
    }
    escaped
}

fn unescape_token(escaped: &str) -> Result<String, String> {
    let mut result = String::new();
    let mut chars = escaped.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            result.push(ch);
            continue;
        }
        match chars.next() {
            Some('\\') => result.push('\\'),
            Some('n') => result.push('\n'),
            Some('r') => result.push('\r'),
            Some('t') => result.push('\t'),
            Some(other) => {
                return Err(format!(
                    "Escape invalido '\\{}' en un token BPE guardado",
                    other
                ))
            }
            None => return Err("Escape incompleto al final de un token BPE guardado".to_string()),
        }
    }
    Ok(result)
}

/// Toma la siguiente linea o devuelve un error de formato claro.
fn take_line<'a>(lines: &[&'a str], pos: &mut usize, path: &str) -> Result<&'a str, String> {
    let line = lines.get(*pos).ok_or_else(|| {
        format!(
            "Formato BPE invalido en '{}': faltan lineas (archivo truncado)",
            path
        )
    })?;
    *pos += 1;
    Ok(line)
}

/// Parsea una linea de conteo tipo `vocab<TAB>12` / `merges<TAB>3`.
fn parse_count_line(line: &str, prefix: &str, path: &str) -> Result<usize, String> {
    let expected_prefix = format!("{}\t", prefix);
    let rest = line.strip_prefix(&expected_prefix).ok_or_else(|| {
        format!(
            "Formato BPE invalido en '{}': se esperaba '{}<cantidad>', pero se encontro '{}'",
            path, expected_prefix, line
        )
    })?;
    rest.trim().parse::<usize>().map_err(|_| {
        format!(
            "Formato BPE invalido en '{}': la cantidad '{}' no es un entero valido",
            path, rest
        )
    })
}

impl BpeTokenizer {
    pub fn new() -> Self {
        BpeTokenizer {
            vocab: Vec::new(),
            merges: Vec::new(),
            token_to_id: HashMap::new(),
        }
    }

    pub fn train(&mut self, text: &str, vocab_size: usize) -> Result<(), String> {
        if vocab_size == 0 {
            return Err("train espera un vocab_size >= 1, pero recibió 0".to_string());
        }
        // Re-entrenar reemplaza por completo el estado anterior.
        self.vocab.clear();
        self.merges.clear();
        self.token_to_id.clear();

        if text.is_empty() {
            return Ok(());
        }

        // Vocabulario inicial: caracteres unicos en orden de primera
        // aparicion. Si `vocab_size` <= cantidad de caracteres unicos,
        // quedan solo estos (el loop de merges no se ejecuta).
        for ch in text.chars() {
            let token = ch.to_string();
            if !self.token_to_id.contains_key(&token) {
                let id = self.vocab.len();
                self.token_to_id.insert(token.clone(), id);
                self.vocab.push(token);
            }
        }

        let mut symbols: Vec<String> = text.chars().map(|c| c.to_string()).collect();

        while self.vocab.len() < vocab_size && symbols.len() >= 2 {
            // Contar pares adyacentes en todo el texto.
            let mut counts: HashMap<(String, String), usize> = HashMap::new();
            for pair in symbols.windows(2) {
                let key = (pair[0].clone(), pair[1].clone());
                *counts.entry(key).or_insert(0) += 1;
            }

            // El mas frecuente; desempate determinista por el par
            // lexicograficamente menor. La comparacion explicita hace
            // que el resultado no dependa del orden de iteracion del
            // HashMap.
            let mut best: Option<((String, String), usize)> = None;
            for (pair, count) in counts.iter() {
                let better = match &best {
                    None => true,
                    Some((best_pair, best_count)) => {
                        *count > *best_count || (*count == *best_count && pair < best_pair)
                    }
                };
                if better {
                    best = Some((pair.clone(), *count));
                }
            }
            let ((left, right), _count) = match best {
                Some(value) => value,
                None => break,
            };

            let merged = format!("{}{}", left, right);
            self.merges.push((left.clone(), right.clone()));
            if !self.token_to_id.contains_key(&merged) {
                let id = self.vocab.len();
                self.token_to_id.insert(merged, id);
                self.vocab.push(format!("{}{}", left, right));
            }
            // Siempre reduce la cantidad de simbolos: el loop termina.
            symbols = apply_merge(&symbols, &left, &right);
        }

        Ok(())
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut symbols: Vec<String> = text.chars().map(|c| c.to_string()).collect();
        for (left, right) in &self.merges {
            if symbols.len() < 2 {
                break;
            }
            symbols = apply_merge(&symbols, left, right);
        }
        symbols
            .iter()
            .filter_map(|symbol| self.token_to_id.get(symbol).copied())
            .collect()
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        let mut result = String::new();
        for id in ids {
            if let Some(token) = self.vocab.get(*id) {
                result.push_str(token);
            }
            // Id fuera de rango: se omite.
        }
        result
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Merges aprendidos, en el orden en que se aplican al codificar.
    pub fn merges(&self) -> &[(String, String)] {
        &self.merges
    }

    /// Vocabulario completo en orden de id (el índice es el id).
    pub fn tokens(&self) -> &[String] {
        &self.vocab
    }

    /// Cantidad de tokens que produce `encode(text)` (sin materializar
    /// el tensor de ids).
    pub fn token_count(&self, text: &str) -> usize {
        self.encode(text).len()
    }

    /// `true` si `token` está en el vocabulario.
    pub fn contains(&self, token: &str) -> bool {
        self.token_to_id.contains_key(token)
    }

    /// Id de `token`, si está en el vocabulario.
    pub fn id_of(&self, token: &str) -> Option<usize> {
        self.token_to_id.get(token).copied()
    }

    pub fn token(&self, id: usize) -> Option<&str> {
        self.vocab.get(id).map(|s| s.as_str())
    }

    /// Como `encode`, pero falla si algún símbolo no está en el
    /// vocabulario (en vez de omitirlo). Útil para detectar texto
    /// fuera del corpus de entrenamiento.
    pub fn encode_strict(&self, text: &str) -> Result<Vec<usize>, String> {
        let mut symbols: Vec<String> = text.chars().map(|c| c.to_string()).collect();
        for (left, right) in &self.merges {
            if symbols.len() < 2 {
                break;
            }
            symbols = apply_merge(&symbols, left, right);
        }
        let mut ids = Vec::with_capacity(symbols.len());
        for symbol in symbols {
            match self.token_to_id.get(&symbol) {
                Some(id) => ids.push(*id),
                None => {
                    return Err(format!(
                        "El símbolo {:?} no está en el vocabulario del BPE (vocab_size = {}); entrená con un corpus que lo incluya",
                        symbol,
                        self.vocab.len()
                    ))
                }
            }
        }
        Ok(ids)
    }

    /// Como `decode`, pero falla si algún id está fuera del vocabulario
    /// (en vez de omitirlo).
    pub fn decode_strict(&self, ids: &[usize]) -> Result<String, String> {
        let mut result = String::new();
        for id in ids {
            match self.vocab.get(*id) {
                Some(token) => result.push_str(token),
                None => {
                    return Err(format!(
                        "El tokenizer no tiene un token con id {} (vocab_size = {})",
                        id,
                        self.vocab.len()
                    ))
                }
            }
        }
        Ok(result)
    }

    pub fn save(&self, path: &str) -> Result<(), String> {
        let mut out = String::new();
        out.push_str("TENSORLANG-BPE-1\n");
        out.push_str(&format!("vocab\t{}\n", self.vocab.len()));
        for token in &self.vocab {
            out.push_str("token\t");
            out.push_str(&escape_token(token));
            out.push('\n');
        }
        out.push_str(&format!("merges\t{}\n", self.merges.len()));
        for (left, right) in &self.merges {
            out.push_str("merge\t");
            out.push_str(&escape_token(left));
            out.push('\t');
            out.push_str(&escape_token(right));
            out.push('\n');
        }
        std::fs::write(path, out)
            .map_err(|e| format!("No se pudo guardar el archivo BPE '{}': {}", path, e))
    }

    pub fn load(path: &str) -> Result<BpeTokenizer, String> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| format!("No se pudo leer el archivo BPE '{}': {}", path, e))?;
        // `lines()` no produce una linea extra por el newline final y
        // tampoco recorta espacios, asi que tokens como " " se preservan.
        let lines: Vec<&str> = content.lines().collect();
        let mut pos = 0usize;

        let header = take_line(&lines, &mut pos, path)?;
        if header != "TENSORLANG-BPE-1" {
            return Err(format!(
                "Formato BPE invalido en '{}': la primera linea debe ser 'TENSORLANG-BPE-1', pero se encontro '{}'",
                path, header
            ));
        }

        let vocab_count = parse_count_line(take_line(&lines, &mut pos, path)?, "vocab", path)?;
        // Acotar contra las lineas reales antes de reservar memoria: un
        // archivo corrupto/malicioso no debe poder pedir gigabytes.
        let remaining = lines.len().saturating_sub(pos);
        if vocab_count > remaining.saturating_sub(1) {
            return Err(format!(
                "Formato BPE invalido en '{}': vocab declara {} tokens pero al archivo solo le quedan {} lineas (incluida la cabecera de merges)",
                path, vocab_count, remaining
            ));
        }
        let mut vocab: Vec<String> = Vec::with_capacity(vocab_count);
        let mut token_to_id: HashMap<String, usize> = HashMap::new();
        for _ in 0..vocab_count {
            let line = take_line(&lines, &mut pos, path)?;
            let escaped = line.strip_prefix("token\t").ok_or_else(|| {
                format!(
                    "Formato BPE invalido en '{}': se esperaba 'token<TAB><token>', pero se encontro '{}'",
                    path, line
                )
            })?;
            let token = unescape_token(escaped)?;
            if token.is_empty() {
                return Err(format!(
                    "Formato BPE invalido en '{}': hay un token vacio en el vocabulario",
                    path
                ));
            }
            if token_to_id.contains_key(&token) {
                return Err(format!(
                    "Formato BPE invalido en '{}': el token '{}' esta duplicado en el vocabulario",
                    path, token
                ));
            }
            let id = vocab.len();
            token_to_id.insert(token.clone(), id);
            vocab.push(token);
        }

        let merges_count = parse_count_line(take_line(&lines, &mut pos, path)?, "merges", path)?;
        let remaining = lines.len().saturating_sub(pos);
        if merges_count > remaining {
            return Err(format!(
                "Formato BPE invalido en '{}': merges declara {} fusiones pero al archivo solo le quedan {} lineas",
                path, merges_count, remaining
            ));
        }
        let mut merges: Vec<(String, String)> = Vec::with_capacity(merges_count);
        for _ in 0..merges_count {
            let line = take_line(&lines, &mut pos, path)?;
            let rest = line.strip_prefix("merge\t").ok_or_else(|| {
                format!(
                    "Formato BPE invalido en '{}': se esperaba 'merge<TAB><izq><TAB><der>', pero se encontro '{}'",
                    path, line
                )
            })?;
            let parts: Vec<&str> = rest.split('\t').collect();
            if parts.len() != 2 {
                return Err(format!(
                    "Formato BPE invalido en '{}': cada merge debe tener exactamente 2 partes, pero se encontro '{}'",
                    path, line
                ));
            }
            let left = unescape_token(parts[0])?;
            let right = unescape_token(parts[1])?;
            if left.is_empty() || right.is_empty() {
                return Err(format!(
                    "Formato BPE invalido en '{}': hay un merge con una parte vacia",
                    path
                ));
            }
            merges.push((left, right));
        }

        if pos != lines.len() {
            return Err(format!(
                "Formato BPE invalido en '{}': sobran {} lineas al final del archivo",
                path,
                lines.len() - pos
            ));
        }

        Ok(BpeTokenizer {
            vocab,
            merges,
            token_to_id,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "tensorlang_bpe_{}_{}.txt",
            name,
            std::process::id()
        ))
    }

    #[test]
    fn train_y_roundtrip_encode_decode() {
        let text = "hola hola hola mundo mundo";
        let mut tok = BpeTokenizer::new();
        tok.train(text, 20).unwrap();
        assert!(tok.vocab_size() <= 20);
        // Mismo texto de entrenamiento: encode+decode lo reproduce.
        assert_eq!(tok.decode(&tok.encode(text)), text);
        assert_eq!(tok.decode(&tok.encode("hola mundo")), "hola mundo");
    }

    #[test]
    fn texto_vacio_y_vocab_pedido_menor_que_iniciales() {
        let mut tok = BpeTokenizer::new();
        tok.train("", 10).unwrap();
        assert_eq!(tok.vocab_size(), 0);
        assert_eq!(tok.encode("hola"), Vec::<usize>::new());
        assert_eq!(tok.decode(&[0, 1]), "");

        // vocab_size <= caracteres unicos: quedan solo los iniciales.
        let mut tok2 = BpeTokenizer::new();
        tok2.train("abc", 2).unwrap();
        assert_eq!(tok2.vocab_size(), 3);
        assert_eq!(tok2.encode("abc"), vec![0, 1, 2]);
        assert_eq!(tok2.token(1), Some("b"));
        assert_eq!(tok2.token(99), None);
    }

    #[test]
    fn simbolos_desconocidos_e_ids_fuera_de_rango_se_omiten() {
        let mut tok = BpeTokenizer::new();
        tok.train("ab ab", 10).unwrap();
        // 'z' no esta en el vocabulario: se omite, sin error.
        assert_eq!(tok.decode(&tok.encode("abzab")), "abab");
        assert_eq!(tok.decode(&[999]), "");
    }

    #[test]
    fn save_load_preserva_encode_decode() {
        // Incluye tab, newline y barra invertida para ejercitar el escape.
        let text = "a\tb\nc\\ a\tb\nc\\ a";
        let mut tok = BpeTokenizer::new();
        tok.train(text, 12).unwrap();
        assert!(tok.vocab_size() <= 12);
        assert_eq!(tok.decode(&tok.encode(text)), text);

        let path = temp_path("roundtrip");
        let path_str = path.display().to_string();
        tok.save(&path_str).unwrap();
        let loaded = BpeTokenizer::load(&path_str).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded, tok);
        assert_eq!(loaded.vocab_size(), tok.vocab_size());
        assert_eq!(loaded.encode(text), tok.encode(text));
        assert_eq!(loaded.decode(&loaded.encode(text)), text);
        for id in 0..tok.vocab_size() {
            assert_eq!(loaded.token(id), tok.token(id));
        }
    }

    #[test]
    fn load_archivo_inexistente_es_error() {
        let path = temp_path("no_existe");
        let _ = std::fs::remove_file(&path);
        assert!(BpeTokenizer::load(&path.display().to_string()).is_err());
    }

    #[test]
    fn load_rechaza_contadores_mayores_que_el_archivo() {
        let path = temp_path("contadores_falsos");
        let path_str = path.display().to_string();

        std::fs::write(&path, "TENSORLANG-BPE-1\nvocab\t1000000000\n").unwrap();
        let error = BpeTokenizer::load(&path_str).unwrap_err();
        assert!(error.contains("vocab"), "error: {}", error);
        assert!(error.contains("1000000000"), "error: {}", error);

        std::fs::write(
            &path,
            "TENSORLANG-BPE-1\nvocab\t1\ntoken\ta\nmerges\t1000000000\n",
        )
        .unwrap();
        let error = BpeTokenizer::load(&path_str).unwrap_err();
        assert!(error.contains("merges"), "error: {}", error);
        assert!(error.contains("1000000000"), "error: {}", error);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn accesores_y_modos_estrictos() {
        let mut tok = BpeTokenizer::new();
        assert_eq!(tok.vocab_size(), 0);
        assert!(tok.merges().is_empty());
        tok.train("ab ab", 10).unwrap();
        assert!(tok.vocab_size() > 0);
        assert!(tok.contains("a"));
        assert_eq!(tok.id_of("a"), Some(0));
        assert_eq!(tok.id_of("zz"), None);
        assert!(!tok.merges().is_empty());

        let lenient = tok.encode("ab");
        assert_eq!(tok.encode_strict("ab").unwrap(), lenient);
        assert_eq!(tok.decode_strict(&lenient).unwrap(), "ab");

        let error = tok.encode_strict("abz").unwrap_err();
        assert!(
            error.contains("no está en el vocabulario"),
            "error: {}",
            error
        );
        let error = tok.decode_strict(&[999]).unwrap_err();
        assert!(error.contains("id 999"), "error: {}", error);
    }

    #[test]
    fn train_rechaza_vocab_cero() {
        let mut tok = BpeTokenizer::new();
        let error = tok.train("abc", 0).unwrap_err();
        assert!(error.contains("vocab_size >= 1"), "error: {}", error);
        assert_eq!(
            tok.vocab_size(),
            0,
            "un train inválido no debe dejar estado"
        );
    }
}
