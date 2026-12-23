# Cómo funciona TensorLang por dentro

TensorLang es un **intérprete de árbol**: no compila a bytecode ni a
binario. El programa pasa por tres etapas y la última **recorre el
árbol directamente** mientras ejecuta:

```text
programa.tlang
    │
    ▼  0. (opcional) preprocesado de bloques python.exect
    │      src/main.rs reescribe `python.exect = ( ... )` como una
    │      llamada interna __python_exect("...tu codigo...")
    ▼
1. LEXER      src/lexer.rs        texto -> tokens
    ▼
2. PARSER     src/parser.rs       tokens -> AST (arbol de sintaxis)
    ▼
3. INTERPRETER src/interpreter.rs  ejecuta el AST (tree-walking)
    ▼
salida (write/input/open, tensores, librerias...)
```

con dos entradas que comparten el mismo núcleo:

- **CLI**: `tensorlang archivo.tlang`, o el REPL interactivo (acumula
  líneas hasta que una línea sola dice `<end>`).
- **GUI** (`gui/main.c`, GTK4 en C): el editor guarda el buffer en un
  temporal `.tlang` (agrega `<end>` si falta) y lo corre con el CLI
  como subproceso, mostrando stdout/stderr en vivo en el panel Salida.

> **¿Bytecode?** No hay. El intermediario entre el texto y la ejecución
> es el **AST** (un árbol en memoria). A cambio de no tener etapa de
> compilación, los bucles muy largos se ejecutan nodo a nodo; por eso
> hay límites duros (recursión 25, pasos de bucle 1.000.000, etc.).

## Ejemplo para seguir el viaje

```tlang
let edad = 18
when edad >= 18 {
    write("Mayor de edad")
}
<end>
```

### 1. Lexer: texto → tokens (`src/lexer.rs`)

`tokenize(src)` trocea el texto en `Token { kind, line }`. Los saltos
de línea no significan nada; la indentación tampoco. Ejemplo
simplificado de la salida:

```text
Let            (línea 1)
Identifier("edad")
Assign         (`=`)
Number(18)
When           (línea 2)
Identifier("edad")
Ge             (`>=`)
Number(18)
LBrace         (`{`)
Identifier("write")
LParen
Str("Mayor de edad")
RParen
RBrace         (`}`)
End            (la línea <end> cierra el programa)
Eof
```

Detalles: comentarios `//` hasta fin de línea; strings con escapes
(`\n`, `\"`, `\\`); números enteros (`number`, i64) y decimales
(`decimal`, f64). Un archivo `.tlang` con BOM (UTF-8 BOM) falla acá:
el lexer no reconoce el carácter `﻿` — por eso los `.tlang` se
guardan en UTF-8 sin BOM.

### 2. Parser: tokens → AST (`src/parser.rs`, `src/ast.rs`)

Un descendente recursivo (`parse_expr` → `parse_or` → `parse_and` →
`parse_unary` → `parse_primary`...) que produce un `Program`
(`Vec<Stmt>`) **junto con la línea de cada sentencia**
(`parse_program_with_lines`): por eso los errores de runtime pueden
decir `Error en línea N: ...`.

El ejemplo queda como algo así (notación abreviada):

```text
Program
├─ Let     { nombre: "edad", tipo: None, valor: Number(18) }
└─ When    { ramas: [ ( edad >= 18,
                         [ Expr(Call("write", [Str("Mayor de edad")])) ] ) ],
             sino: None }
```

Límites de parseo: profundidad 128 y cadena de operadores 256, para
que un programa patológico no reviente la pila. Caso especial: el
segundo argumento de `open(...)` acepta modos **sin comillas**
(`open(ruta, rb+)` se convierte al string `"rb+"` al parsear).

### 3. Intérprete: ejecutar el AST (`src/interpreter.rs`)

`run_with_source_path` define `__here__` (carpeta del script) y
`__out__` (su padre), y ejecuta las sentencias de nivel superior una
por una; si una falla, el error se envuelve como
`Error en línea <linea de la sentencia>: <mensaje>`.

- **Valores** (`src/value.rs`): `number`, `decimal`, `stringt`,
  `bool`, `tensor`, `lista`, `model`, `nil`, `archivo`, `imagen`,
  `tokenizer`, y los proxies de librería (`Library`/`NativeFn`).
- **Scopes**: pila de `HashMap<nombre, Value>`; `let` define,
  la asignación busca el scope que ya tiene el nombre.
- **Funciones**: `let f(x) { ... }` guarda `(parámetros, cuerpo)` en
  una tabla del intérprete (no son clausuras: el cuerpo busca nombres
  en el scope global + sus parámetros al ejecutarse).
- **Builtins** despachados en `eval_call`: `write`, `input`, `assert`,
  `open`, `save_params`/`load_params`, `tensor`/`zeros`/`ones`/`rand`/
  `randn`/`eye`/`arange`, `var`, autograd (`backward`, `sgd_step`,
  `adam`, `clip_grad`...), y los métodos de `stringt`/listas/tensores.
- **Límites en runtime:** profundidad de llamadas 25 y pasos de bucle
  1.000.000 → error limpio, nunca un crash del proceso.

Siguiendo el ejemplo: ejecuta el `let` (guarda `edad = 18`), entra al
`when`, evalúa `edad >= 18` → `true`, y ejecuta el bloque:
`write(...)` evalúa sus argumentos y los imprime separados por
espacios → `Mayor de edad`.

### 4. Tensores y autograd (`src/tensor.rs`, `src/value.rs`)

Un `Tensor` es `data: Vec<f64>` (row-major) + `shape: Vec<usize>`,
con tope de 10M elementos validado **antes** de reservar memoria.
Las operaciones (`matmul`, `elementwise` con broadcasting, `reduce`,
`transpose_last2`, softmax/layernorm en `src/transformer.rs`)
devuelven `Result<_, String>` con mensajes en español.

El autograd es manual y tipo grafo (`Var`):

```text
var([[0.0]]) ──@──┐
                  ├─► mse ─► loss ──backward()──► w.grad, b.grad
   b (bias) ──────┘        sgd_step/adam ─► zero_grad
```

Cada `Var` guarda `id`, `data`, `grad`, la operación que la creó
(`VarOp`) y sus padres. `backward()` recorre el grafo al revés
acumulando gradientes nodo a nodo; el optimizador mueve los pesos y
`zero_grad` limpia para la siguiente iteración.

Por defecto todo es CPU/f64. Con la feature `cuda` (opt-in), las
operaciones grandes de `Tensor` se despachan al backend de
`src/cuda.rs` —kernels NVRTC vía `cudarc` (`dynamic-loading`),
precisión f64 (f32 solo con `TENSORLANG_CUDA_F32=1`)— y **cualquier**
fallo (sin GPU/driver, umbral no alcanzado, error de kernel) vuelve
a la ruta CPU de `tensor.rs` sin cambiar el resultado. El autograd
no sabe nada de la GPU: opera sobre `Tensor` ya calculados.

### 5. Librerías con `collect` (proxy lazy)

```tlang
collect time
write(time.time())
```

`collect` **no carga nada**: solo registra nombres (`time` →
`Value::Library("time")` y atajos como `os()` cuando existen). Recién
al acceder a un miembro se resuelve (`libraries::resolve_member` →
`Value::NativeFn("time.time")`), y al llamarla se ejecuta el módulo
correspondiente en `src/libraries/<mod>.rs`. El alias corto es lo
mismo con otro nombre: `collect time alias tm` además define `tm`
apuntando al mismo proxy.

### 6. Archivos con `open`

`open(ruta[, modo])` devuelve `Value::File(id)`: un índice a un
registro global (`src/files.rs`) que guarda el `File` del sistema
operativo, la ruta y el modo (`r`/`w`/`a`/`x` + `t`/`b`/`+`). Los
métodos (`read`, `write`, `seek`, `close`...) se despachan desde el
`MethodCall` del intérprete a ese registro. Al terminar el programa,
`run_with_source_path` cierra todo lo abierto, incluso tras un error.

### 7. La GUI (`gui/main.c`)

La ventana GTK4 no interpreta nada por su cuenta: guarda el buffer en
un temporal, lanza el CLI como subproceso (lo busca en
`$TENSORLANG_CLI`, junto al exe de la propia GUI —asi lo deja el
instalador/ZIP, sin necesitar cargo—, en `~/.cargo/bin`, o en el
`PATH`) y vuelca su
salida en vivo al panel. Su shell (`/run`, `/list`, `/cd`) reutiliza
ese mismo mecanismo con la carpeta de trabajo propia; el `input()` de
los programas se responde desde la barra **Entrada**, que le escribe
líneas al stdin del subproceso mientras corre.

## Mapa de archivos

```text
src/main.rs            CLI: REPL, archivo, comandos shell, preprocesado python
src/lexer.rs           texto -> tokens
src/parser.rs          tokens -> AST (+ lineas por sentencia)
src/ast.rs             tipos del AST (Stmt, Expr)
src/interpreter.rs     ejecucion: scopes, builtins, autograd, errores
src/tensor.rs          tensores CPU f64 y operaciones
src/cuda.rs            backend CUDA opcional (despacho + fallback CPU)
src/transformer.rs     matematica de transformer (atencion, bloques)
src/value.rs           enum Value y estado de variables diferenciables
src/files.rs           open(): registro de archivos abiertos
src/libraries/*.rs     librerias: paths, vision, geometry, hiperbolic,
                       metrics, bpe, transformer, constructors, ...
gui/main.c             ventana GTK4: editor, corrida por subproceso, shell
```
