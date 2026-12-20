# TensorLang — Roadmap IA

Estado: fase IA temprana (forward CPU). Fuente: `BASE.md`, `docs/VISION.md`.
Este documento no redefine sintaxis; fija alcance y criterios de salida.

## 1. Visión IA

Aprender y crear IA debe ser más fácil que en PyTorch: pocas palabras,
nada que importar/configurar de más (`collect` lazy ya existe; los tensores
nunca se importan). Pensado para estudiantes y prototipadores que quieren
expresar un modelo —tokenizar, apilar bloques, predecir— antes que montar
un stack. Si una API exige boilerplate de Python/clases/dispositivos para
el caso común, va en contra de esta visión.

## 2. Entregable de esta fase — checklist verificable

Base supuesta cerrada: `let`/`write`/`input`/`when-these-didnt`/`model`/
`collect` lazy, CLI interactivo que ejecuta al escribir `<end>` (un `<end>`
por programa), librería `computer`, tensores MVP en CPU f64 (literales,
ops con broadcasting, `@`, métodos de tensor). Todo lo de abajo es
**forward** (sin gradientes) y debe correr sin `panic`.

### 2.1 BPE tokenizer

- [x] `train`: aprende merges desde texto. Mínimo: entrenar con un corpus
  chico embebido (2-3 oraciones repetidas) termina sin error.
- [x] `encode`: texto → ids. Mínimo: el prompt del ejemplo, decodificado,
  es el texto original (round-trip).
- [x] `decode`: ids → texto, inversa de `encode` (ida y vuelta exacta).
- [x] `vocab_size`: devuelve el tamaño del vocabulario entrenado.
- [x] `save`/`load`: persiste el tokenizer a disco y lo recarga; tras el
  recargado, `encode`/`decode` dan el mismo resultado que antes.

Sintaxis exacta de esta fase (`librerias/bpe.tlang`); mínimo verificable:

```tlang
collect tokenizer
let tok = tokenizer.bpe()
tok.train("hola hola hola mundo mundo", 20)
let ids = tok.encode("hola")
write(tok.decode(ids))      // "hola"
write(tok.vocab_size())
<end>
```

### 2.2 Transformer forward

Cada pieza como primitiva usable sola, no solo dentro del bloque completo:

- [x] `embedding`: tabla `[vocab, d_model]`; `embed(tabla, ids)` mapea
  ids → vectores con shape `(seq, d_model)` — verificable con `write(x.shape)`.
- [x] `positional`: tabla sinusoidal `[max_len, d_model]`; se suma al
  embedding con slicing (`pos[0:3]`).
- [x] `linear`: proyección `x @ W.T + b` (`linear_layer(in, out)` crea el
  peso [out, in]); shape de salida `(..., out)` verificable.
- [x] `softmax`: por eje; cada fila suma `1` (verificable con `.sum()`).
- [x] `layernorm`: por última dimensión; shape inalterado.
- [x] `gelu` / `relu`: activaciones elemento a elemento; `relu` de un
  tensor con negativos da ceros donde había negativos.
- [x] `attention`: Q/K/V desde X; `softmax(Q@K.T/√d)@V`; el shape de
  salida es el de X (con igualdad de dims `d_model`) — verificable.
- [x] `block`: apila attention + MLP + layernorm (bloque transformer
  completo); con 1 y con 2 bloques apilados, shape inalterado y sin error.

Ejemplo mínimo de aceptación (archivo completo: `examples/transformer.tlang`):

```tlang
collect transformer
let emb = transformer.embedding(50, 8)
let pos = transformer.positional(4, 8)
let x = transformer.embed(emb, [1, 2, 3]) + pos[0:3]
let wq = transformer.linear_layer(8, 8)
let wk = transformer.linear_layer(8, 8)
let wv = transformer.linear_layer(8, 8)
let wo = transformer.linear_layer(8, 8)
let w1 = transformer.linear_layer(8, 16)
let w2 = transformer.linear_layer(16, 8)
let y = transformer.block(x, wq, wk, wv, wo, w1, w2)
write(y.shape)                // [3, 8]
<end>
```

### 2.3 Loops y asignación

- [x] `for`: itera un rango `inicio..fin` (fin exclusivo). Mínimo: acumular `0+1+2+3+4 = 10`.
- [x] `while`: repite mientras la condición valga. Mínimo: contar hasta 3
  e imprimir en orden.
- [x] `break` / `continue`: cortan/saltan la iteración actual. Mínimo:
  un `for` que imprime solo los impares y corta en un valor dado.
- [x] Asignación (reasignar variable existente): `x = x + 1` actualiza el
  valor visible tras el loop; el alcance dentro del bloque no rompe
  lecturas posteriores.

Ejemplo mínimo:

```tlang
let s = 0
for i in 0..5 {
    s = s + i
}
write(s)                      // 10
<end>
```

> "Funciona" = programa con `<end>` corre de punta a punta, imprime el
> valor/shape esperado y no crashea. Determinismo: mismo programa, misma
> salida (semilla fija donde haya aleatoriedad).

## 3. Fuera de alcance de esta fase

Explícito, para evitar scope creep:

- Autograd/`backward` y entrenamiento (gradientes, paso de optimizador).
- Optimizadores y losses, salvo que la implementación los defina como
  piezas forward sueltas y documentadas (sin usarlos para entrenar).
- GPU/backend acelerado (sigue CPU/f64).
- Datasets, dataloaders y hub/descarga de modelos o datos.
- Export (ONNX/otros formatos) e inferencia eficiente (KV-cache,
  cuantización, batching/serving).
- Decoding avanzado (sampling, beam search, temperature/top-k): solo
  forward/greedy si sale trivialmente de §2.2.
- Nuevas librerías vía `collect` más allá de lo que §2 requiera.

## 4. Roadmap — fases siguientes (regla: no avanzar sin cerrar la salida)

### (a) Autograd + entrenar chico
`requires_grad`/`backward` sobre las ops ya existentes (+ las de §2.2),
una loss y un optimizador mínimos. *Salida:* un modelo chico entrena y
la loss baja de forma reproducible en un ejemplo versionado
(`examples/`), con test que afirma `loss_final < loss_inicial`.

### (b) Datos, checkpoints y generación
Datasets/dataloaders locales, `save`/`load` de pesos, y generación de
texto autoregresiva (greedy primero). *Salida:* entrenar → guardar →
recargar en un programa nuevo → generar texto coherente con lo entrenado,
sin releer el código de entrenamiento.

### (c) Rendimiento y DX
f32 o backend (GPU/Candle) tras una interfaz estable; errores de shapes
en español con valores esperados/recibidos. *Salida:* mismo programa de
(a)/(b) corre sensiblemente más rápido; un broadcast/matmul inválido
imprime un error en español que dice qué shapes chocaron, sin `panic`.

### (d) Modelo real
GPT chico entrenado con BPE propio sobre un corpus propio. *Salida:*
tokenizer entrenado desde cero (no prestado), modelo que genera texto
reconociblemente derivado del corpus, reproducible desde `examples/`.

## 5. Riesgos

- **Rendimiento del intérprete:** forward en CPU/f64 se degrada rápido al
  crecer `d_model`/capas; §2 debe medirse con shapes chicos y declarados.
- **f64 fijo:** simple y correcto para aprender, pero caro en memoria/
  tiempo; migrar a f32 es decisión de la fase (c), no de esta.
- **Autograd propio vs backend (Candle):** reimplementar gradientes da
  control pedagógico pero arriesga corrección/rendimiento; delegar
  arriesga perder la simplicidad sintáctica. Decidir antes de (a).
- **Scope creep:** tokenizer + transformer + loops ya es mucho para una
  entrega; si algo se demora, se recorta §2 por pieza entera (nunca a
  medias), manteniendo el ejemplo mínimo de cada pieza restante.

## 6. Preguntas abiertas para el creador

1. **Datasets:** ¿texto plano local (`.txt`)? ¿qué corpus inicial para
   entrenar el BPE y, en la fase (d), el GPT chico?
2. **Objetivo:** ¿GPT/generación de texto como primer modelo real, o
   clasificador chico primero para validar autograd con menos riesgo?
3. **Hardware:** ¿CPU primero hasta (c) o GPU/backend desde (a)?
   (Condiciona autograd propio vs Candle.)
4. **Precisión:** ¿se mantiene f64 hasta (c) o se pasa a f32 ya en (a)?

## 7. Estado posterior (2026-12-17)

Ya implementado y verificado con tests + CLI/VMC: autograd mínimo
(`var`/`backward`/SGD/Adam/AdamW, `clip_grad`, `save_params`/`load_params`,
`gather`), transformer diferenciable, `binary_cross_entropy`,
`grad_norm`/`num_params`, `data.one_hot`, azúcar de lenguaje (`for ...
step/paso`, `assert`, métodos nuevos de texto/lista, `tensor.summary()`) y
atención **multi-cabeza** (`transformer.multihead_attention` y
`transformer.block_multihead`, también diferenciables). Sigue pendiente
GPU/backend acelerado; el resto de las fases (b)–(d) continúa según lo
previsto.
