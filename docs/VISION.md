# TensorLang — Visión

Estado: definición de alcance para la primera entrega (intérprete de la base).
Fuente normativa: `BASE.md`. Este documento no redefine la sintaxis;
registra prioridades, criterios de salida y temas pendientes del creador.

> **Nota:** documento fundacional del MVP original (histórico). El estado
> actual del proyecto está en `README.md` y `tests/VERIFICACION.md`.

## 1. Visión

TensorLang es un lenguaje DSL en Rust, orientado a IA/tensores, pensado
para aprender y prototipar modelos con muy poco boilerplate.
A diferencia de Python/PyTorch, busca sintaxis corta y directa: sin
imports obligatorios ni capas de clases para el caso común, y con los
tensores como ciudadanos de primera clase (objetivo de la Fase 2; todavía
sin sintaxis definida). Su público inicial son estudiantes y
prototipadores que quieren expresar un modelo antes que configurar un stack.

## 2. MVP actual (esta entrega)

Criterio general: el ejemplo completo de `BASE.md` corre de punta a punta
en el intérprete, y cada ítem siguiente tiene al menos un test ejecutable.

- [ ] `write(...)` imprime un literal o valor.
  Ejemplo: `write("Hola")` → `Hola`.
- [ ] `input(...)` muestra el prompt y devuelve texto (`stringt`).
  Ejemplo: `let nombre = input("Nombre: ")` con entrada `Atom` → `nombre = "Atom"`.
- [ ] `let` con tipo inferido.
  Ejemplo: `let puntos = 10`.
- [ ] `let` con tipo explícito, los tres tipos de la base.
  Ejemplo: `let edad: number = 25`, `let precio: decimal = 9.99`,
  `let nombre: stringt = "Atom"`.
- [ ] Funciones con `let` y llamada con argumentos.
  Ejemplo: `let saludar(x) { write("Hola " + x) }` y `saludar("Atom")` → `Hola Atom`.
- [ ] Condicionales `when` / `these` / `didnt` (equivalen a `if`/`elif`/`else`):
  las tres ramas son verificables sustituyendo el valor comparado.
  Ejemplo mínimo:
  ```tlang
  let edad = 18
  when edad == 18 {
      write("Tenes 18")
  } these edad == 20 {
      write("Tenes 20")
  } didnt {
      write("Otra edad")
  }
  ```
- [ ] `model { }` con asignación `:=` por campo y `write(model)`.
  Ejemplo: `model { name := "atom" }` y `write(model)` → `atom`
  (salida del ejemplo de `BASE.md`; ver pregunta abierta 2).
- [ ] Ejemplo completo de `BASE.md` ejecutable sin intervención manual
  más allá de la entrada de `input`.
- [ ] Error de sintaxis o variable no definida: mensaje claro y salida
  distinta de cero, sin `panic`.

Fuera de esta lista, todo es scope creep hasta que se apruebe una fase nueva.

## 3. Fuera de alcance del MVP

Explícito, para evitar scope creep:

- Arrays/tensores, operaciones tensoriales, broadcasting y autograd.
- GPU y backend sobre Candle (es Fase 2/3; el MVP es intérprete CPU puro).
- Compilación/codegen, ejecutables optimizados, linking.
- Paquetes, módulos e `import`.
- REPL, LSP, debugger, formateador y tooling de editor.
- Loops (`for`/`while`), `bool` declarado, `return`, clases/objetos,
  archivos, red, persistencia y concurrencia: no están en `BASE.md`.
- Sintaxis tensorial o de entrenamiento: no se inventa en esta fase.

## 4. Roadmap por fases

- **Fase 1 — Base e intérprete (ahora):** lexer, parser e intérprete de
  `BASE.md` (write/input/let/when/these/didnt/model, tipos básicos).
  *Salida:* checklist de §2 en verde, incluido el ejemplo completo.
- **Fase 2 — Tensores:** literales, forma (shape), operaciones básicas
  (`+`, `-`, `*`, `/`, matmul si aplica) y broadcasting.
  *Salida:* un programa crea un tensor, lo opera y un broadcast inválido
  da error claro; tests deterministas de shapes/valores.
- **Fase 3 — IA usable:** capas, loss, optimizador y loop de entrenamiento.
  *Salida:* un ejemplo mínimo entrena y la loss baja de forma reproducible.
- **Fase 4 — DX:** REPL, mensajes de error pulidos, ejemplos y documentación.
  *Salida:* un usuario nuevo corre un ejemplo IA sin tocar el código fuente.

Regla de avance: no se empieza una fase sin cerrar el criterio de salida
de la anterior.

## 5. Decisiones tomadas y preguntas abiertas

### Decisiones ya fijadas en `BASE.md` (se dan por sentadas)

- `:=` es la asignación dentro de `model { }` (corrección de `;=`).
- La palabra para texto es `stringt`, tal como fue propuesta.
- Las sentencias se separan por salto de línea, no por `;`.
- `when`/`these`/`didnt` equivalen a `if`/`elif`/`else`;
  `number` = entero, `decimal` = `float`, `stringt` = texto.
- El tipo puede inferirse o declararse con `: tipo`.
- Primera versión: intérprete en Rust (lexer → parser → intérprete);
  backend tensorial previsto sobre Candle en fases siguientes.

### Preguntas abiertas — necesitan respuesta del creador

1. **Tensores (bloquea la Fase 2):** sintaxis de literales, declaración de
   shape/tipo, operaciones soportadas y reglas de broadcasting.
2. **`model`:** ¿qué imprime exactamente `write(model)` (solo `name` o el
   modelo completo)? ¿Es un bloque único/global o puede haber varios
   modelos con nombre? ¿Se accede a campos (`model.name`)? ¿Son mutables?
3. **Semántica que la base no define:** reasignación de variables, alcance
   (scope), comportamiento de `+` entre `number`/`decimal`/`stringt`,
   división entre enteros y conversiones de tipo.
4. **Lenguaje mínimo:** ¿se agregan `bool`/`true`/`false`, `return`,
   operadores completos (y precedencia) y comentarios? ¿Con qué sintaxis?
5. **Gramática fina:** confirmar la forma de declarar funciones (el ejemplo
   no lleva `=` tras los parámetros, contradice la gramática informal) y si
   `these`/`didnt` pueden ir en la línea siguiente al `}`.
6. **Loops:** no existen en la base; sin `for`/`while`, entrenar (Fase 3)
   queda muy limitado. ¿Se agregan y cuándo?
7. **Nombre final:** ¿queda `TensorLang` (extensión `.tlang`) o cambia?
   También: idioma de los mensajes de error, ¿español o inglés?

## 6. Riesgos principales

- **Scope creep tensorial:** definir tensores antes de cerrar la base deja
  dos frentes a medio hacer; por eso el gate de la Fase 1.
- **Ambigüedades de `BASE.md`:** operadores, mutabilidad, `model` y
  funciones sin especificar obligan a retrabajo si no se responden en §5.
- **Integración con Candle:** es la parte más pesada en Rust; si se
  subestima, la Fase 2/3 se demora, mitigable con CPU primero.
- **Diferenciación débil:** sin sintaxis tensorial concreta, TensorLang
  corre riesgo de quedar como un juguete de consola sin ventaja real
  sobre Python/PyTorch.
