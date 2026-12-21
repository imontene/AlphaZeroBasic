# Informe Comparativo de Rendimiento: AlphaZero en Python, C++, Rust y Ensamblador x86-64 (ASM)

Este informe documenta el diseño, verificación de paridad algorítmica y análisis comparativo de tiempos de ejecución de un motor **AlphaZero** implementado desde cero en **cuatro lenguajes** (**Python**, **C++20**, **Rust** y **Ensamblador x86-64 puro con SIMD SSE2**) para dos juegos de tablero clásicos: **Tic-Tac-Toe (3×3)** y **Cuatro en Raya / Connect-4 (6×7)**.

---

## 1. Resumen Ejecutivo

- **Paridad algorítmica verificada:** Todas las implementaciones ejecutan exactamente la misma arquitectura AlphaZero (red neuronal dual Política+Valor, MCTS con PUCT, ruido Dirichlet($\alpha=0.5$) en la raíz, auto-juego con temperatura, buffer de experiencia y SGD con Momentum + regularización L2) y el mismo PRNG determinista (`xorshift64*`, semilla `42`).
  - En **Cuatro en Raya estándar**, los 6 ejecutores obtuvieron **idéntica pérdida hasta 4 decimales** (`policy_loss = 1.8552`, `value_loss = 0.2450`) y **exactamente el mismo marcador en arena** (`9W / 0D / 3L`).
  - En **carga intensiva**, los agentes compilados alcanzaron **35W / 5D / 0L (93.8%, cero derrotas)** en Tic-Tac-Toe y **20W / 0D / 0L (100.0% de victorias)** en Cuatro en Raya contra un oponente aleatorio.
- **Brecha de rendimiento (Python puro vs. lenguajes compilados / ASM):**
  - En **Tic-Tac-Toe estándar**: **x86-64 ASM** es **220.9×** más rápido que Python puro (**286,710 sim/s** frente a **1,246 sim/s**), superando en **1.50×** a C++20 estándar (`-O3`) y en **1.62×** a Rust (`--release`).
  - En **Cuatro en Raya estándar**: **x86-64 ASM** es **162.0×** más rápido que Python puro (**137,905 sim/s** frente a **887 sim/s**), superando en **1.59×** a C++20 estándar (`-O3`) y en **1.80×** a Rust (`--release`).
  - **Python + NumPy** acelera el entrenamiento matricial en **51×–53×** respecto a Python puro, pero solo logra **7.7×–7.9×** en el tiempo total porque el recorrido de árbol de **MCTS** sigue ejecutándose en el intérprete de Python.
  - Al habilitar `-ffast-math` en C++20 (permitiendo al compilador reasociar sumas de punto flotante y auto-vectorizar + hacer *inlining* y fusión de bucles), **C++20 `-ffast-math`** alcanza **255.8×** (TTT) y **167.6×** (Connect-4), logrando el mejor tiempo global en entrenamiento intensivo mientras **x86-64 ASM (SSE2)** conserva el mayor rendimiento de *self-play* en la carga estándar.

![Comparativa de tiempos en escala logarítmica](charts/standard_comparison.svg)

---

## 2. Arquitectura AlphaZero Compartida

Para garantizar una comparación justa (*apples-to-apples*), las 4 implementaciones comparten de forma estricta las siguientes especificaciones:

### 2.1 Representación de Juegos (Perspectiva Canónica del Jugador en Turno)
- **Tic-Tac-Toe (`ttt`):** tablero $3 \times 3$ (9 acciones). Estado codificado en **27 floats** (alineado con 1 cero de relleno a **28 floats** = $7 \times 4$ para SIMD SSE2):
  - Planos: piezas propias (`0..8`), piezas del rival (`9..17`) y casillas vacías (`18..26`).
- **Cuatro en Raya (`c4`):** tablero $6 \times 7$ con gravedad (7 acciones por columna). Estado codificado en **84 floats** ($21 \times 4$, múltiplo exacto de 4):
  - Planos: piezas propias (`0..41`) y piezas del rival (`42..83`).

### 2.2 Red Neuronal Dual (Política + Valor) en `float32`
- **Tronco compartido:** `Linear(D_in -> 64) + ReLU` $\rightarrow$ `Linear(64 -> 64) + ReLU`
- **Cabeza de Política:** `Linear(64 -> A)` $\rightarrow$ *Softmax* enmascarado sobre jugadas legales $\rightarrow P(s, a)$
- **Cabeza de Valor:** `Linear(64 -> 1)` $\rightarrow \tanh \rightarrow v(s) \in [-1, 1]$
- **Parámetros:** 6,602 en Tic-Tac-Toe y 10,120 en Cuatro en Raya.
- **Función de pérdida AlphaZero:**
  $$L = (z - v)^2 - \sum_a \pi_a \log(p_a + 10^{-7}) + \frac{\lambda}{2}\|W\|_2^2$$
- **Optimizador:** Mini-batch SGD (`batch_size = 32`, `lr = 0.01`) con Momentum ($\mu = 0.9$) y *weight decay* L2 ($\lambda = 10^{-4}$), exactamente como en el artículo original de Silver et al. (2017/2018).

### 2.3 Búsqueda MCTS con PUCT y Ruido Dirichlet
- **Selección PUCT:**
  $$a^* = \arg\max_{a \in \text{legales}(s)} \left( Q(s,a) + c_{\text{puct}} \cdot P(s,a) \cdot \frac{\sqrt{N(s)}}{1 + N(s,a)} \right), \quad c_{\text{puct}} = 1.5$$
- **Ruido en la raíz durante *self-play*:** mezcla $(1 - \varepsilon) P + \varepsilon \cdot \eta$ con $\varepsilon = 0.25$ y $\eta \sim \text{Dirichlet}(0.5)$ generado de forma exacta mediante $\text{Gamma}(0.5, 1) = \frac{1}{2} Z^2$ ($Z \sim \mathcal{N}(0,1)$ vía Box-Muller).
- **Retropropagación Negamax:** inversión de signo $v \leftarrow -v$ al ascender cada nivel del árbol.
- **Política de temperatura:** muestreo proporcional a las visitas ($\tau = 1$) en los primeros 4 movimientos (TTT) o 10 movimientos (C4); selección codiciosa ($\tau \to 0$) en el resto y durante la evaluación.

---

## 3. Entorno de Pruebas y Compilación

| Componente | Especificación |
|---|---|
| **CPU** | Intel® Core™2 Duo T6670 @ 2.20 GHz (2 núcleos / 2 hilos, arquitectura Penryn x86-64) |
| **Extensiones SIMD** | SSE, SSE2, SSE3, SSSE3, SSE4.1 (**sin AVX / AVX2 / FMA**) |
| **Memoria RAM** | 7.84 GB |
| **Sistema Operativo** | Microsoft Windows 10 Home (10.0.19045, x64) |
| **Python** | CPython 3.12.6 + NumPy 2.1.1 |
| **C++20** | MinGW-w64 `g++` 16.2.0 (`-O3 -std=c++20 -march=native` y variante `-ffast-math`) |
| **Rust** | `rustc` / `cargo` 1.100.1 (`--release`, `lto = true`, `codegen-units = 1`, `-C target-cpu=native`, sin dependencias externas) |
| **ASM x86-64** | GNU Assembler (`as`) 2.47 (sintaxis Intel, ABI Windows x64, kernels SSE2 8-wide unrolled hechos a mano en 5 módulos `.s`) |

> **Metodología de medición:** Todos los motores miden sus fases internamente con relojes monotónicos de alta resolución (`time.perf_counter`, `std::chrono::steady_clock`, `std::time::Instant` y Win32 `QueryPerformanceCounter`). En la carga estándar se ejecutó 1 corrida para Python puro, 1 calentamiento + 3 corridas cronometradas para Python+NumPy y 1 calentamiento + 5 corridas cronometradas para los ejecutables compilados; se reporta la **mediana**.

---

## 4. Resultados: Carga Estándar (Todos los Lenguajes)

### 4.1 Tic-Tac-Toe (`4 iters × 10 partidas × 40 sims`, `5 epochs`, `20 partidas eval × 25 sims`)

| Implementación | Total (ms) | Self-Play (ms) | Entreno (ms) | Eval (ms) | Sims / seg | Speedup vs Py Puro | Pérdida (P / V) | Arena vs Random |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python (Puro)** | 19,509.86 | 8,603.06 | 9,504.14 | 1,402.62 | 1,246.1 | 1.0× | 1.8287 / 0.3017 | 16W / 4D / 0L (90.0%) |
| **Python (NumPy)** | 2,539.27 | 1,994.42 | 180.76 | 271.18 | 5,375.0 | 7.7× | 1.8287 / 0.3017 | 16W / 4D / 0L (90.0%) |
| **Rust (`--release`)** | 142.98 | 75.43 | 56.81 | 11.12 | 146,368.2 | 136.5× | 1.7916 / 0.3295 | 17W / 1D / 2L (87.5%) |
| **C++20 (`-O3` IEEE)** | 132.61 | 70.34 | 50.70 | 10.28 | 156,955.1 | 147.1× | 1.7916 / 0.3295 | 17W / 1D / 2L (87.5%) |
| **x86-64 ASM (SSE2)** | **88.31** | **38.51** | 43.61 | 5.28 | **286,710.1** | **220.9×** | 1.7916 / 0.3295 | 17W / 1D / 2L (87.5%) |
| **C++20 (`-ffast-math`)** | **76.28** | 39.14 | **32.01** | **4.35** | 282,086.7 | **255.8×** | 1.7916 / 0.3295 | 17W / 1D / 2L (87.5%) |

### 4.2 Cuatro en Raya / Connect-4 (`3 iters × 6 partidas × 30 sims`, `4 epochs`, `12 partidas eval × 20 sims`)

| Implementación | Total (ms) | Self-Play (ms) | Entreno (ms) | Eval (ms) | Sims / seg | Speedup vs Py Puro | Pérdida (P / V) | Arena vs Random |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python (Puro)** | 21,056.62 | 11,596.16 | 7,341.45 | 2,118.96 | 887.4 | 1.0× | 1.8552 / 0.2450 | 9W / 0D / 3L (75.0%) |
| **Python (NumPy)** | 2,655.17 | 2,144.13 | 143.84 | 377.74 | 4,799.2 | 7.9× | 1.8552 / 0.2450 | 9W / 0D / 3L (75.0%) |
| **Rust (`--release`)** | 234.05 | 147.31 | 58.85 | 26.91 | 69,853.9 | 90.0× | 1.8552 / 0.2450 | 9W / 0D / 3L (75.0%) |
| **C++20 (`-O3` IEEE)** | 207.01 | 134.07 | 48.52 | 24.40 | 76,751.1 | 101.7× | 1.8552 / 0.2450 | 9W / 0D / 3L (75.0%) |
| **x86-64 ASM (SSE2)** | **129.98** | **74.62** | 42.19 | 13.35 | **137,905.0** | **162.0×** | 1.8552 / 0.2450 | 9W / 0D / 3L (75.0%) |
| **C++20 (`-ffast-math`)** | **125.60** | 78.78 | **32.05** | **10.94** | 130,609.6 | **167.6×** | 1.8552 / 0.2450 | 9W / 0D / 3L (75.0%) |

---

## 5. Resultados: Carga Intensiva y Convergencia (Lenguajes Compilados)

Para reducir al mínimo el ruido del planificador del SO y observar un entrenamiento AlphaZero más profundo (decenas de miles de simulaciones), se ejecutó una segunda batería intensiva sobre los 4 binarios nativos (1 calentamiento + 3 corridas cronometradas):

![Desglose por fase en carga intensiva](charts/compiled_intensive.svg)

### 5.1 Tic-Tac-Toe Intensivo (`10 iters × 30 partidas × 80 sims`, `8 epochs`, `40 partidas eval × 50 sims` · 173,600 sims)

| Implementación | Total (ms) | Self-Play (ms) | Entreno (ms) | Eval (ms) | Sims / seg | Relativo a Rust | Pérdida (P / V) | Arena vs Random |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Rust (`--release`)** | 2,450.63 | 899.27 | 1,517.19 | 35.42 | 193,045.9 | 1.00× | 1.1623 / 0.1540 | **35W / 5D / 0L (93.8%)** |
| **C++20 (`-O3` IEEE)** | 2,137.93 | 807.15 | 1,301.16 | 29.58 | 215,079.0 | 1.15× | 1.1623 / 0.1542 | **35W / 5D / 0L (93.8%)** |
| **x86-64 ASM (SSE2)** | 1,743.95 | 469.73 | 1,245.30 | 18.84 | 369,570.5 | **1.41×** | 1.1623 / 0.1542 | **35W / 5D / 0L (93.8%)** |
| **C++20 (`-ffast-math`)** | **1,235.85** | **371.26** | **855.74** | **13.95** | **467,596.5** | **1.98×** | 1.1623 / 0.1542 | **35W / 5D / 0L (93.8%)** |

### 5.2 Cuatro en Raya Intensivo (`8 iters × 15 partidas × 60 sims`, `6 epochs`, `20 partidas eval × 40 sims` · ~133,600 sims)

| Implementación | Total (ms) | Self-Play (ms) | Entreno (ms) | Eval (ms) | Sims / seg | Relativo a Rust | Pérdida (P / V) | Arena vs Random |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Rust (`--release`)** | 3,302.62 | 1,816.07 | 1,378.28 | 108.22 | 73,741.8 | 1.00× | 1.6082 / 0.2949 | **20W / 0D / 0L (100.0%)** |
| **C++20 (`-O3` IEEE)** | 2,949.53 | 1,687.87 | 1,177.44 | 81.29 | 79,129.2 | 1.12× | 1.6031 / 0.2501 | **20W / 0D / 0L (100.0%)** |
| **x86-64 ASM (SSE2)** | 1,928.30 | 894.74 | 995.23 | 44.75 | 149,272.9 | **1.71×** | 1.6031 / 0.2501 | **20W / 0D / 0L (100.0%)** |
| **C++20 (`-ffast-math`)** | **1,536.02** | **757.65** | **728.05** | **39.13** | **176,282.1** | **2.15×** | 1.6031 / 0.2501 | **20W / 0D / 0L (100.0%)** |

---

## 6. Análisis Técnico Profundo

### 6.1 ¿Por qué Python + NumPy acelera 52× el entrenamiento pero solo 4.3×–5.4× el Self-Play?
- En la fase de entrenamiento (`train_batch`), NumPy procesa un mini-lote completo de 32 muestras en una sola llamada BLAS/C (`H1 = X @ W1.T`), reduciendo el tiempo de `9,504 ms` a `181 ms` (**52.6×** en TTT) y de `7,341 ms` a `144 ms` (**51.0×** en C4).
- En cambio, durante **MCTS (`self-play`)**, las evaluaciones de red son de tamaño de lote `1` (una hoja a la vez) y van intercaladas con miles de operaciones de control en Python puro: recorrido del árbol, aritmética PUCT, clonación de tableros y creación de objetos `MCTSNode`. El *overhead* del intérprete y del empaquetado de arrays NumPy por cada simulación limita el rendimiento a ~5,000 sim/s.

### 6.2 ¿Por qué el Ensamblador x86-64 (SSE2) supera entre 1.23× y 1.71× a C++ (`-O3`) y Rust (`--release`)?
Este es uno de los hallazgos más interesantes del experimento:
- En modo estricto **IEEE-754** (el comportamiento por defecto tanto de `g++ -O3` como de `rustc --release`), la suma en punto flotante **no es asociativa**: $(a + b) + c \neq a + (b + c)$. Por ello, ni GCC ni LLVM tienen permitido auto-vectorizar la reducción escalar `for (i) s += row[i] * x[i]` en registros vectoriales SSE2 de 4 carriles (`mulps`/`addps`), viéndose obligados a emitir instrucciones escalares (`mulss`/`addss`) de 1 float por ciclo.
- En nuestra implementación **x86-64 ASM (`asm/nn.s`)**, los kernels `dot_f32_sse2` y `axpy_f32_sse2` utilizan explícitamente **SIMD SSE2 de 4 floats por instrucción desenrollado 2× (8 floats por iteración)** con dos acumuladores independientes (`xmm0`, `xmm1`) para ocultar la latencia de 3 ciclos de `addps` en el Core 2 Duo. El resultado: **casi el doble de simulaciones por segundo** frente a C++ y Rust IEEE-754 (`149k` vs `79k` y `74k` sim/s en C4 intensivo).

### 6.3 ¿Por qué C++20 `-ffast-math` supera a nuestra versión modular de ASM en entrenamiento intensivo?
Al activar `-ffast-math`, levantamos la restricción de asociatividad IEEE-754 en GCC 16.2.0. Una vez que el compilador puede vectorizar libremente con SSE2/SSE4.1, entran en juego dos optimizaciones que el compilador hace automáticamente y que nuestra versión modular de ASM mantuvo separadas por claridad:
1. **Inlining completo:** en `asm/nn.s`, `nn_train_batch` llama mediante `call`/`ret` a `dot_f32_sse2` y `axpy_f32_sse2` por cada fila (decenas de millones de llamadas en la carga intensiva). GCC inserta todo el código *inline* eliminando el coste de llamada y preservación de registros.
2. **Fusión de bucles (*loop fusion*) en retropropagación:** en C++, el cálculo simultáneo de `gW2[j][i] += dj * h1[i]` y `dh1[i] += dj * W2[j][i]` comparte el mismo bucle e índice; en nuestro ASM modular se ejecutaron dos llamadas consecutivas a `axpy_f32_sse2`.

### 6.4 Comparación C++20 vs. Rust
- En condiciones estrictas equivalentes (IEEE-754, `target-cpu=native`), **C++20 y Rust quedan muy parejos**, con una ligera ventaja de **~8%–13%** para GCC 16.2 sobre LLVM/rustc en esta CPU.
- Esto se debe principalmente a dos factores: (1) comprobaciones de límites (*bounds checks*) residuales en algunos accesos indexados de Rust dentro de bucles internos de MCTS/backprop, y (2) pequeñas diferencias en generación de código SSE4.1 para Core 2 Duo entre GCC 16 y LLVM.
- A cambio, Rust garantiza seguridad de memoria en tiempo de compilación sin sobrecoste significativo y compiló con **cero dependencias externas**.

### 6.5 Nota sobre la ligera diferencia numérica entre Python y los compilados en Tic-Tac-Toe
En Tic-Tac-Toe estándar, Python (`float64` en `math.sqrt/log/cos`) produjo `16W/4D/0L` (`p=1.8287`), mientras que Rust, C++ y ASM (`float32` en `sqrtf/logf/cosf`) coincidieron entre sí en `17W/1D/2L` (`p=1.7916`). Un redondeo de 1 ULP en `float32` frente a `float64` durante el ruido Dirichlet de la primera jugada rompe un empate en un nodo MCTS, bifurcando la trayectoria de auto-juego — un fenómeno clásico y esperado en búsquedas en árbol sensibles al desempate. En Connect-4 estándar no ocurrió ningún empate límite y **los 6 ejecutores produjeron resultados idénticos a 4 decimales**.

---

## 7. Comparación Cualitativa (Productividad vs. Control)

| Dimensión | Python (Puro / NumPy) | C++20 | Rust | x86-64 ASM (SSE2) |
|---|---|---|---|---|
| **Líneas de código (aprox.)** | ~450 LOC | ~560 LOC | ~620 LOC | ~1,300 LOC (5 módulos `.s`) |
| **Velocidad relativa (C4)** | 1× / 7.9× | 102× (168× `-ffast-math`) | 90× | **162×** (100% manual) |
| **Portabilidad** | Alta (multiplataforma) | Alta (recompilar) | Alta (recompilar) | Baja (Windows x64 ABI + x86-64) |
| **Seguridad de memoria** | Alta (GC) | Manual | Alta (*borrow checker*) | Ninguna (manual al byte y alineación 16B) |
| **Caso de uso ideal** | Prototipado y docencia | Producción / máximo control con compilador | Producción segura y rápida | Kernels críticos SIMD / estudio de arquitectura |

---

## 8. Cómo Reproducir los Benchmarks

```powershell
# 1. Compilar C++20 (IEEE-754 y -ffast-math)
powershell -ExecutionPolicy Bypass -File cpp\build.ps1

# 2. Compilar Rust (--release)
$env:PATH = "C:\msys64\mingw64\bin;" + $env:PATH
$env:RUSTFLAGS = "-C target-cpu=native"
Push-Location rust; cargo build --release; Pop-Location

# 3. Ensamblar y enlazar x86-64 ASM
powershell -ExecutionPolicy Bypass -File asm\build.ps1

# 4. Ejecutar toda la batería de benchmarks y regenerar gráficos SVG
python benchmarks\run_benchmarks.py
python benchmarks\generate_charts.py
```

Los datos crudos completos (incluyendo todas las corridas individuales, mínimos, máximos y desviaciones estándar) se encuentran en [benchmarks/results.json](../benchmarks/results.json).
