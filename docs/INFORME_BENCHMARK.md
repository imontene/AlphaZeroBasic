---
title: AlphaZero desde cero
subtitle: Comparativa de rendimiento en Python, C++, Rust y ensamblador x86-64
author: Iván Montenegro (imontene)
publisher: AlphaZeroBasic · Laboratorio de Experimentos
edition: Primera edición, diciembre de 2026
copyright: © 2026 AlphaZeroBasic. Código y datos bajo licencia del repositorio.
credits: |
  Implementación de motores (Python, C++20, Rust y x86-64 ASM), diseño del banco de pruebas,
  ilustraciones vectoriales y análisis técnico: proyecto AlphaZeroBasic.

  Compuesto con mdrender (tema popular_science) en Literata e Inter.
dedication: A quienes disfrutan desarmar algoritmos hasta la última instrucción del procesador.
running-title: AlphaZero desde cero
accent: "#0e7c7b"
accent-secondary: "#e4572e"
lang: es
theme: popular_science
---

[[toc]]

# Resumen ejecutivo {-}

Este informe documenta el diseño, la verificación de paridad algorítmica y el análisis comparativo de tiempos de ejecución de un motor **AlphaZero** implementado completamente desde cero en **cuatro lenguajes de programación** —**Python**, **C++20**, **Rust** y **ensamblador x86-64 puro con SIMD SSE2**— aplicado a dos juegos de tablero clásicos: **Tic-Tac-Toe (3×3)** y **Cuatro en Raya / Connect-4 (6×7)**.

> [!SIDE] Hallazgos principales
> - **Paridad verificada:** resultados idénticos hasta 4 decimales en Connect-4 entre los 6 ejecutores.
> - **Hasta 255.8×** más rápido que Python puro en Tic-Tac-Toe y **167.6×** en Cuatro en Raya.
> - **x86-64 ASM (SSE2)** supera entre **1.50× y 1.80×** a C++ y Rust en modo estricto IEEE-754.
> - **100 % de victorias** (20W/0D/0L) en Cuatro en Raya y **cero derrotas** (35W/5D/0L) en Tic-Tac-Toe tras el entrenamiento intensivo.

Todas las implementaciones ejecutan exactamente la misma arquitectura AlphaZero: una red neuronal dual de Política y Valor, búsqueda en árbol de Monte Carlo (MCTS) guiada por PUCT, ruido de Dirichlet ($\alpha = 0.5$) en la raíz durante el auto-juego, memoria de experiencias (*replay buffer*) y optimización mediante descenso por gradiente estocástico con momento y regularización $L_2$, utilizando además el mismo generador pseudoaleatorio determinista (`xorshift64*`, semilla `42`).

En la carga estándar de **Cuatro en Raya**, los seis ejecutores (`python-pure`, `python-numpy`, `rust`, `cpp`, `cpp-fastmath` y `asm`) produjeron **idéntica pérdida hasta el cuarto decimal** (`policy_loss = 1.8552`, `value_loss = 0.2450`) y **exactamente el mismo marcador en arena** (`9W / 0D / 3L`). En la batería intensiva, los agentes compilados alcanzaron **35W / 5D / 0L (93.8 %, cero derrotas)** en Tic-Tac-Toe y **20W / 0D / 0L (100.0 % de victorias)** en Cuatro en Raya frente a un oponente aleatorio.

En cuanto al rendimiento puro sobre un procesador Intel Core 2 Duo T6670 a 2.20 GHz:

- En **Tic-Tac-Toe estándar**, **x86-64 ASM (SSE2)** resulta **220.9×** más rápido que Python puro (**286,710 sim/s** frente a **1,246 sim/s**), superando en **1.50×** a C++20 estándar (`-O3`) y en **1.62×** a Rust (`--release`).
- En **Cuatro en Raya estándar**, **x86-64 ASM (SSE2)** alcanza **162.0×** sobre Python puro (**137,905 sim/s** frente a **887 sim/s**), superando en **1.59×** a C++20 estándar (`-O3`) y en **1.80×** a Rust (`--release`).
- **Python + NumPy** acelera el entrenamiento matricial en **51×–53×** respecto a Python puro, pero solo logra **7.7×–7.9×** en el tiempo total porque el recorrido de árbol de **MCTS** sigue ejecutándose en el intérprete de Python.
- Al habilitar `-ffast-math` en C++20 —permitiendo al compilador reasociar sumas de punto flotante, auto-vectorizar y fusionar bucles—, **C++20 `-ffast-math`** llega a **255.8×** (Tic-Tac-Toe) y **167.6×** (Connect-4), logrando el mejor tiempo global en entrenamiento intensivo mientras **x86-64 ASM (SSE2)** mantiene la mayor tasa de simulaciones por segundo en el *self-play* estándar.

# Arquitectura AlphaZero compartida {short="Arquitectura AlphaZero"}

![Ilustración geométrica de un árbol de búsqueda MCTS conectado a una red neuronal de dos cabezas](charts/apertura-1.svg)

> «La belleza de AlphaZero radica en sustituir décadas de heurísticas humanas por un único ciclo virtuoso entre intuición neuronal y cálculo deliberativo.»
>
> — Principio de diseño de *AlphaZeroBasic*

> [!SIDE] En este capítulo
> 1. Codificación canónica de los dos juegos
> 2. Red neuronal dual Política + Valor en `float32`
> 3. Búsqueda MCTS con PUCT y ruido Dirichlet
> 4. Entorno de hardware, compiladores y metodología

Para garantizar una comparación científica justa (*apples-to-apples*), las cuatro implementaciones comparten exactamente el mismo algoritmo, los mismos hiperparámetros, el mismo orden de inicialización de pesos y la misma secuencia pseudoaleatoria `xorshift64*`.[^c1n1]

```mermaid wide
flowchart LR
  A["Auto-juego MCTS<br/>PUCT + Dirichlet(0.5)"] --> B["Buffer circular<br/>(estado, π, z)"]
  B --> C["Entrenamiento<br/>Mini-batch SGD + Momentum"]
  C --> D["Red Dual<br/>Política P y Valor v"]
  D --> A
  D --> E["Evaluación Arena<br/>vs. oponente aleatorio"]
```

Figura: Ciclo completo de aprendizaje por refuerzo de AlphaZero implementado de forma idéntica en Python, C++20, Rust y x86-64 ASM.

## Representación canónica de los juegos

Ambos juegos se codifican siempre desde la **perspectiva canónica del jugador en turno**, de modo que la red neuronal nunca necesita aprender por separado a jugar con el primer o el segundo símbolo:

> [!TERM] Perspectiva canónica
> Transformación del tablero en planos binarios relativos al jugador que mueve en el estado actual (piezas propias en el plano 0, piezas rivales en el plano 1), simplificando la simetría de roles.

- **Tic-Tac-Toe (`ttt`):** tablero $3 \times 3$ con 9 acciones posibles. El estado se codifica en **27 floats** (tres planos de 9 celdas: piezas propias `0..8`, piezas del rival `9..17` y casillas vacías `18..26`), alineados con un cero de relleno a **28 floats** ($7 \times 4$) para habilitar operaciones vectoriales SSE2 sin cola escalar.
- **Cuatro en Raya (`c4`):** tablero $6 \times 7$ con gravedad y 7 acciones por columna. El estado se codifica en **84 floats** ($21 \times 4$, múltiplo exacto de 4): piezas propias (`0..41`) y piezas del rival (`42..83`).

## Red neuronal dual en precisión simple

La red compartida utiliza aritmética `float32` y dos capas ocultas de ancho $H = 64$ (múltiplo exacto de 16 bloques de 4 floats SSE2):

- **Tronco compartido:** `Linear(D_in -> 64) + ReLU` seguido de `Linear(64 -> 64) + ReLU`.
- **Cabeza de Política:** `Linear(64 -> A)` seguida de *Softmax* enmascarado sobre jugadas legales para obtener las probabilidades a priori $P(s, a)$.
- **Cabeza de Valor:** `Linear(64 -> 1)` seguida de $\tanh$, estimando el resultado esperado $v(s) \in [-1, 1]$.
- **Capacidad:** 6,602 parámetros entrenables en Tic-Tac-Toe y 10,120 en Cuatro en Raya, inicializados con He/Xavier determinista.

> [!NOTE] Función de pérdida y optimizador de AlphaZero
> La red minimiza conjuntamente el error cuadrático medio sobre el resultado final $z \in \{-1, 0, +1\}$, la entropía cruzada frente a la distribución de visitas $\pi$ producida por MCTS y la penalización $L_2$ sobre los pesos:
>
> $$
> L = (z - v)^2 - \sum_{a} \pi_a \log(p_a + 10^{-7}) + \frac{\lambda}{2}\|W\|_2^2
> $$
>
> El entrenamiento usa **Mini-batch SGD** (`batch_size = 32`, `lr = 0.01`) con **Momentum** ($\mu = 0.9$) y *weight decay* $\lambda = 10^{-4}$, siguiendo fielmente la formulación original de Silver et al. (2017/2018).[^c1n2]

## Búsqueda MCTS con PUCT y ruido Dirichlet

En cada jugada, el motor construye un árbol de búsqueda mediante simulaciones que encadenan selección, expansión/evaluación neuronal y retropropagación Negamax ($v \leftarrow -v$ al subir cada nivel).

> [!TERM] PUCT
> *Predictor + Upper Confidence bounds applied to Trees*: criterio que equilibra explotación del valor medio $Q(s,a)$ con exploración guiada por la política previa $P(s,a)$ de la red.

La acción elegida en cada nodo interno maximiza:

$$
a^* = \arg\max_{a \in \text{legales}(s)} \left( Q(s, a) + c_{\text{puct}} \cdot P(s, a) \cdot \frac{\sqrt{N(s)}}{1 + N(s, a)} \right), \quad c_{\text{puct}} = 1.5
$$

Durante el auto-juego se añade ruido de exploración en la raíz mediante la mezcla $(1 - \varepsilon) P + \varepsilon \cdot \eta$ con $\varepsilon = 0.25$ y $\eta \sim \text{Dirichlet}(0.5)$, generado de manera exacta a través de $\text{Gamma}(0.5, 1) = \frac{1}{2} Z^2$ donde $Z \sim \mathcal{N}(0, 1)$ proviene de Box-Muller. Los primeros 4 movimientos en Tic-Tac-Toe y 10 en Cuatro en Raya se muestrean proporcionalmente a las visitas ($\tau = 1$); el resto de la partida y toda la evaluación en arena emplean selección codiciosa ($\tau \to 0$).

## Entorno de pruebas y metodología

Todos los experimentos se ejecutaron en el mismo equipo físico y cada motor cronometró internamente sus fases (*self-play*, entrenamiento y evaluación) mediante relojes monotónicos de alta resolución (`time.perf_counter`, `std::chrono::steady_clock`, `std::time::Instant` y Win32 `QueryPerformanceCounter`).

| Componente | Especificación |
| :--- | :--- |
| **CPU** | Intel® Core™2 Duo T6670 @ 2.20 GHz (2 núcleos / 2 hilos, arquitectura Penryn x86-64) |
| **Extensiones SIMD** | SSE, SSE2, SSE3, SSSE3, SSE4.1 (**sin AVX / AVX2 / FMA**) |
| **Memoria RAM** | 7.84 GB |
| **Sistema Operativo** | Microsoft Windows 10 Home (10.0.19045, x64) |
| **Python** | CPython 3.12.6 + NumPy 2.1.1 |
| **C++20** | MinGW-w64 `g++` 16.2.0 (`-O3 -std=c++20 -march=native` y variante `-ffast-math`) |
| **Rust** | `rustc` / `cargo` 1.100.1 (`--release`, `lto = true`, `codegen-units = 1`, `-C target-cpu=native`) |
| **ASM x86-64** | GNU Assembler (`as`) 2.47 (sintaxis Intel, ABI Windows x64, kernels SSE2 8-wide en 5 módulos `.s`) |

Table: Especificaciones de hardware, sistema operativo y cadenas de compilación empleadas en el banco de pruebas.

En la batería estándar se realizó 1 corrida para Python puro, 1 calentamiento + 3 corridas cronometradas para Python+NumPy y 1 calentamiento + 5 corridas cronometradas para cada binario compilado; todas las tablas reportan la **mediana** para eliminar picos esporádicos del planificador del sistema operativo.

[^c1n1]: El generador `xorshift64*` multiplica el estado tras los tres desplazamientos por la constante `0x2545F4914F6CDD1D` y extrae 24 bits de mantisa para obtener flotantes uniformes en $(0, 1)$, evitando valores exactos en los extremos que provocarían $\log(0) = -\infty$.

[^c1n2]: Silver, D., Hubert, T., Schrittwieser, J. et al., «A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play», *Science*, vol. 362, n.º 6419, pp. 1140–1144, 2018.

# Resultados en carga estándar {short="Carga estándar"}

![Gráfico abstracto de barras horizontales en cascada representando la aceleración entre lenguajes](charts/apertura-2.svg)

> «Medir antes de opinar convierte las preferencias de lenguaje en hechos reproducibles.»
>
> — Regla de oro de la ingeniería de rendimiento

> [!SIDE] En este capítulo
> 1. Comparativa de los 6 ejecutores en Tic-Tac-Toe
> 2. Comparativa de los 6 ejecutores en Cuatro en Raya
> 3. Verificación de paridad numérica y tasa de simulaciones

La primera batería de pruebas ejecuta la **misma carga de trabajo completa** (auto-juego + entrenamiento + evaluación en arena) en los seis ejecutores, desde Python puro interpretado hasta ensamblador x86-64 escrito a mano.

![Comparativa de tiempos totales en escala logarítmica y factor de aceleración respecto a Python puro para Tic-Tac-Toe y Cuatro en Raya.](charts/standard_comparison.svg#wide)

## Tic-Tac-Toe (3×3)

La configuración estándar para Tic-Tac-Toe consiste en **4 iteraciones × 10 partidas de auto-juego × 40 simulaciones MCTS por jugada**, **5 épocas** de entrenamiento por iteración (`batch_size = 32`) y **20 partidas de evaluación** (10 como primer jugador y 10 como segundo, con 25 simulaciones por jugada) frente a un oponente aleatorio.

> [!PULL]
> «En Tic-Tac-Toe, pasar de Python puro a ensamblador x86-64 SSE2 multiplica la velocidad total por 220.9× y eleva el rendimiento de MCTS de 1,246 a 286,710 simulaciones por segundo.»

| Implementación | Total (ms) | Self-Play (ms) | Entreno (ms) | Eval (ms) | Sims / s | Speedup | Pérdida (P / V) | Arena vs Random |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **Python (Puro)** | 19,509.86 | 8,603.06 | 9,504.14 | 1,402.62 | 1,246.1 | 1.0× | 1.8287 / 0.3017 | 16W/4D/0L (90.0 %) |
| **Python (NumPy)** | 2,539.27 | 1,994.42 | 180.76 | 271.18 | 5,375.0 | 7.7× | 1.8287 / 0.3017 | 16W/4D/0L (90.0 %) |
| **Rust (`--release`)** | 142.98 | 75.43 | 56.81 | 11.12 | 146,368.2 | 136.5× | 1.7916 / 0.3295 | 17W/1D/2L (87.5 %) |
| **C++20 (`-O3` IEEE)** | 132.61 | 70.34 | 50.70 | 10.28 | 156,955.1 | 147.1× | 1.7916 / 0.3295 | 17W/1D/2L (87.5 %) |
| **x86-64 ASM (SSE2)** | **88.31** | **38.51** | 43.61 | 5.28 | **286,710.1** | **220.9×** | 1.7916 / 0.3295 | 17W/1D/2L (87.5 %) |
| **C++20 (`-ffast-math`)** | **76.28** | 39.14 | **32.01** | **4.35** | 282,086.7 | **255.8×** | 1.7916 / 0.3295 | 17W/1D/2L (87.5 %) |

Table: Tiempos medianos, rendimiento de búsqueda y calidad de juego en Tic-Tac-Toe estándar (semilla 42).

Destaca que los cuatro binarios compilados (`rust`, `cpp`, `cpp-fastmath` y `asm`) reproducen exactamente las mismas pérdidas (`1.7916` / `0.3295`) y exactamente el mismo resultado en arena (`17W / 1D / 2L`), mientras `python-pure` y `python-numpy` coinciden entre sí de forma exacta (`1.8287` / `0.3017`, `16W / 4D / 0L`).[^c2n1]

## Cuatro en Raya / Connect-4 (6×7)

En Cuatro en Raya la dimensión de entrada casi se triplica (`84` frente a `27` floats) y las partidas son mucho más largas. La configuración estándar emplea **3 iteraciones × 6 partidas × 30 simulaciones**, **4 épocas** de entrenamiento y **12 partidas de evaluación** con 20 simulaciones por movimiento.

| Implementación | Total (ms) | Self-Play (ms) | Entreno (ms) | Eval (ms) | Sims / s | Speedup | Pérdida (P / V) | Arena vs Random |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **Python (Puro)** | 21,056.62 | 11,596.16 | 7,341.45 | 2,118.96 | 887.4 | 1.0× | 1.8552 / 0.2450 | 9W/0D/3L (75.0 %) |
| **Python (NumPy)** | 2,655.17 | 2,144.13 | 143.84 | 377.74 | 4,799.2 | 7.9× | 1.8552 / 0.2450 | 9W/0D/3L (75.0 %) |
| **Rust (`--release`)** | 234.05 | 147.31 | 58.85 | 26.91 | 69,853.9 | 90.0× | 1.8552 / 0.2450 | 9W/0D/3L (75.0 %) |
| **C++20 (`-O3` IEEE)** | 207.01 | 134.07 | 48.52 | 24.40 | 76,751.1 | 101.7× | 1.8552 / 0.2450 | 9W/0D/3L (75.0 %) |
| **x86-64 ASM (SSE2)** | **129.98** | **74.62** | 42.19 | 13.35 | **137,905.0** | **162.0×** | 1.8552 / 0.2450 | 9W/0D/3L (75.0 %) |
| **C++20 (`-ffast-math`)** | **125.60** | 78.78 | **32.05** | **10.94** | 130,609.6 | **167.6×** | 1.8552 / 0.2450 | 9W/0D/3L (75.0 %) |

Table: Tiempos medianos y paridad numérica exacta en Cuatro en Raya estándar (semilla 42, 10,290 simulaciones de auto-juego y 343 muestras).

> [!NOTE] Paridad absoluta de extremo a extremo
> En Cuatro en Raya estándar, **los seis ejecutores** —desde el intérprete puro de Python hasta los 5 archivos de ensamblador x86-64 escritos a mano— ejecutaron exactamente **10,290 simulaciones de auto-juego**, generaron **343 muestras**, convergieron a la misma pérdida (`1.8552` / `0.2450`) y disputaron las mismas 12 partidas de arena (`9W / 0D / 3L`). Esto descarta cualquier atajo algorítmico o diferencia de lógica en las mediciones de velocidad.

[^c2n1]: La diferencia mínima entre Python y los compilados en Tic-Tac-Toe proviene de que `math.sqrt`, `math.log` y `math.cos` en Python operan en `float64`, mientras que C++, Rust y ASM usan `sqrtf`, `logf` y `cosf` en `float32`. Una diferencia de 1 ULP en el ruido Dirichlet inicial rompe un empate en un nodo MCTS, bifurcando la trayectoria de auto-juego.

# Carga intensiva y convergencia {short="Carga intensiva"}

![Tablero estilizado de Cuatro en Raya con una diagonal ganadora de cuatro fichas](charts/apertura-3.svg)

> «Cuando un motor ejecuta cien mil simulaciones por segundo, el aprendizaje deja de ser una demostración teórica y se convierte en dominio efectivo del juego.»
>
> — Observación del banco de pruebas intensivo

> [!SIDE] En este capítulo
> 1. Desglose temporal por fase (Self-Play, Entreno y Eval)
> 2. Convergencia a cero derrotas en Tic-Tac-Toe
> 3. Dominio perfecto (100 %) en Cuatro en Raya
> 4. Curvas de entrenamiento por iteración (todos los lenguajes)

En la carga estándar los binarios nativos terminan en apenas 75–235 ms, un rango donde la variabilidad del sistema operativo todavía influye. Para obtener mediciones de baja varianza y comprobar la **convergencia real del aprendizaje de AlphaZero**, se diseñó una batería intensiva sobre los cuatro ejecutables compilados (1 calentamiento + 3 corridas cronometradas).

![Desglose por fase en carga intensiva (Self-Play, Entrenamiento y Evaluación) para Rust, C++20 IEEE-754, C++20 -ffast-math y x86-64 ASM.](charts/compiled_intensive.svg#wide)

## Tic-Tac-Toe intensivo

Con **10 iteraciones × 30 partidas × 80 simulaciones**, **8 épocas** de entrenamiento y **40 partidas de evaluación** (50 simulaciones por jugada), cada motor ejecuta **173,600 simulaciones MCTS** y procesa **2,170 posiciones** en el *replay buffer*.

| Implementación | Total (ms) | Self-Play (ms) | Entreno (ms) | Eval (ms) | Sims / s | Rel. a Rust | Pérdida (P / V) | Arena vs Random |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **Rust (`--release`)** | 2,450.63 | 899.27 | 1,517.19 | 35.42 | 193,045.9 | 1.00× | 1.1623 / 0.1540 | **35W/5D/0L (93.8 %)** |
| **C++20 (`-O3` IEEE)** | 2,137.93 | 807.15 | 1,301.16 | 29.58 | 215,079.0 | 1.15× | 1.1623 / 0.1542 | **35W/5D/0L (93.8 %)** |
| **x86-64 ASM (SSE2)** | 1,743.95 | 469.73 | 1,245.30 | 18.84 | 369,570.5 | **1.41×** | 1.1623 / 0.1542 | **35W/5D/0L (93.8 %)** |
| **C++20 (`-ffast-math`)** | **1,235.85** | **371.26** | **855.74** | **13.95** | **467,596.5** | **1.98×** | 1.1623 / 0.1542 | **35W/5D/0L (93.8 %)** |

Table: Rendimiento y convergencia en Tic-Tac-Toe intensivo (300 partidas de auto-juego, 173,600 simulaciones, 40 partidas en arena).

La pérdida de política cae de `1.79` a **`1.16`** y la pérdida de valor de `0.33` a **`0.15`**. En la arena, los cuatro motores terminan invictos (**35 victorias, 5 empates y 0 derrotas**, 93.8 % de puntuación) en menos de 2.5 segundos de reloj.

## Cuatro en Raya intensivo

Con **8 iteraciones × 15 partidas × 60 simulaciones**, **6 épocas** de entrenamiento y **20 partidas de evaluación** (40 simulaciones por jugada), los motores completan ~133,600 simulaciones MCTS sobre el tablero $6 \times 7$.

> [!PULL]
> «Tras solo 120 partidas de auto-juego —en menos de dos segundos de cálculo en ASM o C++—, el agente de Cuatro en Raya logra 20 victorias y 0 derrotas (100 %) frente al oponente aleatorio.»

| Implementación | Total (ms) | Self-Play (ms) | Entreno (ms) | Eval (ms) | Sims / s | Rel. a Rust | Pérdida (P / V) | Arena vs Random |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **Rust (`--release`)** | 3,302.62 | 1,816.07 | 1,378.28 | 108.22 | 73,741.8 | 1.00× | 1.6082 / 0.2949 | **20W/0D/0L (100.0 %)** |
| **C++20 (`-O3` IEEE)** | 2,949.53 | 1,687.87 | 1,177.44 | 81.29 | 79,129.2 | 1.12× | 1.6031 / 0.2501 | **20W/0D/0L (100.0 %)** |
| **x86-64 ASM (SSE2)** | 1,928.30 | 894.74 | 995.23 | 44.75 | 149,272.9 | **1.71×** | 1.6031 / 0.2501 | **20W/0D/0L (100.0 %)** |
| **C++20 (`-ffast-math`)** | **1,536.02** | **757.65** | **728.05** | **39.13** | **176,282.1** | **2.15×** | 1.6031 / 0.2501 | **20W/0D/0L (100.0 %)** |

Table: Rendimiento y convergencia en Cuatro en Raya intensivo (120 partidas de auto-juego, ~133,600 simulaciones, 20 partidas en arena).

En ambos experimentos intensivos la desviación estándar entre corridas fue inferior al **2 %**, confirmando la estabilidad de las diferencias medidas entre los cuatro ejecutables.[^c3n1]

## Curvas de entrenamiento por iteración

Para observar cómo evolucionan los parámetros clave de AlphaZero **iteración a iteración** en **todos los lenguajes simultáneamente** (incluyendo Python puro y Python+NumPy), se registró una traza completa (`--trace`) durante **8 iteraciones en Tic-Tac-Toe** (`8 partidas × 25 sims`, 5 épocas) y **6 iteraciones en Cuatro en Raya** (`4 partidas × 20 sims`, 4 épocas), empleando la misma semilla determinista `42`. Las figuras siguientes muestran **una sola gráfica por parámetro** con los seis ejecutores superpuestos.

![Evolución de la pérdida de política (entropía cruzada) por iteración para todos los lenguajes en Tic-Tac-Toe (8 iteraciones) y Cuatro en Raya (6 iteraciones).](charts/curve_policy_loss.svg#wide)

![Evolución de la pérdida de valor (error cuadrático medio) por iteración para todos los lenguajes en Tic-Tac-Toe y Cuatro en Raya.](charts/curve_value_loss.svg#wide)

En ambas curvas de pérdida se aprecia un resultado notable: **los seis ejecutores trazan exactamente la misma trayectoria hasta el cuarto decimal** (en Tic-Tac-Toe la pérdida de política desciende de `2.2098` a `1.4426` y la de valor de `0.8559` a `0.3292`; en Cuatro en Raya, de `1.9006` a `1.8200` y de `0.6560` a `0.3538`, respectivamente). La superposición de los seis marcadores funciona así como una prueba visual directa de equivalencia algorítmica.

> [!SIDE] Crecimiento del buffer
> En cada iteración se entrenan todas las posiciones acumuladas en el *replay buffer* (`47 → 394` muestras en TTT; `67 → 447` en C4), por lo que el coste de entrenamiento crece de forma aproximadamente lineal con la iteración.

![Tiempo total por iteración (self-play + entrenamiento) en escala logarítmica para todos los lenguajes en Tic-Tac-Toe y Cuatro en Raya.](charts/curve_iter_time.svg#wide)

![Rendimiento de búsqueda MCTS (simulaciones por segundo, escala logarítmica) por iteración para todos los lenguajes en Tic-Tac-Toe y Cuatro en Raya.](charts/curve_throughput.svg#wide)

Las dos curvas de rendimiento en escala logarítmica revelan el comportamiento dinámico de cada plataforma a lo largo del entrenamiento:

- **Escalado del tiempo por iteración:** conforme crece el *replay buffer*, el tiempo por iteración aumenta de manera pronunciada en **Python puro** (de `1.83 s` a `7.74 s` por iteración en TTT), mientras en **Python+NumPy** el crecimiento es mucho más suave gracias a la vectorización BLAS del entrenamiento matricial (`303 ms` a `465 ms`). Los motores compilados y **x86-64 ASM** permanecen entre una y dos órdenes de magnitud por debajo durante todo el ciclo (`12–44 ms` por iteración en TTT).
- **Estabilidad del rendimiento MCTS (`sim/s`):** a diferencia del entrenamiento, el *self-play* mantiene una tasa de simulaciones por segundo prácticamente plana a través de todas las iteraciones, con **x86-64 ASM (SSE2)** y **C++20 `-ffast-math`** operando de forma sostenida por encima de **100,000–350,000 sim/s**, **C++20 IEEE** y **Rust** en el rango de **60,000–175,000 sim/s**, **Python+NumPy** en **2,700–4,800 sim/s** y **Python puro** alrededor de **500–1,400 sim/s**.[^c3n2]

[^c3n1]: Las desviaciones estándar completas y los tiempos individuales de cada corrida están registrados en `benchmarks/results.json`. Por ejemplo, en Cuatro en Raya intensivo la desviación estándar fue de 21.4 ms (Rust), 19.4 ms (C++ IEEE), 17.8 ms (C++ `-ffast-math`) y 29.9 ms (ASM).

[^c3n2]: Para mitigar la variabilidad del temporizador del sistema operativo en iteraciones de pocos milisegundos, las trazas de los cuatro binarios compilados corresponden a la mediana punto a punto de 9 corridas tras 2 calentamientos (3 corridas tras 1 calentamiento en Python+NumPy; 1 corrida en Python puro), almacenadas en `benchmarks/curves.json`.

# Análisis técnico y microarquitectura {short="Análisis técnico"}

![Diagrama abstracto de dos registros vectoriales SSE2 de 4 carriles convergiendo en una reducción escalar](charts/apertura-4.svg)

> «La diferencia entre un programa rápido y uno extraordinariamente rápido suele esconderse en una única restricción del estándar de punto flotante.»
>
> — Nota sobre vectorización IEEE-754

> [!SIDE] En este capítulo
> 1. El cuello de botella MCTS en Python + NumPy
> 2. Por qué ASM SSE2 supera a C++ `-O3` y Rust IEEE-754
> 3. Cómo C++ `-ffast-math` supera al ASM modular
> 4. C++20 vs. Rust y comparativa cualitativa

Más allá de los números brutos, los resultados desglosados por fase revelan cuatro lecciones fundamentales sobre intérpretes, compiladores modernos y arquitectura x86-64.

## El cuello de botella de MCTS en Python + NumPy

Al observar el desglose de la carga estándar, salta a la vista una asimetría notable en `python-numpy`:

- En la fase de **entrenamiento (`train_batch`)**, NumPy procesa los 32 ejemplos del mini-lote en una sola multiplicación matricial delegada a C/BLAS (`H1 = X @ W1.T`), reduciendo el tiempo de `9,504 ms` a `181 ms` (**52.6×** en Tic-Tac-Toe) y de `7,341 ms` a `144 ms` (**51.0×** en Cuatro en Raya).
- En la fase de ***self-play* (MCTS)**, sin embargo, cada hoja del árbol se evalúa de una en una (`batch = 1`) intercalada con miles de operaciones en Python puro: selección PUCT, clonación de tableros e instanciación de nodos `MCTSNode`. El *overhead* del intérprete limita la ganancia global de NumPy a **7.7×–7.9×**.

## Por qué x86-64 ASM (SSE2) vence a C++ (`-O3`) y Rust (`--release`)

Este es el hallazgo técnico más revelador del experimento: nuestro ensamblador escrito a mano es entre **1.23× y 1.71× más rápido** que dos compiladores de última generación (`g++ 16.2` y `rustc 1.100`) con optimización máxima activada.

> [!TERM] Asociatividad IEEE-754
> En aritmética de punto flotante finita, $(a + b) + c$ puede diferir de $a + (b + c)$ por redondeo. Los compiladores conformes a IEEE-754 no pueden reordenar sumas sin permiso explícito del programador.

Debido a esa regla, ni GCC (`-O3`) ni LLVM (`--release`) pueden transformar el bucle escalar `for (i) s += row[i] * x[i]` en una suma vectorial paralela de 4 carriles SSE2 (`mulps`/`addps`), viéndose obligados a emitir instrucciones escalares (`mulss`/`addss`) de 1 float por operación.

En cambio, en `asm/nn.s` implementamos explícitamente los kernels `dot_f32_sse2` y `axpy_f32_sse2` con **SIMD SSE2 de 4 floats por instrucción desenrollado 2× (8 floats por iteración)** y dos acumuladores independientes (`xmm0` y `xmm1`) que saturan el *pipeline* de ejecución del Core 2 Duo ocultando la latencia de 3 ciclos de `addps`. El resultado directo es casi el **doble de simulaciones por segundo** frente a C++ y Rust en modo estricto (`149k` frente a `79k` y `74k` sim/s en Cuatro en Raya intensivo).

## Por qué C++20 `-ffast-math` supera al ASM modular en entrenamiento

Al compilar el mismo `cpp/main.cpp` con `-ffast-math`, levantamos la restricción de asociatividad en GCC. Una vez desbloqueada la auto-vectorización SSE2/SSE4.1, el compilador aplica automáticamente dos optimizaciones adicionales que nuestra versión modular de ASM mantuvo separadas por claridad:

> [!TERM] Fusión de bucles (*Loop Fusion*)
> Combinación de dos recorridos independientes sobre la misma estructura de datos en un único bucle, reduciendo fallos de caché L1 y el coste de control de iteración.

1. ***Inlining* total:** en `asm/nn.s`, `nn_train_batch` invoca `dot_f32_sse2` y `axpy_f32_sse2` mediante `call`/`ret` en cada fila (decenas de millones de llamadas en la batería intensiva). GCC inserta todo el cuerpo *inline*, suprimiendo el coste de llamada y preservación de registros.
2. **Fusión de bucles en retropropagación:** en C++, el cálculo simultáneo de `gW2[j][i] += dj * h1[i]` y `dh1[i] += dj * W2[j][i]` comparte el mismo bucle y mantiene `dj` en registro; en el ASM modular se ejecutaron dos llamadas consecutivas a `axpy_f32_sse2`.

> [!NOTE] La lección práctica sobre ensamblador frente a compiladores
> Escribir ensamblador SIMD a mano permite superar fácilmente a compiladores restringidos por las garantías estrictas de IEEE-754. Sin embargo, cuando el compilador recibe libertad para reasociar operaciones (`-ffast-math`) y realizar *inlining* + fusión de bucles a través de toda la función, igualar o batir al compilador en ASM exige sacrificar modularidad y escribir bucles monolíticos a medida.

## C++20 frente a Rust y balance cualitativo

En igualdad estricta de condiciones (IEEE-754 y `target-cpu=native`), **C++20 y Rust muestran un rendimiento muy cercano**, con una ventaja del **8 % al 15 %** a favor de GCC 16.2 sobre LLVM/rustc en este procesador Penryn, atribuible principalmente a comprobaciones residuales de límites (*bounds checks*) en algunos accesos indexados de Rust dentro de los bucles de MCTS y retropropagación. A cambio, Rust garantiza seguridad de memoria en tiempo de compilación y se construyó sin una sola dependencia externa.

| Dimensión | Python (Puro / NumPy) | C++20 | Rust | x86-64 ASM (SSE2) |
| :--- | :--- | :--- | :--- | :--- |
| **Tamaño del código** | ~450 LOC | ~560 LOC | ~620 LOC | ~1,300 LOC (5 módulos `.s`) |
| **Velocidad relativa (C4)** | 1× / 7.9× | 102× (168× `-ffast-math`) | 90× | **162×** (manual) |
| **Portabilidad** | Alta (multiplataforma) | Alta (recompilar) | Alta (recompilar) | Baja (Windows x64 ABI + x86-64) |
| **Seguridad de memoria** | Alta (GC) | Manual | Alta (*borrow checker*) | Ninguna (manual y alineación 16B) |
| **Caso de uso ideal** | Prototipado y docencia | Máximo rendimiento con compilador | Producción segura y rápida | Kernels SIMD críticos y estudio de CPU |

Table: Comparativa cualitativa de productividad, mantenibilidad y rendimiento entre las cuatro implementaciones.

---

En definitiva, una estrategia híbrida explica por qué la industria moderna de IA opera como lo hace: **Python** para orquestación y experimentación rápida, respaldado por núcleos críticos en **C++ o Rust** compilados con vectorización agresiva, reservando el **ensamblador a mano** para micro-kernels de álgebra lineal donde cada ciclo del *pipeline* cuenta.[^c4n1]

[^c4n1]: En la arquitectura del Core 2 Duo T6670 (Penryn), la ausencia de instrucciones AVX/FMA limita el ancho SIMD máximo a 128 bits (4 floats `float32` por registro `xmm`). En procesadores modernos con AVX2 + FMA3 (256 bits) o AVX-512, el factor de aceleración vectorial frente al código escalar sería entre 2× y 4× aún mayor.

[[backmatter]]

# Reproducibilidad y artefactos

Todos los motores, scripts de compilación, generadores de gráficos y mediciones crudas forman parte del repositorio [AlphaZeroBasic](https://github.com/imontene/AlphaZeroBasic) en GitHub. Para reproducir integralmente las tablas y figuras de este informe en Windows con MinGW-w64 y Python 3.12:

```powershell
# 1. Compilar C++20 (IEEE-754 y -ffast-math)
powershell -ExecutionPolicy Bypass -File cpp\build.ps1

# 2. Compilar Rust (--release, nativo)
$env:PATH = "C:\msys64\mingw64\bin;" + $env:PATH
$env:RUSTFLAGS = "-C target-cpu=native"
Push-Location rust; cargo build --release; Pop-Location

# 3. Ensamblar y enlazar el motor x86-64 ASM
powershell -ExecutionPolicy Bypass -File asm\build.ps1

# 4. Ejecutar benchmarks, trazas por iteración y regenerar gráficos
python benchmarks\run_benchmarks.py
python benchmarks\run_curves.py
python benchmarks\generate_charts.py
python benchmarks\generate_curve_charts.py
python benchmarks\generate_openers.py

# 5. Renderizar este informe a PDF con @imontene/mdrender
mdrender docs\INFORME_BENCHMARK.md --theme popular_science -o docs\INFORME_BENCHMARK.pdf
```

### Inventario de artefactos del repositorio

- `python/alphazero.py` y `python/play.py`: motor AlphaZero en Python (puro y NumPy) más interfaz interactiva de consola.
- `cpp/main.cpp` y `cpp/build.ps1`: implementación en C++20 y script de compilación dual.
- `rust/src/main.rs` y `rust/Cargo.toml`: implementación en Rust sin dependencias externas.
- `asm/{defs.inc,rng.s,games.s,nn.s,mcts.s,main.s}`: implementación modular 100 % en ensamblador x86-64 con SIMD SSE2.
- `benchmarks/results.json` y `benchmarks/curves.json`: registros completos en JSON de los benchmarks agregados y de las trazas por iteración para todos los lenguajes.
