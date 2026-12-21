# AlphaZeroBasic

Experimentos básicos de la arquitectura **AlphaZero** implementados desde cero para **Tic-Tac-Toe (3×3)** y **Cuatro en Raya / Connect-4 (6×7)** en cuatro lenguajes para estudiar su rendimiento comparativo:

1. **Python** (`python-pure` y `python-numpy`)
2. **C++20** (`-O3 -march=native` y variante `-ffast-math`)
3. **Rust** (`--release`, cero dependencias externas)
4. **Ensamblador x86-64 puro (ASM)** (sintaxis Intel GAS + SIMD SSE2 escrito a mano, sin código C/C++)

---

## Resultados Destacados

Medidos en un **Intel Core 2 Duo T6670 @ 2.20 GHz (SSE4.1, sin AVX)** sobre carga estándar idéntica (semilla determinista `42`). Consulta el análisis completo y las gráficas en [docs/INFORME_BENCHMARK.md](docs/INFORME_BENCHMARK.md) o en su edición maquetada en PDF [docs/INFORME_BENCHMARK.pdf](docs/INFORME_BENCHMARK.pdf) (generada con `@imontene/mdrender`, tema `popular_science`).

### Tic-Tac-Toe (3×3) y Cuatro en Raya (6×7) — Carga Estándar

| Implementación | TTT Total (ms) | TTT Speedup | C4 Total (ms) | C4 Speedup | C4 Sims/s |
|---|---:|---:|---:|---:|---:|
| **Python (Puro)** | 19,509.9 | 1.0× | 21,056.6 | 1.0× | 887 |
| **Python (NumPy)** | 2,539.3 | 7.7× | 2,655.2 | 7.9× | 4,799 |
| **Rust (`--release`)** | 143.0 | 136.5× | 234.1 | 90.0× | 69,854 |
| **C++20 (`-O3` IEEE)** | 132.6 | 147.1× | 207.0 | 101.7× | 76,751 |
| **x86-64 ASM (SSE2)** | **88.3** | **220.9×** | **130.0** | **162.0×** | **137,905** |
| **C++20 (`-ffast-math`)** | **76.3** | **255.8×** | **125.6** | **167.6×** | 130,610 |

En carga intensiva, los motores entrenados logran **35W / 5D / 0L (93.8%)** en Tic-Tac-Toe y **20W / 0D / 0L (100.0%)** en Cuatro en Raya contra un jugador aleatorio.

![Comparativa de tiempos en escala logarítmica](docs/charts/standard_comparison.svg)

---

## Arquitectura AlphaZero Implementada

Todas las versiones implementan exactamente el mismo algoritmo:

- **Red Neuronal Dual (`float32`):**
  - Entrada canónica: `27` floats (3 planos: propio, rival, vacío) en Tic-Tac-Toe; `84` floats (2 planos) en Connect-4.
  - Tronco compartido: `Linear(D_in -> 64) + ReLU -> Linear(64 -> 64) + ReLU`.
  - Cabeza de Política: `Linear(64 -> A)` + *Masked Softmax*.
  - Cabeza de Valor: `Linear(64 -> 1)` + `tanh`.
- **Búsqueda MCTS:** PUCT ($c_{\text{puct}} = 1.5$), ruido $\text{Dirichlet}(0.5)$ en la raíz durante *self-play*, retropropagación Negamax y temperatura de exploración.
- **Entrenamiento:** *Replay buffer* circular (hasta 4,096 estados), pérdida combinada Cross-Entropy + MSE + regularización L2 ($10^{-4}$), optimizador Mini-batch SGD con Momentum ($0.9$).
- **PRNG determinista:** `xorshift64*` idéntico en los 4 lenguajes para validar paridad numérica.

---

## Estructura del Repositorio

```text
AlphaZeroBasic/
├── python/
│   ├── alphazero.py            # Motor AlphaZero (backends --backend pure y --backend numpy)
│   └── play.py                 # CLI interactiva para jugar contra AlphaZero
├── cpp/
│   ├── main.cpp                # Motor AlphaZero en C++20
│   └── build.ps1               # Script de compilación (IEEE-754 y -ffast-math)
├── rust/
│   ├── Cargo.toml              # Sin dependencias externas (std puro)
│   └── src/main.rs             # Motor AlphaZero en Rust
├── asm/
│   ├── defs.inc                # Constantes y offsets de estructuras (alineación 16B)
│   ├── rng.s                   # xorshift64*, Box-Muller y Dirichlet(0.5) en x86-64
│   ├── games.s                 # Reglas y codificación de Tic-Tac-Toe y Connect-4
│   ├── nn.s                    # Red dual + backprop + SGD con kernels SIMD SSE2 8-wide
│   ├── mcts.s                  # Búsqueda MCTS PUCT + Negamax en x86-64
│   ├── main.s                  # Bucle AlphaZero, arena, CLI y temporización Win32 QPC
│   └── build.ps1               # Ensamblado con GNU `as` y enlazado con `gcc`
├── benchmarks/
│   ├── run_benchmarks.py       # Suite automatizada de benchmarks y verificación
│   ├── generate_charts.py      # Generador de gráficos SVG sin dependencias externas
│   ├── generate_openers.py     # Generador de ilustraciones SVG de apertura por capítulo
│   └── results.json            # Resultados crudos de todas las corridas
└── docs/
    ├── INFORME_BENCHMARK.md    # Informe técnico en formato `popular_science` (mdrender)
    ├── INFORME_BENCHMARK.pdf   # Edición PDF generada con `@imontene/mdrender`
    └── charts/                 # Gráficas y portadas de capítulo en SVG
```

---

## Compilación y Ejecución Rápida

### Python
```powershell
python python/alphazero.py --game ttt --backend numpy
python python/alphazero.py --game c4  --backend pure

# Jugar contra la IA en consola:
python python/play.py --game ttt
```

### C++20
```powershell
powershell -ExecutionPolicy Bypass -File cpp/build.ps1
.\cpp\build\alphazero_cpp.exe --game c4 --iters 8 --games 15 --sims 60 --eval-games 20 --eval-sims 40
```

### Rust
```powershell
$env:PATH = "C:\msys64\mingw64\bin;" + $env:PATH
$env:RUSTFLAGS = "-C target-cpu=native"
Push-Location rust; cargo build --release; Pop-Location
.\rust\target\release\alphazero_rust.exe --game ttt --iters 10 --games 30 --sims 80
```

### Ensamblador x86-64 (ASM)
```powershell
powershell -ExecutionPolicy Bypass -File asm/build.ps1
.\asm\build\alphazero_asm.exe --game c4 --iters 8 --games 15 --sims 60 --eval-games 20 --eval-sims 40
```

### Ejecutar toda la comparativa de benchmarks y generar el PDF
```powershell
python benchmarks/run_benchmarks.py
python benchmarks/generate_charts.py
python benchmarks/generate_openers.py
mdrender docs/INFORME_BENCHMARK.md --theme popular_science -o docs/INFORME_BENCHMARK.pdf
```
