# Decodificación de códigos de bloque mediante inferencia probabilística y aprendizaje automático

Proyecto final de **MAC 4003 Modelos Gráficos Probabilísticos** (NRC 3652, Prof. Diego Morales).
Francisco Terán, diciembre 2026.

Se comparan, sobre códigos Hamming y BCH transmitidos con BPSK por un canal AWGN:

| Método | Tipo | Módulo |
|---|---|---|
| Decisión dura + síndrome | línea base clásica | `decoding/hard.py` |
| MAP por bit y ML por bloque (enumeración) | inferencia exacta, referencia | `decoding/exact.py` |
| Propagación de creencias (BP) | inferencia aproximada en el grafo de factores | `decoding/bp.py` |
| BP neuronal | BP con pesos aprendidos (misma implementación, ec. 5) | `decoding/neural_bp.py` |
| MLP | red sin estructura del grafo | `decoding/mlp.py` |

## Modelo

El grafo de factores (campo aleatorio de Markov) de la propuesta, ec. (1):

$$p(\mathbf c \mid \mathbf y) \propto \prod_{a=1}^{n-k} \mathbf 1\Big[\textstyle\bigoplus_{i\in N(a)} c_i = 0\Big] \prod_{i=1}^{n} p(y_i \mid c_i)$$

Cada fila de **H** es un factor de paridad; cada bit recibe la evidencia del canal
$L_i = 2y_i/\sigma^2$. Con $\sigma^2 = 1/(2R\,\gamma_b)$ y $\gamma_b = 10^{(E_b/N_0)_{dB}/10}$
todos los códigos se comparan con la misma energía por bit de información.

## Códigos

| Código | n | k | d_min | Matrices H estudiadas |
|---|---|---|---|---|
| Hamming(7,4) | 7 | 4 | 3 | sistemática, sobrecompleta (7 filas) |
| Hamming(15,11) | 15 | 11 | 3 | sistemática, sobrecompleta (15 filas) |
| BCH(31,16) | 31 | 16 | 7 | sistemática, cíclica, combinada, sobrecompleta (31 filas) |

BCH(31,16) se construye con el polinomio generador $g(x)$ = 107657 (octal) de Lin y Costello (2004).

## Decisiones (incluye la retroalimentación de la propuesta)

1. **G sistemática, BER sobre los k bits de información.** $G = [I_k \mid P]$, así que los bits
   de información son `c[:, :k]`. Todos los métodos se evalúan sobre esos mismos k bits,
   lo que los hace comparables con el MLP (que solo predice k bits).
2. **Una G, varias H (pregunta 1).** Cualquier H con $GH^T = 0$ y rango $n-k$ define el mismo
   código: MAP no cambia, pero el grafo de Tanner sí, y con él BP. La estructura se mide con
   la **cintura** y el **número de ciclos de longitud 4** (`decoding/graph.py`).
3. **Hamming no tiene variante "combinada".** Su dual (el código simplex) es equidistante:
   toda H mínima de Hamming tiene el mismo número de ciclos de longitud 4. La comparación entre
   distintas H para un mismo código se hace con BCH(31,16).
4. **Costo de simulación a SNR alto.** MAP por enumeración cuesta ~1.3 ms por bloque en
   BCH(31,16) (CPU), ~0.05 ms en Hamming(15,11) y ~0.001 ms en Hamming(7,4). Cada punto de
   $E_b/N_0$ se detiene al llegar a 100 errores de bloque **o** a un máximo de bloques; los
   puntos que terminan por el máximo se marcan, y si no hubo errores se reporta una cota.
5. **BCH(63,45) queda fuera del alcance** (era una extensión en la propuesta).
6. **BP con T iteraciones fijas** (sin parada temprana), como propone la mitigación de riesgos.
   Se registra si la decisión final es palabra código (`valid`) y en qué iteración lo fue por
   primera vez (`first_valid`), que es la medida de convergencia. BP se implementa en torch y
   con pesos opcionales: con pesos 1 es BP clásico y con pesos entrenados es BP neuronal, así
   ambos comparten exactamente el mismo código.
7. **BP neuronal (pregunta 2).** T = 5 iteraciones, pesos inicializados en 1 (antes de entrenar
   es exactamente BP), pérdida BCE promediada sobre las T iteraciones (multiloss de Nachmani),
   Adam con lr = 0.01, 3000 pasos de 500 bloques. Modelo principal: Eb/N0 uniforme en [1, 6] dB,
   uno por cada H. Para la robustez al ruido se entrenan además, con la H sistemática, modelos
   a un solo Eb/N0 (1 dB y 6 dB) y se evalúan en todo el rango.
8. **Entrenamiento con la palabra cero.** BP, con o sin pesos, cumple
   $\hat L(L \odot x_c) = \hat L(L) \odot x_c$ para toda palabra código c (prueba en
   `tests/test_neural_bp.py`), así que su error no depende de la palabra enviada. Se entrena
   solo con la palabra cero y se evalúa con palabras aleatorias: todas son no vistas.
9. **MLP (pregunta 3).** Arquitectura de Gruber et al.: n LLR -> 128 -> 64 -> 32 -> k (ReLU),
   BCE, Adam lr = 1e-3, 20 000 pasos de 1000 bloques, Eb/N0 uniforme en [1, 6] dB (igual que el
   BP neuronal). Dos modelos por código: "full" (todos los mensajes) y "half" (solo la mitad de
   los 2^k mensajes); el segundo se evalúa por separado en mensajes vistos y no vistos.
10. **Semillas fijas** (`numpy.random.default_rng(seed)`) en todas las simulaciones.

## Estructura del grafo

| Código | H | Filas | Aristas | Cintura | Ciclos de longitud 4 |
|---|---|---|---|---|---|
| Hamming(7,4) | sistemática | 3 | 12 | 4 | 3 |
| Hamming(7,4) | sobrecompleta | 7 | 28 | 4 | 21 |
| Hamming(15,11) | sistemática | 4 | 32 | 4 | 36 |
| Hamming(15,11) | sobrecompleta | 15 | 120 | 4 | 630 |
| BCH(31,16) | sistemática | 15 | 140 | 4 | 911 |
| BCH(31,16) | cíclica | 15 | 120 | 4 | 172 |
| BCH(31,16) | combinada | 15 | 152 | 4 | 903 |
| BCH(31,16) | sobrecompleta | 31 | 248 | 4 | 558 |

## Uso

```bash
pip install -e ".[test]"     # numpy, torch, matplotlib, pytest
python -m pytest -q          # pruebas

# Paso 6: curvas BER/BLER (Hamming: minutos; BCH(31,16): ~1 h en CPU)
python scripts/simulate.py --code hamming74
python scripts/simulate.py --code hamming1511
python scripts/simulate.py --code bch3116
python scripts/plot_sim.py   # figuras y tabla de la pregunta 1

# Paso 7: BP neuronal (~1 min por modelo en CPU)
python scripts/train_nbp.py
python scripts/train_mlp.py                           # paso 8: MLP
python scripts/evaluate_learned.py --code hamming74   # y hamming1511, bch3116
python scripts/eval_generalization.py                 # pregunta 3
```

### Configuración de la simulación

| Código | Eb/N0 | Máx. bloques MAP/ML | Máx. bloques BP y dura | Lote |
|---|---|---|---|---|
| Hamming(7,4) | 0–8 dB | 5 000 000 | 5 000 000 | 50 000 |
| Hamming(15,11) | 0–8 dB | 2 000 000 | 2 000 000 | 20 000 |
| BCH(31,16) | 0–6 dB | 200 000 | 1 000 000 | 5 000 |

Cada punto para con 100 errores de bloque o con su máximo. Semilla de cada punto:
`[2026, índice del código, índice del punto]`. En las figuras, un marcador hueco indica que el
punto terminó por el máximo de bloques, y un triángulo hacia abajo es la cota superior 3/N cuando
no hubo errores.

## Estructura del repositorio

```
decoding/
  codes.py     G sistemática y variantes de H de cada código
  graph.py     cintura y ciclos de longitud 4 del grafo de Tanner
  channel.py   BPSK + AWGN, σ² a partir de Eb/N0, LLR del canal, BER teórica sin codificar
  hard.py      decisión dura + decodificación por síndrome (tabla de líderes de clase)
  exact.py     MAP por bit y ML por bloque por enumeración (ec. 2)
  bp.py        BP en el dominio LLR (ecs. 3-4) con pesos opcionales (ec. 5), en torch
  neural_bp.py BP neuronal: pesos por iteración (T, n) y (T, P), multiloss BCE, entrenamiento
  mlp.py       receptor MLP 128-64-32 (n LLR -> k bits), división de mensajes vistos/no vistos
  sim.py       Monte Carlo de BER/BLER: ruido común a todos los métodos, parada por errores o máximo
scripts/
  simulate.py  curvas BER/BLER de un código -> results/sim_<code>.json
  plot_sim.py  figuras y tabla de la pregunta 1 -> results/fig_*.png, results/tabla_q1.md
  train_nbp.py entrena los BP neuronales -> results/models/nbp_*.npz
  evaluate_learned.py  BER/BLER de BP neuronal (y MLP) vs BP -> results/learned_<code>.json
  train_mlp.py receptores MLP -> results/models/mlp_*.pt
  eval_generalization.py  pregunta 3: BER en mensajes vistos y no vistos -> results/generalization.json
tests/         pruebas de cada módulo
results/       salidas de los experimentos
```

## Referencias

- F. Terán. *Teoría de Códigos*. Notas, USFQ, 2025. https://github.com/AgesFranciscoTeran/coding-theory-notes
- D. Koller y N. Friedman. *Probabilistic Graphical Models*. MIT Press, 2009.
- F. R. Kschischang, B. J. Frey y H.-A. Loeliger. Factor graphs and the sum-product algorithm. *IEEE Trans. Inf. Theory*, 47(2), 2001.
- E. Nachmani, Y. Be'ery y D. Burshtein. Learning to decode linear codes using deep learning. *Allerton*, 2016.
- T. Gruber, S. Cammerer, J. Hoydis y S. ten Brink. On deep learning-based channel decoding. *CISS*, 2017.
- S. Lin y D. J. Costello. *Error Control Coding*, 2.ª ed. Pearson, 2004.

## Autoría

Diseño del proyecto, preguntas de investigación y análisis: Francisco Terán. El código fue escrito con
asistencia de IA (Claude, Anthropic) y revisado por el autor; cada módulo tiene pruebas que verifican
su comportamiento contra resultados teóricos o cálculos independientes.
