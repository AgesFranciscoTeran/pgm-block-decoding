# Decodificación de códigos de bloque mediante inferencia probabilística y aprendizaje automático

Proyecto final de **MAC 4003 Modelos Gráficos Probabilísticos** (NRC 3652, Prof. Diego Morales).
Francisco Terán, diciembre 2026. Presentación: [`docs/presentacion.pdf`](docs/presentacion.pdf).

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
10. **Semillas fijas** (`numpy.random.default_rng(seed)`) en todas las simulaciones y en los
    entrenamientos. Excepción: los MLP "full" y "full-grande" publicados se entrenaron antes de fijar
    la semilla de sus pesos iniciales, así que el script actual da pesos distintos (ver Limitaciones).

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

## Resultados

Tablas completas: [`results/tabla_q1.md`](results/tabla_q1.md) y [`results/tabla_q2q3.md`](results/tabla_q2q3.md).
Todas las BER se miden sobre los k bits de información.

### Pregunta 1: inferencia exacta frente a BP, y estructura del grafo

![BER y BLER de BCH(31,16)](results/fig_ber_bler_bch3116.png)
![BCH(31,16): mismo código, distinta H](results/fig_q1_bch_h.png)

| Código | H | Ciclos de longitud 4 | Brecha de BP (T=20) frente a ML a BLER = 1e-2 |
|---|---|---|---|
| Hamming(7,4) | sistemática / sobrecompleta | 3 / 21 | +0.28 / +0.06 dB |
| Hamming(15,11) | sistemática / sobrecompleta | 36 / 630 | +0.58 / +0.14 dB |
| BCH(31,16) | sistemática | 911 | +2.48 dB |
| BCH(31,16) | combinada | 903 | +2.47 dB |
| BCH(31,16) | cíclica | 172 | +1.66 dB |
| BCH(31,16) | sobrecompleta (31 filas) | 558 | +1.06 dB |

- En los códigos Hamming, BP queda a menos de 0.6 dB de la inferencia exacta. En BCH(31,16) se
  aleja entre 1 y 2.5 dB: el grafo es denso y está lleno de ciclos cortos.
- La cintura es 4 en todas las H, así que no distingue entre ellas; el número de ciclos de
  longitud 4 sí lo hace. Con el mismo código y el mismo número de filas, la H cíclica (172 ciclos)
  pierde 0.8 dB menos que la sistemática (911) y la combinada (903), que se comportan igual.
- En BCH, BP (T=20) sobre la H sistemática pierde frente a la decisión dura con síndrome: en BLER
  en todo el rango simulado (0–6 dB) y en BER desde 4 dB.
- La H sobrecompleta es la mejor aunque tiene más ciclos que otras (la sistemática en Hamming, la cíclica en BCH): las filas redundantes dan más
  información a cada bit. Pero BP sobre ella es demasiado seguro de sí mismo: en Hamming el error
  de sus probabilidades frente a MAP es casi el doble que con la H sistemática.

### Pregunta 2: BP neuronal

![BCH(31,16): BP, BP neuronal y MLP](results/fig_q2_nbp_bch3116.png)
![Robustez al Eb/N0 de entrenamiento](results/fig_q2_robustez.png)

Fracción de la brecha BP–MAP que cierra el BP neuronal (T = 5):

| Código | sistemática | cíclica | combinada | sobrecompleta |
|---|---|---|---|---|
| Hamming(7,4) @3 dB | −1 % | – | – | 48 % |
| Hamming(15,11) @3 dB | 23 % | – | – | 61 % |
| BCH(31,16) @3 dB | 35 % | 7 % | 19 % | 40 % |
| BCH(31,16) @5 dB | 73 % | 34 % | 56 % | 69 % |

- Con la H sistemática, la fracción que cierra crece con el código: nada en Hamming(7,4), 23 % en
  Hamming(15,11) y 35 % en BCH(31,16) a 3 dB (73 % a 5 dB). No es una regla para cualquier H: en BCH,
  la combinada parte casi tan mal como la sistemática y mejora menos (19 %), y la sobrecompleta, que
  parte mejor, es la que más mejora a 3 dB (40 %).
- La mejor combinación en los tres códigos es BP neuronal sobre la H sobrecompleta. En BCH a 3 dB
  queda a 2.9 veces la BER de MAP, frente a 4.2 veces de BP.
- Sobre la H sobrecompleta de Hamming, los pesos además corrigen el exceso de confianza: el error de
  las probabilidades frente a MAP baja de 0.019 a 0.005 (Hamming(7,4)) y de 0.020 a 0.007 (Hamming(15,11)).
  En BCH ese error casi no cambia.
- Robustez (H sistemática): el modelo entrenado entre 1 y 6 dB también mejora a BP fuera de ese
  rango: en Hamming(15,11) su BER es 1.8 veces menor a 7 dB y unas 4 veces menor a 8 dB (33 errores
  de bloque). El entrenado solo a 1 dB aporta poco en Hamming(15,11) y, en BCH a 5–6 dB,
  alrededor de la mitad que el de 1–6 dB. El entrenado solo a 6 dB es peor que BP a 0–2 dB en BCH.
- El BP neuronal tiene entre 95 y 8 835 parámetros y cuesta entre 0.004 y 0.04 ms por bloque,
  frente a 1.4 ms de MAP en BCH(31,16).

### Pregunta 3: estructura frente a datos (MLP)

![Mensajes vistos y no vistos](results/fig_q3_generalizacion.png)

| Código | k | MLP 128-64-32: BER / MAP @3 dB | MLP 512-256-128 | Copiar bits sistemáticos | Mejor BP neuronal |
|---|---|---|---|---|---|
| Hamming(7,4) | 4 | ×1.04 | – | ×4.7 | ×1.06 |
| Hamming(15,11) | 11 | ×3.6 | ×2.3 | ×3.8 | ×1.09 |
| BCH(31,16) | 16 | ×16.8 | ×16.1 | ×17.0 | ×2.9 |

- Con k = 4 el MLP casi alcanza a MAP. Al crecer k se queda pegado a la referencia trivial de
  copiar los bits sistemáticos: en BCH(31,16) no aprende nada del código, ni con 180 000 parámetros.
- Generalización: entrenado con la mitad de los mensajes, el MLP falla por completo en los no vistos
  de Hamming(7,4) (BER 0.46, prácticamente azar) y es 1.4–1.9 veces peor en los de Hamming(15,11).
  En BCH la razón es 1.0 solo porque no aprendió nada más allá de la copia trivial. El BP neuronal,
  entrenado únicamente con la palabra cero, tiene la misma BER en mensajes vistos y no vistos (razón
  0.99–1.01), como predice la simetría.
- En Hamming(7,4) el MLP entrenado con la mitad tiene, en los mensajes vistos, una BER menor que MAP.
  No supera a MAP: resuelve un problema más fácil, porque solo distingue entre 8 palabras y no entre 16.

### Limitaciones

- Los puntos de MAP/ML a 5–6 dB en BCH(31,16) se detienen en el máximo de 200 000 bloques
  (35 errores de bloque a 5 dB y uno solo a 6 dB); en Hamming(15,11) a 8 dB hay 6. Las razones
  BER / BER de MAP en esos puntos son solo órdenes de magnitud.
- El BP neuronal se entrenó una sola vez (una semilla). Las diferencias pequeñas, como
  −1 % frente a 0 %, no son significativas.
- Los MLP se reentrenaron con `train_mlp.py` ya con la semilla de los pesos iniciales fija, y las
  conclusiones no cambian. BER / MAP a 3 dB, publicado → reentrenado: Hamming(7,4) ×1.04 → ×1.02;
  Hamming(15,11) ×3.59 → ×3.57 (grande ×2.31 → ×2.29); BCH(31,16) ×16.8 → ×17.3 (grande ×16.1 → ×16.8).
  Los modelos "half" se reproducen con pesos idénticos. El repositorio conserva los modelos originales.
- Las curvas de MAP de las preguntas 2 y 3 vienen de la simulación del paso 6 (otras realizaciones
  de ruido); las de BP, BP neuronal y MLP comparten el mismo ruido entre sí.

## Uso

```bash
pip install -e ".[test]"     # numpy, torch, matplotlib, pytest
python -m pytest -q          # pruebas

# Comprobación rápida del flujo (pocos bloques, ~1 min) y figuras a partir de los resultados guardados
python scripts/simulate.py --code hamming74 --quick
python scripts/plot_sim.py && python scripts/plot_learned.py

# Reproducción completa (unas 2 h en CPU). Sobrescribe results/.
# Paso 6: curvas BER/BLER (Hamming: minutos; BCH(31,16): ~1 h en CPU)
python scripts/simulate.py --code hamming74
python scripts/simulate.py --code hamming1511
python scripts/simulate.py --code bch3116
python scripts/plot_sim.py   # figuras y tabla de la pregunta 1

# Paso 7: BP neuronal (~1 min por modelo en CPU)
python scripts/train_nbp.py
python scripts/train_mlp.py                           # paso 8: MLP
python scripts/train_mlp.py --big --code hamming1511  # MLP grande (también bch3116)
python scripts/evaluate_learned.py --code hamming74   # y hamming1511, bch3116
python scripts/eval_generalization.py                 # pregunta 3
python scripts/plot_learned.py                        # figuras y tabla de las preguntas 2 y 3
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
  channel.py   codificación, BPSK + AWGN (única definición del canal), σ² a partir de Eb/N0, LLR del canal, BER teórica sin codificar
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
  plot_learned.py  figuras y tabla de las preguntas 2 y 3 -> results/fig_q2_*, fig_q3_*, tabla_q2q3.md
tests/         pruebas de cada módulo
docs/          presentación del proyecto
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
