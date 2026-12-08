# Pregunta 1: estructura del grafo y brecha de BP frente a la inferencia exacta

Brecha a BLER = x: Eb/N0 de BP − Eb/N0 de ML para llegar a esa BLER (interpolación en
log10 BLER). “> d” indica que BP no llega a esa BLER en el rango simulado (cota inferior).
BER/MAP = BER de BP dividida por la BER de MAP por bit, al Eb/N0 indicado.
MAE p = error absoluto medio de p(c_i=1|y) de BP frente a MAP (promedio sobre los puntos
de Eb/N0). Válida = fracción de bloques en que BP termina en una palabra código.

| Código | H | Filas | Cintura | Ciclos 4 | Brecha 1e-2 T=5 | Brecha 1e-2 T=20 | Brecha 1e-3 T=5 | Brecha 1e-3 T=20 | BER/MAP T=20 @2 dB | BER/MAP T=20 @4 dB | MAE p T=20 | Válida T=20 @2 dB | ms/bloque T=20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Hamming(7,4) | ML (referencia: 4.12 dB a 1e-2, 5.82 dB a 1e-3) | – | – | – | 0 | 0 | 0 | 0 | ×1 | ×1 | 0 | – | 0.001 |
| Hamming(7,4) | sistemática | 3 | 4 | 3 | +0.35 | +0.28 | +0.45 | +0.31 | ×1.2 | ×1.4 | 0.010 | 0.936 | 0.019 |
| Hamming(7,4) | sobrecompleta | 7 | 4 | 21 | +0.12 | +0.06 | +0.13 | +0.07 | ×1.1 | ×1.1 | 0.020 | 0.998 | 0.023 |
| Hamming(15,11) | ML (referencia: 4.37 dB a 1e-2, 5.67 dB a 1e-3) | – | – | – | 0 | 0 | 0 | 0 | ×1 | ×1 | 0 | – | 0.042 |
| Hamming(15,11) | sistemática | 4 | 4 | 36 | +0.71 | +0.58 | +0.78 | +0.57 | ×1.3 | ×1.7 | 0.012 | 0.811 | 0.024 |
| Hamming(15,11) | sobrecompleta | 15 | 4 | 630 | +0.19 | +0.14 | +0.17 | +0.16 | ×1.1 | ×1.3 | 0.021 | 0.996 | 0.063 |
| BCH(31,16) | ML (referencia: 3.28 dB a 1e-2, 4.31 dB a 1e-3) | – | – | – | 0 | 0 | 0 | 0 | ×1 | ×1 | 0 | – | 1.365 |
| BCH(31,16) | sistemática | 15 | 4 | 911 | > 2.7 | +2.48 | > 1.7 | > 1.7 | ×4.3 | ×27.6 | 0.041 | 0.673 | 0.099 |
| BCH(31,16) | cíclica | 15 | 4 | 172 | +2.12 | +1.66 | > 1.7 | > 1.7 | ×3.5 | ×11.8 | 0.038 | 0.682 | 0.090 |
| BCH(31,16) | combinada | 15 | 4 | 903 | > 2.7 | +2.47 | > 1.7 | > 1.7 | ×4.7 | ×29.4 | 0.048 | 0.572 | 0.108 |
| BCH(31,16) | sobrecompleta | 31 | 4 | 558 | +1.53 | +1.06 | > 1.7 | +1.25 | ×2.5 | ×6.4 | 0.027 | 0.832 | 0.208 |
