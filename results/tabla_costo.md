# Costo por palabra

Operaciones aritméticas = sumas y multiplicaciones; no lineales = exp, log, tanh y atanh.
El conteo está explicado en `decoding/complexity.py`. Los ms por bloque son el promedio en
CPU durante las simulaciones; dependen de la máquina y del tamaño de lote.

| Código | Método | Parámetros | Iteraciones | Op. aritméticas | Op. no lineales | ms/bloque |
|---|---|---|---|---|---|---|
| Hamming(7,4) | MAP / ML (enumeración) | 0 | – | 672 | 16 | 0.001 |
| Hamming(7,4) | BP sistemática | 0 | 5 | 360 | 240 | 0.005 |
| Hamming(7,4) | BP sistemática | 0 | 20 | 1 440 | 960 | 0.019 |
| Hamming(7,4) | BP neuronal sistemática | 95 | 5 | 480 | 240 | 0.004 |
| Hamming(7,4) | BP sobrecompleta | 0 | 5 | 1 120 | 560 | 0.007 |
| Hamming(7,4) | BP sobrecompleta | 0 | 20 | 4 480 | 2 240 | 0.023 |
| Hamming(7,4) | BP neuronal sobrecompleta | 455 | 5 | 1 680 | 560 | 0.007 |
| Hamming(7,4) | MLP 128-64-32 | 11492 | – | 22 528 | 0 | 0.001 |
| Hamming(15,11) | MAP / ML (enumeración) | 0 | – | 184 320 | 2 048 | 0.042 |
| Hamming(15,11) | BP sistemática | 0 | 5 | 1 040 | 640 | 0.006 |
| Hamming(15,11) | BP sistemática | 0 | 20 | 4 160 | 2 560 | 0.024 |
| Hamming(15,11) | BP neuronal sistemática | 315 | 5 | 1 440 | 640 | 0.005 |
| Hamming(15,11) | BP sobrecompleta | 0 | 5 | 7 200 | 2 400 | 0.015 |
| Hamming(15,11) | BP sobrecompleta | 0 | 20 | 28 800 | 9 600 | 0.063 |
| Hamming(15,11) | BP neuronal sobrecompleta | 4275 | 5 | 12 000 | 2 400 | 0.019 |
| Hamming(15,11) | MLP 128-64-32 | 12747 | – | 25 024 | 0 | 0.000 |
| Hamming(15,11) | MLP 512-256-128 | 173835 | – | 345 856 | 0 | 0.002 |
| BCH(31,16) | MAP / ML (enumeración) | 0 | – | 12 189 696 | 65 536 | 1.365 |
| BCH(31,16) | BP sistemática | 0 | 5 | 8 040 | 2 800 | 0.028 |
| BCH(31,16) | BP sistemática | 0 | 20 | 32 160 | 11 200 | 0.099 |
| BCH(31,16) | BP neuronal sistemática | 4695 | 5 | 13 280 | 2 800 | 0.026 |
| BCH(31,16) | BP cíclica | 0 | 5 | 5 320 | 2 400 | 0.027 |
| BCH(31,16) | BP cíclica | 0 | 20 | 21 280 | 9 600 | 0.090 |
| BCH(31,16) | BP neuronal cíclica | 2475 | 5 | 8 240 | 2 400 | 0.018 |
| BCH(31,16) | BP combinada | 0 | 5 | 8 340 | 3 040 | 0.030 |
| BCH(31,16) | BP combinada | 0 | 20 | 33 360 | 12 160 | 0.108 |
| BCH(31,16) | BP neuronal combinada | 4695 | 5 | 13 640 | 3 040 | 0.025 |
| BCH(31,16) | BP sobrecompleta | 0 | 5 | 14 880 | 4 960 | 0.054 |
| BCH(31,16) | BP sobrecompleta | 0 | 20 | 59 520 | 19 840 | 0.208 |
| BCH(31,16) | BP neuronal sobrecompleta | 8835 | 5 | 24 800 | 4 960 | 0.043 |
| BCH(31,16) | MLP 128-64-32 | 14960 | – | 29 440 | 0 | 0.000 |
| BCH(31,16) | MLP 512-256-128 | 182672 | – | 363 520 | 0 | 0.003 |
