# Preguntas 2 y 3

## BP neuronal frente a BP y MAP (T = 5, entrenado con Eb/N0 en [1, 6] dB)

Brecha cerrada = (BER_BP − BER_NBP) / (BER_BP − BER_MAP), al Eb/N0 indicado.
100 % = BP neuronal alcanza a MAP; 0 % = no mejora a BP; negativo = empeora.

| Código | H | Parámetros NBP | BER/MAP de BP (T=5) @3 dB | BER/MAP del método @3 dB | Brecha cerrada @3 dB | Brecha cerrada @5 dB | MAE p BP | MAE p NBP | ms/bloque NBP |
|---|---|---|---|---|---|---|---|---|---|
| Hamming(7,4) | sistemática | 95 | ×1.32 | ×1.32 | -1 % | -4 % | 0.011 | 0.011 | 0.004 |
| Hamming(7,4) | sobrecompleta | 455 | ×1.12 | ×1.06 | 48 % | 32 % | 0.019 | 0.005 | 0.007 |
| Hamming(7,4) | copiar bits sistemáticos | 0 | – | ×4.73 | – | – | – | – | – |
| Hamming(7,4) | MLP-full (sin H) | 11492 | – | ×1.04 | – | – | – | – | 0.001 |
| Hamming(15,11) | sistemática | 315 | ×1.56 | ×1.43 | 23 % | 34 % | 0.013 | 0.012 | 0.005 |
| Hamming(15,11) | sobrecompleta | 4275 | ×1.24 | ×1.09 | 61 % | 25 % | 0.020 | 0.007 | 0.019 |
| Hamming(15,11) | copiar bits sistemáticos | 0 | – | ×3.82 | – | – | – | – | – |
| Hamming(15,11) | MLP-full (sin H) | 12747 | – | ×3.59 | – | – | – | – | 0.000 |
| Hamming(15,11) | MLP-full-grande (sin H) | 173835 | – | ×2.31 | – | – | – | – | 0.002 |
| BCH(31,16) | sistemática | 4695 | ×9.67 | ×6.67 | 35 % | 73 % | 0.049 | 0.046 | 0.026 |
| BCH(31,16) | cíclica | 2475 | ×5.72 | ×5.37 | 7 % | 34 % | 0.045 | 0.047 | 0.018 |
| BCH(31,16) | combinada | 4695 | ×9.48 | ×7.88 | 19 % | 56 % | 0.055 | 0.054 | 0.025 |
| BCH(31,16) | sobrecompleta | 8835 | ×4.19 | ×2.93 | 40 % | 69 % | 0.033 | 0.034 | 0.043 |
| BCH(31,16) | copiar bits sistemáticos | 0 | – | ×17.04 | – | – | – | – | – |
| BCH(31,16) | MLP-full (sin H) | 14960 | – | ×16.83 | – | – | – | – | 0.000 |
| BCH(31,16) | MLP-full-grande (sin H) | 182672 | – | ×16.11 | – | – | – | – | 0.003 |

## Generalización a mensajes no vistos (pregunta 3)

BER en mensajes no vistos / BER en mensajes vistos (1 = generaliza perfecto).

| Código | k | Mensajes vistos | Eb/N0 | MLP-half vistos | MLP-half no vistos | Razón MLP | NBP vistos | NBP no vistos | Razón NBP |
|---|---|---|---|---|---|---|---|---|---|
| Hamming(7,4) | 4 | 8 | 2 dB | 1.55e-02 | 4.62e-01 | ×29.78 | 3.47e-02 | 3.43e-02 | ×0.99 |
| Hamming(7,4) | 4 | 8 | 4 dB | 2.58e-03 | 4.55e-01 | ×176.28 | 7.44e-03 | 7.37e-03 | ×0.99 |
| Hamming(15,11) | 11 | 1024 | 2 dB | 5.61e-02 | 8.10e-02 | ×1.44 | 3.63e-02 | 3.63e-02 | ×1.00 |
| Hamming(15,11) | 11 | 1024 | 4 dB | 2.16e-02 | 4.15e-02 | ×1.92 | 6.30e-03 | 6.26e-03 | ×0.99 |
| BCH(31,16) | 16 | 32768 | 2 dB | 1.01e-01 | 1.01e-01 | ×1.01 | 6.10e-02 | 6.10e-02 | ×1.00 |
| BCH(31,16) | 16 | 32768 | 4 dB | 5.42e-02 | 5.49e-02 | ×1.01 | 1.26e-02 | 1.27e-02 | ×1.01 |
