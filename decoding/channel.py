"""Canal: modulación BPSK sobre AWGN y log-cocientes de verosimilitud (LLR).

Cadena de transmisión (propuesta, §3 y §4):

    m (k bits) --G--> c (n bits) --BPSK--> x = 1 - 2c in {+1, -1} --AWGN--> y = x + w

con w ~ N(0, σ²) independiente por bit y

    σ² = 1 / (2 R γ_b),   γ_b = 10^(Eb/N0 [dB] / 10),   R = k / n.

La energía por símbolo es Es = 1 y la energía por bit de información es Eb = Es / R;
con N0 = 2σ² se obtiene Eb/N0 = 1 / (2Rσ²), que es la fórmula de arriba. Así todos los
códigos (y el caso sin codificar, R = 1) se comparan con la misma energía por bit de
información.

LLR del canal:  L_i = log p(y_i | c_i = 0) / p(y_i | c_i = 1) = 2 y_i / σ².
L_i > 0 favorece c_i = 0; |L_i| mide qué tan confiable es el bit.
"""

import math

import numpy as np


def ebn0_to_sigma2(ebn0_db, rate):
    gamma_b = 10.0 ** (ebn0_db / 10.0)
    return 1.0 / (2.0 * rate * gamma_b)


def bpsk(c):
    """0 -> +1, 1 -> -1."""
    return 1.0 - 2.0 * c.astype(np.float64)


def channel_llr(y, sigma2):
    return 2.0 * y / sigma2


def encode(code, m):
    """Palabra código c = m G (mod 2) de cada mensaje (fila de m)."""
    return ((m.astype(np.int64) @ code.G.astype(np.int64)) % 2).astype(np.uint8)


def awgn(c, sigma2, rng):
    """BPSK + ruido gaussiano. sigma2: escalar, o (batch, 1) para un ruido por bloque.
    Única definición del canal: la usan la simulación, los entrenamientos y la evaluación."""
    return bpsk(c) + np.sqrt(sigma2) * rng.standard_normal(c.shape)


def draw_sigma2(code, batch, ebn0_db, rng):
    """σ² por bloque, forma (batch, 1). ebn0_db: un valor, o (lo, hi) para sortearlo uniforme."""
    db = (np.full(batch, float(ebn0_db)) if np.ndim(ebn0_db) == 0
          else rng.uniform(ebn0_db[0], ebn0_db[1], size=batch))
    return ebn0_to_sigma2(db, code.rate)[:, None]


def transmit(code, batch, ebn0_db, rng):
    """Simula `batch` bloques. Devuelve un dict con:
    m (batch, k) mensajes, c (batch, n) palabras código, y (batch, n) señal recibida,
    llr (batch, n) LLR del canal y sigma2."""
    sigma2 = ebn0_to_sigma2(ebn0_db, code.rate)
    m = rng.integers(0, 2, size=(batch, code.k), dtype=np.uint8)
    c = encode(code, m)
    y = awgn(c, sigma2, rng)
    return {"m": m, "c": c, "y": y, "llr": channel_llr(y, sigma2), "sigma2": sigma2}


def ber_bpsk_uncoded(ebn0_db):
    """BER teórica de BPSK sin codificar: Q(sqrt(2 Eb/N0)) = erfc(sqrt(Eb/N0)) / 2."""
    gamma_b = 10.0 ** (np.asarray(ebn0_db, dtype=np.float64) / 10.0)
    return 0.5 * np.vectorize(math.erfc)(np.sqrt(gamma_b))


def ber_systematic_hard(ebn0_db, rate):
    """BER de la decisión dura sobre los bits sistemáticos de la transmisión CODIFICADA,
    sin decodificar: Q(sqrt(2 R Eb/N0)). Es lo que logra un receptor que solo copia los k
    bits de información; cualquier decodificador útil debe quedar por debajo."""
    gamma_b = 10.0 ** (np.asarray(ebn0_db, dtype=np.float64) / 10.0)
    return 0.5 * np.vectorize(math.erfc)(np.sqrt(rate * gamma_b))
