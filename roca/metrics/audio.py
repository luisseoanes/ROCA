"""Chasquidos de lengua en el audio de la grabación (EXPERIMENTAL). Art. 19, pág. 25: arrear con la voz o
chasquidos, -2 puntos cada vez en la prueba de doma.

Un chasquido es un impulso corto (< 25 ms) de banda ancha con la energía entre 1,5 y 6 kHz. Las pisadas en la arena,
el resoplido y el viento tienen la energía por debajo de 1 kHz o duran más. Detector:
  1. filtro paso banda CHASQUIDO_BANDA_HZ;
  2. envolvente de energía en ventanas de 2 ms;
  3. pico más de CHASQUIDO_SNR_DB sobre el fondo (mediana móvil de 1 s) y que vuelve al fondo antes de
     CHASQUIDO_MAX_MS: así se descartan voces y ruidos largos;
  4. dos picos a menos de 80 ms son el mismo chasquido.
Está marcado "experimental": no se ha validado con grabaciones reales de pista y sus avisos van a "revisar", no restan.
La voz ("¡venga!") no se detecta: necesita un modelo de voz, que no hay.

Lectura del audio: `cargar_wav` (biblioteca estándar `wave`). Los móviles graban el audio dentro del MP4/MOV; para
sacarlo hace falta un conversor externo (en macOS `afconvert -f WAVE -d LEI16 video.mov audio.wav`); ROCA no lo
lleva porque no hay ffmpeg en la máquina.
"""
from __future__ import annotations

import wave

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt

from ..reglas import umbrales as U

EXPERIMENTAL = True


def cargar_wav(path: str) -> tuple[np.ndarray, int]:
    """WAV PCM de 16 bits -> (señal mono en [-1, 1], frecuencia de muestreo)."""
    with wave.open(str(path), "rb") as w:
        sr, nch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"{path}: solo WAV PCM de 16 bits (tiene {8 * sw} bits)")
    x = np.frombuffer(raw, "<i2").astype(float) / 32768.0
    return x.reshape(-1, nch).mean(axis=1), sr


def detect_clicks(x: np.ndarray, sr: int, banda_hz=U.CHASQUIDO_BANDA_HZ, snr_db: float = U.CHASQUIDO_SNR_DB,
                  max_ms: float = U.CHASQUIDO_MAX_MS, t0_s: float = 0.0) -> list[dict]:
    """Instantes (s, sumando `t0_s`: desfase del audio respecto al vídeo) de los chasquidos de `x`."""
    x = np.asarray(x, float)
    lo, hi = banda_hz
    hi = min(hi, 0.45 * sr)
    sos = butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
    y = sosfiltfilt(sos, x)
    hop = max(1, int(0.002 * sr))
    n = len(y) // hop
    e = (y[:n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12
    edb = 10 * np.log10(e)
    fondo = median_filter(edb, size=max(3, int(1.0 / 0.002)), mode="nearest")
    alto = edb > fondo + snr_db
    out = []
    k = 0
    while k < n:
        if not alto[k]:
            k += 1
            continue
        j = k
        while j < n and edb[j] > fondo[j] + snr_db - 10:   # hasta que baja cerca del fondo
            j += 1
        dur_ms = 2.0 * (j - k)
        pico = k + int(np.argmax(edb[k:j]))
        if dur_ms <= max_ms:
            t = t0_s + pico * hop / sr
            if not out or t - out[-1]["t"] > 0.08:
                out.append({"t": round(t, 3), "dur_ms": round(dur_ms, 1),
                            "snr_db": round(float(edb[pico] - fondo[pico]), 1)})
        k = j + 1
    return out
