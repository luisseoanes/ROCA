"""Filtro de Kalman causal para el modo en vivo (ESPEC §4.3).

Es la pasada hacia delante de `roca.core.smoothing.kalman_smooth`, convertida en un objeto con `step()`: mismo modelo
físico (velocidad constante con aceleración aleatoria de densidad q por punto), misma puerta de innovación y
mismo reinicio de las series perdidas. Los pasos de predicción y corrección son literalmente los mismos
(`kf_predict`, `kf_update`), así que el filtro en vivo y el suavizador de después no pueden divergir.

Diferencias con el suavizador, porque en vivo no hay futuro:
  * no hay pasada RTS: la estimación de cada instante solo usa el pasado;
  * `dt` puede variar entre pasos (la fusión corre al ritmo de las detecciones que lleguen);
  * un punto sin observación durante más de `max_gap_s` deja de predecirse (NaN) y se reinicia con la siguiente
    observación, en lugar de esperar al final de la grabación para decidirlo;
  * q adaptativo (`adapt_q`, activado por defecto). Sin pasada hacia atrás, un q pensado para el peor caso (el
    casco que despega, el tronco en una transición) deja pasar casi todo el ruido cuando el punto se mueve suave:
    con q = 12 m²/s³ y 3 cm de ruido a 25 Hz la desviación posterior es 2,6 cm por eje, casi el ruido de entrada.
    Por eso q se escala por punto con un factor λ ∈ [q_min_frac, 1] que sigue a las innovaciones (ajuste de
    covarianza, Mehra 1972): si las innovaciones normalizadas ν²/S son menores que 1 de media, el modelo es más
    permisivo de lo que hace falta y λ baja; si son mayores, sube. El q de `q_for_names` queda como techo, y
    al reiniciar una serie λ vuelve a 1 (lo prudente hasta conocer el punto).
"""
from __future__ import annotations

import numpy as np

from ..core.smoothing import kf_predict, kf_q, kf_update


class CausalKalman:
    """J puntos 3D filtrados a la vez (3·J series independientes), un paso cada vez.

    q (J,): densidad espectral de la aceleración (m²/s³), normalmente `roca.core.smoothing.q_for_names`.
    gate: desviaciones de la innovación a partir de las que la observación es un atípico.
    """

    def __init__(self, q: np.ndarray, gate: float = 5.0, max_gap_s: float = 0.6, init_var_v: float = 25.0,
                 dims: int = 3, adapt_q: bool = True, q_min_frac: float = 0.005, adapt_rate_per_s: float = 5.0):
        self.q = np.asarray(q, float).ravel()
        self.J = len(self.q)
        self.D = int(dims)
        self.gate = float(gate)
        self.max_gap_s = float(max_gap_s)
        self.init_var_v = float(init_var_v)
        self.adapt_q = bool(adapt_q)
        self.q_min_frac = float(q_min_frac)
        self.adapt_rate_per_s = float(adapt_rate_per_s)
        self.reset()

    def reset(self) -> None:
        N = self.J * self.D
        self.p = np.full(N, np.nan)
        self.v = np.zeros(N)
        self.a = np.full(N, np.inf)
        self.b = np.zeros(N)
        self.c = np.full(N, self.init_var_v)
        self.started = np.zeros(N, bool)
        self.n_rej = np.zeros(N, int)
        self.since_obs_s = np.full(N, np.inf)   # tiempo desde la última observación (aceptada o no)
        self.q_frac = np.ones(self.J)            # λ por punto (q efectivo = λ·q)

    def _out(self) -> tuple[np.ndarray, np.ndarray]:
        live = self.started & (self.since_obs_s <= self.max_gap_s)
        X = np.where(live, self.p, np.nan).reshape(self.J, self.D)
        var = np.where(live, self.a, np.nan).reshape(self.J, self.D).mean(axis=1)
        return X, np.sqrt(var)

    def predict(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Solo predicción (no hay detecciones en este paso)."""
        X, std, _ = self.step(np.full((self.J, self.D), np.nan), np.full(self.J, np.nan), dt)
        return X, std

    def step(self, y: np.ndarray, sigma: np.ndarray, dt: float,
             adapt_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """y (J,3) con NaN, sigma (J,) m -> X (J,3), std (J,), rejected (J,) bool.

        adapt_mask (J,) bool opcional: observaciones que pueden ajustar λ. Solo deben hacerlo las que tienen una
        sigma de ruido blanco (triangulación); una sigma que es en realidad una cota de sesgo (una sola cámara con
        una altura supuesta) daría innovaciones pequeñas, bajaría λ y el filtro se retrasaría.
        """
        dt = max(float(dt), 0.0)
        obs = np.asarray(y, float).reshape(-1)
        r = np.repeat(np.asarray(sigma, float) ** 2, self.D)
        with np.errstate(invalid="ignore", over="ignore"):
            if dt > 0:
                qn = np.repeat(self.q * self.q_frac, self.D)
                self.p, self.v, self.a, self.b, self.c = kf_predict(self.p, self.v, self.a, self.b, self.c, dt,
                                                                    *kf_q(qn, dt))
            self.since_obs_s = self.since_obs_s + dt
            # una serie que lleva demasiado sin datos se olvida: la siguiente observación la reinicia
            lost = self.started & (self.since_obs_s > self.max_gap_s)
            self.started = self.started & ~lost
            # tras ~0,2 s rechazando todo, la pista se ha perdido (mismo criterio que kalman_smooth a ese ritmo)
            max_rej = max(2, int(0.2 / dt)) if dt > 0 else 2
            was = self.started.copy()
            nis = (obs - self.p) ** 2 / (self.a + r)          # innovación normalizada antes de corregir
            (self.p, self.v, self.a, self.b, self.c, self.started, self.n_rej,
             out) = kf_update(self.p, self.v, self.a, self.b, self.c, obs, r, self.started, self.n_rej,
                              self.gate, max_rej, self.init_var_v)
        has = ~np.isnan(obs) & ~np.isnan(r)
        self.since_obs_s = np.where(has, 0.0, self.since_obs_s)
        if self.adapt_q:
            used = has & was & ~out & self.started
            if adapt_mask is not None:
                used &= np.repeat(np.asarray(adapt_mask, bool), self.D)
            # un rechazo devuelve λ a 1: o es un atípico aislado (cuesta unos pasos de filtro menos fino) o el modelo
            # se ha quedado estrecho para el movimiento real (arranque, transición) y hay que soltarlo ya, antes de
            # rechazar observaciones buenas hasta perder la pista
            self._adapt(nis, used, (has & ~was) | out, dt)
        X, std = self._out()
        return X, std, out.reshape(self.J, self.D).any(axis=1)

    def _adapt(self, nis: np.ndarray, used: np.ndarray, new: np.ndarray, dt: float) -> None:
        """λ ← λ·exp(k·dt·(media(ν²/S) − 1)) por punto, con las observaciones aceptadas de este paso."""
        D = self.D
        restarted = new.reshape(self.J, D).any(axis=1)   # series nuevas o con un rechazo
        self.q_frac[restarted] = 1.0
        u = used.reshape(self.J, D)
        n = u.sum(axis=1)
        if dt <= 0:
            return
        m = np.where(u, np.minimum(np.nan_to_num(nis.reshape(self.J, D)), 9.0), 0.0).sum(axis=1) / np.maximum(n, 1)
        # sin observaciones que lo midan, λ vuelve hacia 1 al mismo ritmo: mientras solo se predice no se sabe si
        # el punto sigue moviéndose suave, y la incertidumbre de la predicción debe crecer como la del modelo base
        step = np.exp(self.adapt_rate_per_s * dt * np.where(n > 0, m - 1.0, 1.0))
        self.q_frac = np.clip(self.q_frac * step, self.q_min_frac, 1.0)

    def peek(self, dt: float) -> np.ndarray:
        """(J,3) posición predicha dentro de dt segundos, sin modificar el filtro (NaN si no hay estado vivo)."""
        return self._out()[0] + self.velocity() * max(float(dt), 0.0)

    def velocity(self) -> np.ndarray:
        """(J,3) velocidad estimada (m/s), NaN donde no hay estado vivo."""
        live = self.started & (self.since_obs_s <= self.max_gap_s)
        return np.where(live, self.v, np.nan).reshape(self.J, self.D)
