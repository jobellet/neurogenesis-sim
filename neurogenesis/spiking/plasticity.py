"""Plasticity rules (E1) on struct-of-arrays synapses, in JAX.

`BTSPRule` (behavioural-timescale, one-shot, bidirectional) and `ConsolidationRule` (fast + slow components,
tagging and capture), C28. `CaptureSignal` (the slow cell-wide signal that gates capture) and `run_plastic` (a simulation
in which the cells' own plateau potentials drive these rules), C29. `STDPRule`: pair-based spike-timing-dependent plasticity with pre / post traces, hard or soft bounds, optional integer
traces (Bi, 1998, Journal of Neuroscience; Song, 2000, Nature Neuroscience). `HebbianRule`: Hebbian growth
with subtractive or multiplicative normalisation (Miller, 1994, Neural Computation) or Oja's rule (Oja, 1982,
Journal of Mathematical Biology). `ThreeFactorRule`: eligibility trace times a
modulator (Izhikevich, 2007, Cerebral Cortex; Fremaux, 2016, Frontiers in Neural Circuits). Each rule has a per-tick
`step`, an `apply` over a spike raster, and keeps weight signs (Dale's principle).
"""
from __future__ import annotations
import jax
import jax.numpy as jnp
from typing import Tuple, Optional, Union

def _decay_integer(x: jnp.ndarray, shift: int) -> jnp.ndarray:
    """Integer exponential decay for bit-shift kernel (like `_decay` in jax_backend.py).
    x - max(1, x >> shift) for x > 0; x - min(-1, x >> shift) for x < 0.
    """
    sh = jnp.right_shift(x, shift)
    return jnp.where(x > 0, x - jnp.maximum(1, sh), jnp.where(x < 0, x - jnp.minimum(-1, sh), x))

class STDPRule:
    def __init__(self, A_plus: float = 1.0, A_minus: float = 1.0, 
                 tau_plus: float = 20.0, tau_minus: float = 20.0,
                 w_min: float = 0.0, w_max: float = 1000.0,
                 soft_bounds: bool = False, integer_traces: bool = False):
        self.A_plus = A_plus
        self.A_minus = A_minus
        self.tau_plus = tau_plus
        self.tau_minus = tau_minus
        self.w_min = w_min
        self.w_max = w_max
        self.soft_bounds = soft_bounds
        self.integer_traces = integer_traces
        
        self.decay_plus = jnp.exp(-1.0 / tau_plus) if tau_plus > 0 else 0.0
        self.decay_minus = jnp.exp(-1.0 / tau_minus) if tau_minus > 0 else 0.0

    def init_state(self, num_neurons: int, num_synapses: int) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Returns initial (tr_pre_syn, tr_post_neuron) state for tick-by-tick simulation."""
        if self.integer_traces:
            return jnp.zeros(num_synapses, dtype=jnp.int32), jnp.zeros(num_neurons, dtype=jnp.int32)
        return jnp.zeros(num_synapses, dtype=jnp.float32), jnp.zeros(num_neurons, dtype=jnp.float32)

    def step(self, weights: jnp.ndarray, pre: jnp.ndarray, post: jnp.ndarray,
             spikes_post: jnp.ndarray, arrivals_pre: jnp.ndarray,
             tr_pre_syn: jnp.ndarray, tr_post_neuron: jnp.ndarray,
             original_weights: Optional[jnp.ndarray] = None) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Tick-by-tick update for online simulation loop (no T x N memory required).
        
        arrivals_pre: (E,) binary / float indicating pre-synaptic spike arrival at each synapse at current tick.
        spikes_post: (N,) binary indicating whether each post-synaptic neuron spiked at current tick.
        """
        N = tr_post_neuron.shape[0]
        spk_post_syn = spikes_post[post]
        
        if self.integer_traces:
            shift_plus = int(jnp.round(jnp.log2(self.tau_plus))) if self.tau_plus > 1 else 1
            shift_minus = int(jnp.round(jnp.log2(self.tau_minus))) if self.tau_minus > 1 else 1
            A_p = int(self.A_plus * 256)
            A_m = int(abs(self.A_minus) * 256)
            
            tr_pre_syn = _decay_integer(tr_pre_syn, shift_plus)
            tr_post_neuron = _decay_integer(tr_post_neuron, shift_minus)
            
            dw = jnp.where(spk_post_syn > 0, A_p * tr_pre_syn, 0) - jnp.where(arrivals_pre > 0, A_m * tr_post_neuron[post], 0)
            
            if original_weights is not None:
                is_exc = original_weights >= 0
                sign = jnp.where(is_exc, 1, -1)
                w_min_mag = jnp.minimum(jnp.abs(self.w_min), jnp.abs(self.w_max))
                w_max_mag = jnp.maximum(jnp.abs(self.w_min), jnp.abs(self.w_max))
                mag = jnp.abs(weights) + (dw // 256)
                mag = jnp.clip(mag, int(w_min_mag), int(w_max_mag))
                weights = sign * mag
            else:
                weights = jnp.clip(weights + (dw // 256), int(self.w_min), int(self.w_max))
            
            tr_pre_syn = tr_pre_syn + (arrivals_pre > 0).astype(jnp.int32) * 256
            tr_post_neuron = tr_post_neuron.at[jnp.arange(N)].add((spikes_post * 256).astype(jnp.int32))
        else:
            tr_pre_syn = tr_pre_syn * self.decay_plus
            tr_post_neuron = tr_post_neuron * self.decay_minus
            A_m = abs(self.A_minus)
            
            if original_weights is not None:
                is_exc = original_weights >= 0
                sign = jnp.where(is_exc, 1.0, -1.0)
                w_min_mag = jnp.minimum(jnp.abs(self.w_min), jnp.abs(self.w_max))
                w_max_mag = jnp.maximum(jnp.abs(self.w_min), jnp.abs(self.w_max))
                mag = jnp.abs(weights)
                
                if self.soft_bounds:
                    dw = spk_post_syn * self.A_plus * tr_pre_syn * (w_max_mag - mag) - \
                         arrivals_pre * A_m * tr_post_neuron[post] * (mag - w_min_mag)
                else:
                    dw = spk_post_syn * self.A_plus * tr_pre_syn - arrivals_pre * A_m * tr_post_neuron[post]
                    
                mag = jnp.clip(mag + dw, w_min_mag, w_max_mag)
                weights = sign * mag
            else:
                if self.soft_bounds:
                    dw = spk_post_syn * self.A_plus * tr_pre_syn * (self.w_max - weights) - \
                         arrivals_pre * A_m * tr_post_neuron[post] * (weights - self.w_min)
                else:
                    dw = spk_post_syn * self.A_plus * tr_pre_syn - arrivals_pre * A_m * tr_post_neuron[post]
                weights = jnp.clip(weights + dw, self.w_min, self.w_max)
            
            tr_pre_syn = tr_pre_syn + arrivals_pre
            tr_post_neuron = tr_post_neuron.at[jnp.arange(N)].add(spikes_post)
            
        return weights, tr_pre_syn, tr_post_neuron

    def apply(self, weights: jnp.ndarray, pre: jnp.ndarray, post: jnp.ndarray, delays: jnp.ndarray,
              spikes: jnp.ndarray, original_weights: jnp.ndarray) -> jnp.ndarray:
        T, N = spikes.shape
        E = weights.shape[0]

        is_exc = original_weights >= 0
        w_min_mag = jnp.minimum(jnp.abs(self.w_min), jnp.abs(self.w_max))
        w_max_mag = jnp.maximum(jnp.abs(self.w_min), jnp.abs(self.w_max))

        if self.integer_traces:
            shift_plus = int(jnp.round(jnp.log2(self.tau_plus))) if self.tau_plus > 1 else 1
            shift_minus = int(jnp.round(jnp.log2(self.tau_minus))) if self.tau_minus > 1 else 1
            A_p = int(self.A_plus * 256)
            A_m = int(abs(self.A_minus) * 256)
            sign = jnp.where(is_exc, 1, -1)

            def step(carry, t):
                mag, tr_pre_syn, tr_post_neuron = carry
                idx_t_minus_d = t - delays
                valid_pre = idx_t_minus_d >= 0
                arr_pre = jnp.where(valid_pre, spikes[idx_t_minus_d, pre], 0).astype(jnp.int32)
                spk_post_now = spikes[t, post].astype(jnp.int32)
                
                tr_pre_syn = _decay_integer(tr_pre_syn, shift_plus)
                tr_post_neuron = _decay_integer(tr_post_neuron, shift_minus)
                
                dw = jnp.where(spk_post_now, A_p * tr_pre_syn, 0) - jnp.where(arr_pre, A_m * tr_post_neuron[post], 0)
                mag = jnp.clip(mag + (dw // 256), int(w_min_mag), int(w_max_mag))
                
                tr_pre_syn = tr_pre_syn + arr_pre * 256
                tr_post_neuron = tr_post_neuron.at[jnp.arange(N)].add((spikes[t] * 256).astype(jnp.int32))
                return (mag, tr_pre_syn, tr_post_neuron), None

            init_carry = (jnp.abs(weights).astype(jnp.int32), jnp.zeros(E, dtype=jnp.int32), jnp.zeros(N, dtype=jnp.int32))
            (final_mag, _, _), _ = jax.lax.scan(step, init_carry, jnp.arange(T))
            final_w = sign * jnp.clip(final_mag, int(w_min_mag), int(w_max_mag))
        else:
            sign = jnp.where(is_exc, 1.0, -1.0)
            A_m = abs(self.A_minus)

            def step(carry, t):
                mag, tr_pre_syn, tr_post_neuron = carry
                idx_t_minus_d = t - delays
                valid_pre = idx_t_minus_d >= 0
                arr_pre = jnp.where(valid_pre, spikes[idx_t_minus_d, pre], 0.0)
                spk_post_now = spikes[t, post].astype(jnp.int32)
                
                tr_pre_syn = tr_pre_syn * self.decay_plus
                tr_post_neuron = tr_post_neuron * self.decay_minus
                
                if self.soft_bounds:
                    dw = spk_post_now * self.A_plus * tr_pre_syn * (w_max_mag - mag) - \
                         arr_pre * A_m * tr_post_neuron[post] * (mag - w_min_mag)
                else:
                    dw = spk_post_now * self.A_plus * tr_pre_syn - arr_pre * A_m * tr_post_neuron[post]
                
                mag = jnp.clip(mag + dw, w_min_mag, w_max_mag)
                tr_pre_syn = tr_pre_syn + arr_pre
                tr_post_neuron = tr_post_neuron.at[jnp.arange(N)].add(spikes[t])
                return (mag, tr_pre_syn, tr_post_neuron), None

            init_carry = (jnp.abs(weights).astype(jnp.float32), jnp.zeros(E, dtype=jnp.float32), jnp.zeros(N, dtype=jnp.float32))
            (final_mag, _, _), _ = jax.lax.scan(step, init_carry, jnp.arange(T))
            final_w = sign * jnp.clip(final_mag, w_min_mag, w_max_mag)

        final_w = jnp.where(is_exc, jnp.maximum(final_w, 0.0), jnp.minimum(final_w, 0.0))
        return final_w

    def declared_cost(self, num_neurons: int, num_synapses: int, ticks: int) -> Tuple[int, int]:
        bytes_cost = num_synapses * 4 + num_neurons * 4
        ops_cost = num_synapses * ticks * 10
        return (bytes_cost, ops_cost)

class HebbianRule:
    def __init__(self, eta: float = 0.01, norm_target: float = 1.0, norm_type: str = "l1_subtractive"):
        self.eta = eta
        self.norm_target = norm_target
        self.norm_type = norm_type

    def step(self, weights: jnp.ndarray, pre: jnp.ndarray, post: jnp.ndarray,
             spikes_post: jnp.ndarray, arrivals_pre: jnp.ndarray,
             num_neurons: int, original_weights: Optional[jnp.ndarray] = None) -> jnp.ndarray:
        """Single tick step update for online simulation loop."""
        arr_pre = arrivals_pre
        spk_post = spikes_post[post]
        
        if self.norm_type == "oja":
            dw = self.eta * spk_post * (arr_pre - spk_post * weights)
        else:
            dw = self.eta * arr_pre * spk_post
            
        w_new = weights + dw
        
        if self.norm_type.startswith("l1"):
            sum_w = jnp.zeros(num_neurons).at[post].add(w_new)
            post_sums = sum_w[post]
            if self.norm_type == "l1_multiplicative":
                scale = jnp.where(post_sums > 0, self.norm_target / post_sums, 1.0)
                w_new = w_new * scale
            elif self.norm_type == "l1_subtractive":
                diff = (post_sums - self.norm_target)
                deg = jnp.zeros(num_neurons).at[post].add(1.0)
                deg_post = deg[post]
                sub = jnp.where(deg_post > 0, diff / deg_post, 0.0)
                w_new = w_new - sub
                
        if original_weights is not None:
            is_exc = original_weights >= 0
            sign = jnp.where(is_exc, 1.0, -1.0)
            w_new = sign * jnp.maximum(0.0, jnp.abs(w_new))
        else:
            w_new = jnp.maximum(0.0, w_new)
            
        return w_new

    def apply(self, weights: jnp.ndarray, pre: jnp.ndarray, post: jnp.ndarray, delays: jnp.ndarray,
              spikes: jnp.ndarray, original_weights: jnp.ndarray) -> jnp.ndarray:
        T, N = spikes.shape

        def step(w, t):
            idx_t_minus_d = t - delays
            valid_pre = idx_t_minus_d >= 0
            arr_pre = jnp.where(valid_pre, spikes[idx_t_minus_d, pre], 0.0)
            return self.step(w, pre, post, spikes[t], arr_pre, N, original_weights), None

        final_w, _ = jax.lax.scan(step, weights.astype(jnp.float32), jnp.arange(T))
        if original_weights is not None:
            is_exc = original_weights >= 0
            sign = jnp.where(is_exc, 1.0, -1.0)
            final_w = sign * jnp.maximum(0.0, jnp.abs(final_w))
        return final_w

    def declared_cost(self, num_neurons: int, num_synapses: int, ticks: int) -> Tuple[int, int]:
        bytes_cost = num_synapses * 4
        ops_cost = num_synapses * ticks * 8
        return (bytes_cost, ops_cost)

class ThreeFactorRule:
    def __init__(self, eta: float = 0.01, tau_e: float = 20.0):
        self.eta = eta
        self.tau_e = tau_e
        self.decay_e = jnp.exp(-1.0 / tau_e) if tau_e > 0 else 0.0

    def init_state(self, num_synapses: int) -> jnp.ndarray:
        return jnp.zeros(num_synapses, dtype=jnp.float32)

    def step(self, weights: jnp.ndarray, pre: jnp.ndarray, post: jnp.ndarray,
             spikes_post: jnp.ndarray, arrivals_pre: jnp.ndarray,
             elig: jnp.ndarray, modulator_val: Union[float, jnp.ndarray],
             original_weights: Optional[jnp.ndarray] = None) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Single tick step for ThreeFactorRule."""
        spk_post = spikes_post[post]
        elig = elig * self.decay_e + arrivals_pre * spk_post
        mod_post = modulator_val if jnp.ndim(modulator_val) == 0 else modulator_val[post]
        dw = self.eta * elig * mod_post
        weights = weights + dw
        if original_weights is not None:
            is_exc = original_weights >= 0
            weights = jnp.where(is_exc, jnp.maximum(weights, 0), jnp.minimum(weights, 0))
        return weights, elig

    def apply(self, weights: jnp.ndarray, pre: jnp.ndarray, post: jnp.ndarray, delays: jnp.ndarray,
              spikes: jnp.ndarray, modulator: jnp.ndarray, original_weights: jnp.ndarray) -> jnp.ndarray:
        T, N = spikes.shape
        E = weights.shape[0]
        is_global_modulator = modulator.ndim == 1
        
        def step(carry, t):
            w, elig = carry
            idx_t_minus_d = t - delays
            valid_pre = idx_t_minus_d >= 0
            arr_pre = jnp.where(valid_pre, spikes[idx_t_minus_d, pre], 0.0)
            mod_val = modulator[t] if is_global_modulator else modulator[t]
            w, elig = self.step(w, pre, post, spikes[t], arr_pre, elig, mod_val, original_weights)
            return (w, elig), None

        init_carry = (weights.astype(jnp.float32), jnp.zeros(E, dtype=jnp.float32))
        (final_w, _), _ = jax.lax.scan(step, init_carry, jnp.arange(T))
        is_exc = original_weights >= 0
        final_w = jnp.where(is_exc, jnp.maximum(final_w, 0), jnp.minimum(final_w, 0))
        return final_w

    def declared_cost(self, num_neurons: int, num_synapses: int, ticks: int) -> Tuple[int, int]:
        bytes_cost = num_synapses * 4
        ops_cost = num_synapses * ticks * 6
        return (bytes_cost, ops_cost)


class BTSPRule:
    """Behavioural-timescale synaptic plasticity (C28): one-shot, seconds-wide, weight-dependent and bidirectional.

    A dendritic plateau potential in a postsynaptic cell potentiates the inputs that were active seconds before or after
    it, after a single event (Bittner et al. 2017, Science 357:1033-1036); the same event depresses inputs that are
    already strong (Milstein et al. 2021, eLife 10:e73046).
    Model (after Milstein et al. 2021): a presynaptic eligibility trace ET (each arriving spike adds 1, decay `tau_et`
    ms) and a postsynaptic instructive signal IS (each plateau adds 1, decay `tau_is` ms); per tick::

        dw = eta * ET * IS[post] * (k_plus * (w_max - w) - k_minus * w)

    so the weight moves towards w* = k_plus w_max / (k_plus + k_minus): weak inputs grow, strong ones shrink. Plateaus are
    given by the caller (e.g. a dendritic threshold, an instructive input, or a neuromodulator burst). `eta` 0 = no-op.
    Weights keep their sign (Dale): the rule acts on magnitudes.
    """

    def __init__(self, eta: float = 0.0, tau_et: float = 1000.0, tau_is: float = 1000.0, k_plus: float = 1.0,
                 k_minus: float = 0.5, w_max: float = 1000.0):
        self.eta, self.k_plus, self.k_minus, self.w_max = eta, k_plus, k_minus, w_max
        self.tau_et, self.tau_is = tau_et, tau_is
        self.decay_et = float(jnp.exp(-1.0 / tau_et)) if tau_et > 0 else 0.0
        self.decay_is = float(jnp.exp(-1.0 / tau_is)) if tau_is > 0 else 0.0

    def init_state(self, num_neurons: int, num_synapses: int) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """(ET per synapse, IS per neuron)."""
        return jnp.zeros(num_synapses, jnp.float32), jnp.zeros(num_neurons, jnp.float32)

    def step(self, weights: jnp.ndarray, post: jnp.ndarray, arrivals_pre: jnp.ndarray, plateau_post: jnp.ndarray,
             et: jnp.ndarray, is_: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """One tick: arrivals_pre (E,) spikes arriving at each synapse; plateau_post (N,) plateau events."""
        et = et * self.decay_et + arrivals_pre
        is_ = is_ * self.decay_is + plateau_post
        mag = jnp.abs(weights)
        dmag = self.eta * et * is_[post] * (self.k_plus * (self.w_max - mag) - self.k_minus * mag)
        mag = jnp.clip(mag + dmag, 0.0, self.w_max)
        return jnp.sign(weights) * mag + jnp.where(weights == 0, mag, 0.0), et, is_

    def fixed_point(self) -> float:
        """Weight towards which repeated pairings drive a synapse."""
        return self.k_plus * self.w_max / (self.k_plus + self.k_minus)

    def declared_cost(self, num_neurons: int, num_synapses: int, ticks: int) -> Tuple[int, int]:
        return num_synapses * 8 + num_neurons * 4, num_synapses * ticks * 10


class ConsolidationRule:
    """Two-timescale synapse with tagging and capture (C28): a fast, labile component that decays, and a slow component
    that captures it.

    Early potentiation only tags a synapse; it becomes lasting if plasticity-related products arrive while the tag is
    there (synaptic tagging and capture: Frey & Morris 1997, Nature 385:533-536). Model: every change dw from another rule (STDP,
    three-factor, BTSP) goes to the fast component u; per tick u decays with `tau_fast` ms and a fraction `rate` x gate
    of u moves to the slow component s (gate: 1, or a per-synapse / per-cell capture signal such as dopamine);
    the weight used by the network is w = s + u. With `tau_fast` <= 0 the rule is off: dw goes straight to s.
    """

    def __init__(self, tau_fast: float = 0.0, rate: float = 0.0):
        self.tau_fast, self.rate = tau_fast, rate
        self.decay = float(jnp.exp(-1.0 / tau_fast)) if tau_fast > 0 else 0.0

    def init_state(self, weights: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """(slow, fast): the initial weights are all slow."""
        return jnp.asarray(weights, jnp.float32), jnp.zeros_like(jnp.asarray(weights, jnp.float32))

    def step(self, slow: jnp.ndarray, fast: jnp.ndarray, dw: jnp.ndarray,
             gate: Union[float, jnp.ndarray] = 1.0) -> Tuple[jnp.ndarray, jnp.ndarray]:
        if self.tau_fast <= 0:
            return slow + dw, fast
        fast = fast + dw
        move = self.rate * gate * fast
        return slow + move, (fast - move) * self.decay

    @staticmethod
    def weight(slow: jnp.ndarray, fast: jnp.ndarray) -> jnp.ndarray:
        return slow + fast

    def declared_cost(self, num_neurons: int, num_synapses: int, ticks: int) -> Tuple[int, int]:
        return num_synapses * 8, num_synapses * ticks * 5


class CaptureSignal:
    """Cell-wide capture signal (C29): the slow variable that turns a tagged, labile change into a lasting one.

    Strong activity makes a cell synthesise plasticity-related products, which serve every tagged synapse of the cell for a
    while; neuromodulators gate the synthesis (Frey & Morris 1997, Nature 385:533-536; Redondo & Morris 2011, Nat Rev
    Neurosci 12:17-30). Model: one number p in [0, 1] per cell::

        p <- p exp(-1 / tau) + rate x drive x modulator x (1 - p)

    `drive` (N,): events of the cell in this tick (plateau potentials, or spikes). `modulator`: scalar or (N,). The gate of
    `ConsolidationRule` is `gate(p, post)`, one value per synapse. `tau` in ms (default 10 minutes). `rate` 0 = off (p stays
    0, so nothing is captured)."""

    def __init__(self, rate: float = 0.0, tau: float = 600_000.0):
        if not 0.0 <= rate <= 1.0 or tau <= 0:
            raise ValueError("CaptureSignal: rate must be in [0, 1] and tau > 0")
        self.rate, self.tau = float(rate), float(tau)
        self.loss = float(-jnp.expm1(-1.0 / tau))              # 1 - exp(-1 / tau), exact for slow signals

    def init_state(self, num_neurons: int) -> jnp.ndarray:
        return jnp.zeros(num_neurons, jnp.float32)

    def step(self, p: jnp.ndarray, drive: jnp.ndarray, modulator: Union[float, jnp.ndarray] = 1.0) -> jnp.ndarray:
        x = jnp.clip(self.rate * jnp.asarray(drive, jnp.float32) * modulator, 0.0, 1.0)
        return p - self.loss * p + x * (1.0 - p)

    @staticmethod
    def gate(p: jnp.ndarray, post: jnp.ndarray) -> jnp.ndarray:
        return p[post]

    def declared_cost(self, num_neurons: int, num_synapses: int, ticks: int) -> Tuple[int, int]:
        return num_neurons * 4, num_neurons * ticks * 6


def run_plastic(net, ext, btsp: BTSPRule, model: str = "active_dendrite", consolidation: Optional[ConsolidationRule] = None,
                capture: Optional[CaptureSignal] = None, modulator: Union[float, jnp.ndarray] = 1.0, plastic=None,
                seed: int = 12345) -> dict:
    """Simulates a network whose weights change while it runs, driven by the cells' own plateau potentials (C29).

    ext: (ticks, N) int32 external current. `model`: a neuron model whose state has `plateau` events
    (`models.active_dendrite`). `btsp` changes the weights of the plastic synapses at every tick. With `consolidation`, these
    changes are labile and are captured through `capture` (gate 1 without it); `modulator`: a number or (ticks,), gates the
    capture signal. `plastic`: (E,) bool (default: the network's `plastic` mask from development, else every excitatory
    synapse). Returns numpy arrays: `spikes` and `plateaus` (ticks, N), `weights` (E,) in the order of the network's synapse
    arrays, `capture` (ticks, N) or None. The network is not changed. O(ticks x (N + E)) time, O(ticks x N) memory."""
    import numpy as np
    from .jax_backend import pack
    from .models import get_model
    mdl = get_model(model)
    arr = {k: jnp.asarray(v) for k, v in pack(net).items()}
    st = mdl.init_state(arr, seed)
    if "plateau" not in st:
        raise ValueError(f"run_plastic: the model {model!r} makes no plateau potentials; use 'active_dendrite' or a variant of it")
    N, E, ext = int(arr["n"]), int(np.sum(np.asarray(arr["valid"]))), jnp.asarray(ext, jnp.int32)
    if ext.ndim != 2 or ext.shape[1] != N:
        raise ValueError(f"run_plastic: ext must be (ticks, {N}), got {ext.shape}")
    w0 = arr["weight"].astype(jnp.float32)
    if plastic is None:
        plastic = getattr(net, "_plastic", None)
    mask = np.zeros(len(w0), bool)
    mask[:E] = np.asarray(w0[:E]) > 0 if plastic is None else np.asarray(plastic, bool)
    mask, post = jnp.asarray(mask), arr["post"].astype(jnp.int32)
    mod = jnp.broadcast_to(jnp.asarray(modulator, jnp.float32), (ext.shape[0],))
    cons = consolidation if consolidation is not None else ConsolidationRule()
    slow, fast = cons.init_state(w0)
    et, is_ = btsp.init_state(N, len(w0))

    def step(carry, x):
        st, slow, fast, et, is_, p = carry
        cur, m = x
        w = cons.weight(slow, fast)
        st, spikes, arrivals = mdl.tick(dict(arr, weight=w), st, cur)
        event = st["plateau"].astype(jnp.float32)
        w_new, et, is_ = btsp.step(w, post, arrivals.astype(jnp.float32), event, et, is_)
        gate = 1.0
        if capture is not None:
            p = capture.step(p, event, m)
            gate = capture.gate(p, post)
        slow, fast = cons.step(slow, fast, jnp.where(mask, w_new - w, 0.0), gate)
        return (st, slow, fast, et, is_, p), (spikes, st["plateau"], p if capture is not None else jnp.zeros(0))

    p0 = (capture or CaptureSignal()).init_state(N)
    (_, slow, fast, *_), (spikes, plateaus, trace) = jax.lax.scan(step, (st, slow, fast, et, is_, p0), (ext, mod))
    return dict(spikes=np.asarray(spikes), plateaus=np.asarray(plateaus), weights=np.asarray(cons.weight(slow, fast))[:E],
                capture=np.asarray(trace) if capture is not None else None)
