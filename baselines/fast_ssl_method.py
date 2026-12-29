"""Per-block Fast SSL paper recipe; independent of AAKD losses and training.

Only explicit construction/adapt() performs work. No pretrained checkpoint,
survey reader, filesystem output, GPU selection, or long run occurs on import.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import time
from typing import Callable

import numpy as np
import torch
from torch import nn

from .fast_ssl_model import DEFAULT_CHANNELS, PAPER_SHA256, FastSSLNet


@dataclass(frozen=True)
class FastSSLConfig:
    channels: tuple[int,int,int,int] = DEFAULT_CHANNELS
    global_depth: int = 2
    kernel_size: int = 3
    target_probability: float = 0.5  # paper p is unspecified
    learning_rate: float = 1e-4
    adam_betas: tuple[float,float] = (0.9,0.999)  # unspecified Adam defaults
    adam_eps: float = 1e-8
    plateau_patience: int = 500
    lr_factor: float = 0.8
    max_iterations: int = 50000
    normalization: str = "identity"  # no normalization is described in paper
    max_mask_resamples: int = 1000

    def __post_init__(self):
        if not 0 < self.target_probability < 1:
            raise ValueError("target_probability must lie strictly between zero and one")
        if self.learning_rate <= 0 or self.adam_eps <= 0 or self.plateau_patience < 1 or not 0 < self.lr_factor < 1:
            raise ValueError("invalid optimization configuration")
        if self.max_iterations < 1 or self.max_iterations > 50000 or self.max_mask_resamples < 1:
            raise ValueError("native maximum is 50000 iterations; counts must be positive")
        if self.normalization not in ("identity","observed_p99"):
            raise ValueError("normalization must be identity or explicitly declared observed_p99")
        if len(self.adam_betas) != 2 or any(not 0 <= b < 1 for b in self.adam_betas):
            raise ValueError("invalid Adam betas")


def sanitize_observation(observed, mask, valid):
    y = np.asarray(observed,dtype=np.float32)
    m, v = np.asarray(mask), np.asarray(valid)
    if y.ndim != 3 or m.shape != y.shape[1:] or v.shape != m.shape or min(y.shape) < 1:
        raise ValueError("expected observed [T,I,J] and spatial masks")
    if not np.isin(m,(0,1)).all() or not np.isin(v,(0,1)).all():
        raise ValueError("masks must be binary")
    m,v = m.astype(bool),v.astype(bool)
    if np.any(m & ~v) or not m.any():
        raise ValueError("invalid original observation support")
    safe = np.where(m[None],y,np.float32(0)).astype(np.float32)
    if not np.isfinite(safe).all():
        raise ValueError("nonfinite originally observed amplitude")
    return safe,m,v


def bernoulli_pair(original_mask, rng, target_probability=0.5, max_resamples=1000):
    """Eq. (8): Ma splits into Mt=Ma*B and Mi=Ma*(1-B), each iteration.

    Double sampling means initial acquisition sampling followed by this split,
    not two independent Bernoulli masks that can overlap. Empty splits are
    rejected (explicit implementation assumption), never replaced by fixed count.
    """
    m = np.asarray(original_mask)
    if m.ndim != 2 or not np.isin(m,(0,1)).all() or int(m.sum()) < 2:
        raise ValueError("at least two originally observed traces are needed")
    if not 0 < target_probability < 1:
        raise ValueError("invalid Bernoulli probability")
    m = m.astype(bool)
    for attempt in range(1,max_resamples+1):
        b = rng.random(m.shape) < target_probability
        mt,mi = m & b,m & ~b
        if mt.any() and mi.any():
            return mi,mt,attempt
    raise ValueError("failed to obtain nonempty Bernoulli input/target split")


def masked_mae(prediction, available_target, target_mask):
    """Eq. (11): MAE(o*Mt, Dt), using full-tensor mean reduction.

    The mean includes every tensor element, with zero error outside the
    target mask. The paper does not specify the reduction denominator.
    """
    if prediction.shape != available_target.shape:
        raise ValueError("prediction and target shapes differ")
    mask = target_mask.bool().expand_as(prediction)
    return torch.where(mask,(prediction-available_target).abs(),torch.zeros_like(prediction)).mean()


class PaperPlateau:
    """Decay by .8 after 500 successive iterations without a strict new minimum."""
    def __init__(self, optimizer, patience=500, factor=0.8):
        if patience < 1 or not 0 < factor < 1:
            raise ValueError("invalid plateau schedule")
        self.optimizer, self.patience, self.factor = optimizer, patience, factor
        self.best, self.bad_steps, self.reductions = math.inf,0,0

    def step(self, loss):
        value = float(loss)
        if not math.isfinite(value):
            raise ValueError("nonfinite training loss")
        if value < self.best:
            self.best,self.bad_steps = value,0
            return False
        self.bad_steps += 1
        if self.bad_steps >= self.patience:
            for group in self.optimizer.param_groups:
                group["lr"] *= self.factor
            self.bad_steps = 0
            self.reductions += 1
            return True
        return False


def _state_hash(model):
    h = hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):
        a = t.detach().cpu().contiguous()
        h.update(f"{name}|{a.dtype}|{tuple(a.shape)}\n".encode())
        h.update(a.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest().upper()


def _scale(safe,mask,mode):
    if mode == "identity":
        return 1.0,"PAPER_UNSPECIFIED_IDENTITY_ASSUMPTION"
    # Optional observed-amplitude scaling for the shared evaluation protocol.
    values = np.abs(safe[:,mask])
    if not np.count_nonzero(values):
        return 1.0,"COMMON_PROTOCOL_ZERO_OBS_IDENTITY"
    value = float(np.percentile(values,99))
    if value == 0:
        value = float(np.percentile(values[values>0],99))
    if not np.isfinite(value) or value <= 0:
        raise ValueError("invalid observed-only scale")
    return value,"COMMON_PROTOCOL_OBSERVED_P99"


class FastSSLMethod:
    """One fresh random model and optimizer per target block.

    Repeated adapt calls on this object are refused. Create a new object with
    the protocol's deterministic seed for each block. model_factory is solely
    an injection hook for tiny tests or explicitly recorded structural variants.
    """
    def __init__(self, config=None, device="cpu", seed=0, model_factory: Callable | None=None):
        self.config = FastSSLConfig() if config is None else config
        self.device, self.seed = torch.device(device),int(seed)
        if not 0 <= self.seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(generator.get_state())
            self.model = (FastSSLNet(self.config.channels,self.config.global_depth,self.config.kernel_size)
                          if model_factory is None else model_factory())
        self.model.to(device=self.device,dtype=torch.float32)
        self.initial_state_hash = _state_hash(self.model)
        self.optimizer = torch.optim.Adam(self.model.parameters(),lr=self.config.learning_rate,
                                          betas=self.config.adam_betas,eps=self.config.adam_eps,
                                          weight_decay=0.,amsgrad=False)
        self.scheduler = PaperPlateau(self.optimizer,self.config.plateau_patience,self.config.lr_factor)
        self.rng = np.random.default_rng(self.seed ^ 0x4653534C)
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        self.injected_model = model_factory is not None
        self._adapt_started = False
        self._last_observation_identity = None

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def adapt(self, observed, mask, valid, time_limit_seconds=None, step_callback=None, start_iteration=0, previous_stats=None):
        if self._adapt_started:
            raise RuntimeError("fresh per-block model/optimizer required; adapt cannot be resumed on this instance")
        if time_limit_seconds is not None and (not math.isfinite(time_limit_seconds) or time_limit_seconds <= 0):
            raise ValueError("time_limit_seconds must be positive or None for native full-training cap")
        self._adapt_started = True
        self._synchronize()
        started = time.perf_counter()
        safe,m,v = sanitize_observation(observed,mask,valid)
        if int(m.sum()) < 2:
            raise ValueError("at least two observed traces are needed for self-supervision")
        scale,scale_mode = _scale(safe,m,self.config.normalization)
        normalized = safe/np.float32(scale)
        if not np.isfinite(normalized).all():
            raise ValueError("nonfinite normalized observation")
        target = torch.from_numpy(normalized[None,None]).to(self.device)
        self._last_observation_identity = hashlib.sha256(safe.tobytes()+m.tobytes()+v.tobytes()).hexdigest()
        self.model.train()
        previous_stats = {} if previous_stats is None else previous_stats
        if not 0 <= start_iteration < self.config.max_iterations: raise ValueError('INVALID_RESUME_ITERATION')
        losses,flip_count,resamples,steps = [],int(previous_stats.get('polarity_reversal_count',0)),0,start_iteration
        callback_seconds = 0.0
        stop_reason = "max_iterations"
        for index in range(start_iteration,self.config.max_iterations):
            self._synchronize()
            if time_limit_seconds is not None and time.perf_counter()-started-callback_seconds >= time_limit_seconds:
                stop_reason = "time_limit"
                break
            mi,mt,attempts = bernoulli_pair(m,self.rng,self.config.target_probability,self.config.max_mask_resamples)
            resamples += attempts-1
            flipped = bool(self.rng.random() < 0.5)
            flip_count += int(flipped)
            polarity = -1.0 if flipped else 1.0
            input_mask = torch.from_numpy(mi[None,None,None]).to(self.device)
            target_mask = torch.from_numpy(mt[None,None,None]).to(self.device)
            augmented = target*polarity
            network_input = torch.where(input_mask,augmented,torch.zeros_like(augmented))
            self.optimizer.zero_grad(set_to_none=True)
            prediction = self.model(network_input)
            if prediction.shape != target.shape or not bool(torch.isfinite(prediction).all()):
                raise ValueError("invalid Fast SSL network output")
            loss = masked_mae(prediction,augmented,target_mask)
            if not bool(torch.isfinite(loss)):
                raise ValueError("nonfinite Fast SSL loss")
            loss.backward()
            gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
            if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
                raise ValueError("absent or nonfinite Fast SSL gradients")
            self.optimizer.step()
            value = float(loss.detach().cpu())
            reduced = self.scheduler.step(value)
            steps = index+1
            losses.append(value)
            self._synchronize()
            elapsed = time.perf_counter()-started-callback_seconds
            if step_callback is not None:
                # Monitoring, checkpoint serialization and guard checks are
                # separate overhead. Synchronize on both sides so a callback's
                # own CUDA work cannot leak into the next update's timing.
                callback_started = time.perf_counter()
                try:
                    continue_run = step_callback({"iteration":steps,"masked_mae":value,
                        "learning_rate":self.optimizer.param_groups[0]["lr"],"lr_reduced":reduced,
                        "elapsed_adaptation_seconds":elapsed+previous_stats.get("elapsed_adaptation_seconds",0.),"target_trace_count":int(mt.sum()),
                        "input_trace_count":int(mi.sum()),"polarity_reversed":flipped})
                finally:
                    self._synchronize()
                    callback_seconds += time.perf_counter()-callback_started
                if continue_run is False:
                    stop_reason = "callback_stop"
                    break
        self._synchronize()
        wall_seconds = time.perf_counter()-started
        elapsed = wall_seconds-callback_seconds
        self.model.eval()
        return {"method":"FAST_SSL_PAPER_STRUCTURE_REPRODUCTION","status":"RESEARCH_REPRODUCTION_PENDING_REAL_VALIDATION",
                "paper_sha256":PAPER_SHA256,"config":asdict(self.config),"seed":self.seed,
                "initial_state_hash":self.initial_state_hash,"parameter_count":self.parameter_count,
                "injected_model":self.injected_model,"optimizer":"Adam","optimizer_updates":steps,
                "adaptation_seconds":elapsed+previous_stats.get("elapsed_adaptation_seconds",0.),"time_limit_seconds":time_limit_seconds,"stop_reason":stop_reason,
                "resumed_from_iteration":start_iteration,"empty_split_resamples_scope":"current process segment",
                "adaptation_wall_seconds":wall_seconds,"callback_overhead_seconds":callback_seconds,
                "minimum_masked_mae":min(losses) if losses else None,"last_masked_mae":losses[-1] if losses else None,
                "lr_reductions":self.scheduler.reductions,"final_learning_rate":self.optimizer.param_groups[0]["lr"],
                "polarity_reversal_count":flip_count,"empty_split_resamples":resamples,
                "normalization_scale":scale,"normalization_mode":scale_mode,
                "whole_block_training":True,"original_missing_target_reads":0,
                "checkpoint_selection":"last completed iterate, no ground-truth selection",
                "time_stop_granularity":"between complete optimizer iterations"}

    @torch.no_grad()
    def predict(self, observed, mask, valid, hard_data_consistency=False):
        safe,m,v = sanitize_observation(observed,mask,valid)
        identity = hashlib.sha256(safe.tobytes()+m.tobytes()+v.tobytes()).hexdigest()
        if self._last_observation_identity is not None and identity != self._last_observation_identity:
            raise ValueError("prediction observation differs from this block's adaptation observation")
        scale,_ = _scale(safe,m,self.config.normalization)
        x = torch.from_numpy((safe/np.float32(scale))[None,None]).to(self.device)
        self.model.eval()
        result = self.model(x)[0,0].detach().cpu().numpy()*np.float32(scale)
        if result.shape != safe.shape or not np.isfinite(result).all():
            raise ValueError("invalid Fast SSL reconstruction")
        if hard_data_consistency:
            result = np.where(m[None],safe,result)
        return np.where(v[None],result,np.float32(0)).astype(np.float32)
