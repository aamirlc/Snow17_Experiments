"""Fused SNOW-17 time loop (opt-in fast path of ``SNOW17Diff(backend="fused")``).

The whole time loop runs in one compiled call: the state-independent part of every
step (melt factor, rain/snow partition, potential melt) in parallel over batch x time,
the state recurrence with one CUDA thread per sample (OpenMP over samples on the CPU).
The gradient is a hand-written reverse sweep through the recurrence (``snow17_core.h``),
wrapped in a ``torch.autograd.Function``. The equations and PyTorch's sub-gradient conventions are
those of the PyTorch reference loop in ``diff_snow17.py``; ``tests/test_snow17_fused.py``
checks values and gradients against it.

The shared libraries are compiled on first use (``nvcc`` for CUDA tensors, ``g++`` for
CPU tensors) and cached in ``$SNOW17_FUSED_CACHE`` (default ``~/.cache/snow17_fused``),
keyed by a hash of the sources, compiler and flags. ``nvcc`` is looked up in
``$SNOW17_NVCC``, ``$CUDA_HOME/bin``, ``$CUDA_PATH/bin``, ``PATH`` and ``/usr/local/cuda/bin``.

Limitations: first-order gradients only (no double backward); no gradient w.r.t.
latitude (it only enters through the ``lat < 54`` switch, so it is zero in the
reference as well).
"""
import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading

import torch
from torch.autograd.function import once_differentiable

_HERE = os.path.dirname(os.path.abspath(__file__))
_SOURCES = ("snow17_core.h", "snow17_cuda.cu", "snow17_cpu.cpp")
N_INPUTS = 13   # time, prec, tair, scf, uadj, mbase, mfmax, mfmin, tipm, nmf, plwhc, pxtemp1, pxtemp2
N_STATES = 4    # ati, w_q, w_i, deficit
N_WORK = 9      # state-independent per-step quantities (see snow17_core.h)
STATE_NAMES = ("ati", "w_q", "w_i", "deficit")
FLAG_RIPE_STANDALONE = 1
FLAG_RAIN_SNOW_LINEAR = 2

_libs = {}
_lock = threading.Lock()


class FusedBuildError(RuntimeError):
    pass


def _find_nvcc():
    cands = [os.environ.get("SNOW17_NVCC")]
    for var in ("CUDA_HOME", "CUDA_PATH"):
        if os.environ.get(var):
            cands.append(os.path.join(os.environ[var], "bin", "nvcc"))
    cands += [shutil.which("nvcc"), "/usr/local/cuda/bin/nvcc"]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    raise FusedBuildError(
        "backend='fused' on a CUDA device needs nvcc (CUDA toolkit) to compile the kernel; "
        "set SNOW17_NVCC or CUDA_HOME, or use backend='torch'.")


def _cache_dir():
    d = os.environ.get("SNOW17_FUSED_CACHE") or os.path.join(
        os.path.expanduser("~"), ".cache", "snow17_fused")
    os.makedirs(d, exist_ok=True)
    return d


def _version(compiler):
    try:
        return subprocess.run([compiler, "--version"], capture_output=True, text=True).stdout
    except OSError as e:
        raise FusedBuildError(f"cannot run {compiler}: {e}")


def _build(kind):
    """Compile (or fetch from the cache) the shared library for kind in {'cpu', 'cuda'}."""
    if kind == "cuda":
        compiler = _find_nvcc()
        # --fmad=false: no fused multiply-add, so branch decisions match the reference
        cmd = [compiler, "-O3", "--fmad=false", "-std=c++14", "-shared", "-Xcompiler", "-fPIC"]
        src = "snow17_cuda.cu"
    else:
        compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
        if not compiler:
            raise FusedBuildError("backend='fused' on the CPU needs a C++ compiler (g++).")
        cmd = [compiler, "-O2", "-ffp-contract=off", "-fno-fast-math", "-std=c++14", "-shared",
               "-fPIC", "-fopenmp"]
        src = "snow17_cpu.cpp"
    h = hashlib.sha256()
    for name in _SOURCES:
        with open(os.path.join(_HERE, name), "rb") as fh:
            h.update(fh.read())
    h.update(" ".join(cmd).encode())
    h.update(_version(compiler).encode())
    out = os.path.join(_cache_dir(), f"libsnow17_{kind}_{h.hexdigest()[:16]}.so")
    if not os.path.exists(out):
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=os.path.dirname(out))
        os.close(fd)
        try:
            r = subprocess.run(cmd + ["-o", tmp, os.path.join(_HERE, src)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise FusedBuildError(f"compiling {src} failed:\n{' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
            os.replace(tmp, out)  # atomic: safe with concurrent processes
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    return out


def _load(kind):
    with _lock:
        if kind not in _libs:
            lib = ctypes.CDLL(_build(kind))
            p, i, d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
            pre = [i, p] if kind == "cuda" else []
            for sfx in ("f64", "f32"):
                f = getattr(lib, f"snow17_forward_{kind}_{sfx}")
                f.argtypes = pre + [p, p, p, d, i, i, i, p, p, p, p]
                f.restype = i
                b = getattr(lib, f"snow17_backward_{kind}_{sfx}")
                b.argtypes = pre + [p, p, p, d, i, i, i, p, p, p, p, p, p, p, p]
                b.restype = i
            _libs[kind] = lib
        return _libs[kind]


def is_available(device="cpu"):
    """True if the fused backend can be built/loaded for ``device``."""
    try:
        _load("cuda" if torch.device(device).type == "cuda" else "cpu")
        return True
    except (FusedBuildError, OSError):
        return False


def _call(name, ref, *args):
    """Call the compiled function ``name`` on the device/stream of tensor ``ref``."""
    sfx = {torch.float64: "f64", torch.float32: "f32"}[ref.dtype]
    if ref.is_cuda:
        fn = getattr(_load("cuda"), f"snow17_{name}_cuda_{sfx}")
        idx = ref.device.index if ref.device.index is not None else torch.cuda.current_device()
        stream = torch.cuda.current_stream(idx).cuda_stream
        rc = fn(idx, stream, *args)
    else:
        fn = getattr(_load("cpu"), f"snow17_{name}_cpu_{sfx}")
        rc = fn(*args)
    if rc != 0:
        raise RuntimeError(f"fused SNOW-17 {name} failed with CUDA error code {rc}")


def _ptr(t):
    return None if t is None else t.data_ptr()


class _Snow17FusedFn(torch.autograd.Function):
    """x: (B, T, 13) packed per-step inputs; lat, p_atm: (B,). Returns swe (B, T),
    outflow (B, T), states (B, T, 4) [ati, w_q, w_i, deficit after each step] and the
    state-independent per-step work array d (B, T, 9) (not differentiable; kept for the
    reverse sweep)."""

    @staticmethod
    def forward(ctx, x, lat, p_atm, dt, flags):
        B, T, _ = x.shape  # x, lat, p_atm are contiguous (see snow17_fused)
        d = x.new_empty((B, T, N_WORK))
        swe = x.new_empty((B, T))
        outflow = x.new_empty((B, T))
        states = x.new_empty((B, T, N_STATES))
        if B > 0 and T > 0:
            _call("forward", x, _ptr(x), _ptr(lat), _ptr(p_atm), float(dt), int(flags), B, T,
                  _ptr(d), _ptr(swe), _ptr(outflow), _ptr(states))
        ctx.dt, ctx.flags = float(dt), int(flags)
        ctx.save_for_backward(x, lat, p_atm, states, d)
        ctx.mark_non_differentiable(d)
        ctx.set_materialize_grads(False)
        return swe, outflow, states, d

    @staticmethod
    @once_differentiable
    def backward(ctx, g_swe, g_out, g_states, _g_d):
        x, lat, p_atm, states, d = ctx.saved_tensors
        B, T, _ = x.shape
        if B == 0 or T == 0 or (g_swe is None and g_out is None and g_states is None):
            return torch.zeros_like(x), None, torch.zeros_like(p_atm), None, None
        g_swe = None if g_swe is None else g_swe.contiguous()
        g_out = None if g_out is None else g_out.contiguous()
        g_states = None if g_states is None else g_states.contiguous()
        gd = torch.empty_like(d)
        gx = torch.empty_like(x)
        gp = x.new_empty((B, T))
        _call("backward", x, _ptr(x), _ptr(lat), _ptr(p_atm), ctx.dt, ctx.flags, B, T,
              _ptr(d), _ptr(states), _ptr(g_swe), _ptr(g_out), _ptr(g_states),
              _ptr(gd), _ptr(gx), _ptr(gp))
        return gx, None, gp.sum(dim=1), None, None


def snow17_fused(x, lat, p_atm, dt, flags=0):
    """Run the fused SNOW-17 loop; returns ``(swe, outflow, states)``.

    x: (B, T, 13) [time, prec, tair, scf, uadj, mbase, mfmax, mfmin, tipm, nmf, plwhc,
    pxtemp1, pxtemp2]; lat, p_atm (atmospheric pressure, mb): (B,). All tensors must
    share one floating dtype (float32/float64) and device."""
    if x.dtype not in (torch.float64, torch.float32):
        raise TypeError(f"fused SNOW-17 supports float32/float64, got {x.dtype}")
    if x.dim() != 3 or x.shape[-1] != N_INPUTS:
        raise ValueError(f"x must have shape (B, T, {N_INPUTS}), got {tuple(x.shape)}")
    if lat.shape != x.shape[:1] or p_atm.shape != x.shape[:1]:
        raise ValueError("lat and p_atm must have shape (B,)")
    swe, outflow, states, _ = _Snow17FusedFn.apply(
        x.contiguous(), lat.to(x.dtype).contiguous(), p_atm.to(x.dtype).contiguous(), dt, flags)
    return swe, outflow, states
