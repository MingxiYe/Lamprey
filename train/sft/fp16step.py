"""fp16 training step fix for slime (slime's --custom-megatron-before-train-step-hook-path
sft.fp16step.before_train_step; train.sh installs it with PRECISION=fp16).

fp16 compute uses a fixed loss scale (--loss-scale): the loss is multiplied by it, and the gradients are divided by it
once per step when they are copied to the fp32 main gradients. With check_for_nan_in_loss_and_grad off (an
overflowing step is skipped, not fatal), slime calls optimizer.prepare_grads() itself (copy to the fp32 main
gradients, unscale, inf check) and then optimizer.step(), whose first act is to call prepare_grads() again: the main
gradients would be divided by the loss scale twice (harmless only at scale 1). Here prepare_grads does its work once
per training step; the call inside step() gets the first call's result.
"""
from __future__ import annotations

import time

_STATE: dict = {"found_inf": None, "installed": False, "calls": 0, "reused": 0, "prepare_s": 0.0}


def _reporting_rank() -> tuple[bool, int]:
    """(True, pipeline stage) on the first rank of each pipeline stage, so the line is printed once per stage."""
    try:
        from megatron.core import parallel_state as ps
        first = (ps.get_tensor_model_parallel_rank() == 0 and ps.get_data_parallel_rank() == 0
                 and ps.get_context_parallel_rank() == 0)
        return first, ps.get_pipeline_model_parallel_rank()
    except Exception:
        return True, 0


def _memory() -> str:
    """CUDA caching allocator over this training step: peak allocated / reserved and the step's alloc retries."""
    try:
        import torch
        st = torch.cuda.memory_stats()
        retries = int(st.get("num_alloc_retries", 0))
        out = (f"peak alloc {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, peak reserved "
               f"{torch.cuda.max_memory_reserved() / 2**30:.1f} GiB, alloc retries {retries - _STATE.get('retries', 0)}")
        _STATE["retries"] = retries
        torch.cuda.reset_peak_memory_stats()
        return out
    except Exception as e:
        return f"n/a ({e!r})"


def install(optimizer) -> None:
    if _STATE["installed"]:
        return
    orig_prepare, orig_step = optimizer.prepare_grads, optimizer.step

    def prepare_grads(*a, **kw):
        if _STATE["found_inf"] is None:
            t0 = time.perf_counter()
            _STATE["found_inf"] = bool(orig_prepare(*a, **kw))
            _STATE["prepare_s"] = time.perf_counter() - t0
            _STATE["calls"] += 1
        else:
            _STATE["reused"] += 1
        return _STATE["found_inf"]

    def step(*a, **kw):
        t0 = time.perf_counter()
        try:
            return orig_step(*a, **kw)
        finally:
            report, stage = _reporting_rank()
            if report:
                print(f"sft.fp16step: prepare_grads {_STATE['prepare_s']:.2f} s, step "
                      f"{time.perf_counter() - t0:.2f} s; stage {stage}: {_memory()}", flush=True)

    optimizer.prepare_grads = prepare_grads
    optimizer.step = step
    _STATE["installed"] = True
    print("sft.fp16step: optimizer.prepare_grads runs once per training step", flush=True)


def before_train_step(args, rollout_id, step_id, model, optimizer, opt_param_scheduler):
    install(optimizer)            # outermost wrapper, so the call inside step() resolves to it
    _STATE["found_inf"] = None    # a new step: the next prepare_grads does the work (also after a skipped step)
