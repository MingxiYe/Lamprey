"""Gated DeltaNet fp32 patches for fp16 training, installed through slime's --custom-megatron-init-path (see
init.py) when PRECISION=fp16 or LAMPREY_GDN_FP32=1. slime calls the hook at the end of its Megatron init, before the
model and the optimizer are built (the GDN layer binds its kernels at construction, so the patch must come first).

Two parts of a Gated DeltaNet layer are numerically fragile in fp16:
  * the two fla kernels (chunk_gated_delta_rule, causal_conv1d) run on fp32 copies of all floating inputs; the conv
    output is cast back to the caller's dtype, the delta rule's output stays fp32;
  * the gated output norm runs in fp32 (gated_norm_fp32): its backward multiplies the gradient by 1 / rms of the delta
    rule's output, which can be tiny, so the gradient reaching fp16 would overflow. The norm output is cast to the
    gate's dtype only at the end.
"""
from __future__ import annotations


def _patch_gdn_fp32() -> None:
    """Wrap the two fla kernels as Megatron's GDN calls them (module globals of gdn.py). Every floating tensor
    argument goes in as fp32; the output is cast back to the caller's dtype (except the delta rule's), the final state
    stays fp32."""
    import torch
    import megatron.core.ssm.gated_delta_net.gdn as gdn

    def up(x):
        return x.float() if isinstance(x, torch.Tensor) and x.is_floating_point() else x

    def wrap(orig, first: str, keep_fp32_out: bool = False):
        def fn(*args, **kw):
            ref = args[0] if args else kw[first]
            out, state = orig(*[up(a) for a in args], **{k: up(v) for k, v in kw.items()})
            return (out if keep_fp32_out else out.to(ref.dtype)), state
        return fn

    gdn.chunk_gated_delta_rule = wrap(gdn.chunk_gated_delta_rule, "q", keep_fp32_out=True)
    gdn.causal_conv1d = wrap(gdn.causal_conv1d, "x")
    cls = getattr(gdn, "GatedDeltaNet", None)
    if cls is not None and not getattr(cls, "_lamprey_norm_fp32", False):
        cls._apply_gated_norm = gated_norm_fp32
        cls._lamprey_norm_fp32 = True


def gated_norm_fp32(self, x, gate):
    """GatedDeltaNet._apply_gated_norm in fp32 (replaces both Megatron's fused Triton norm, which takes only bf16 /
    fp16 input, and the unfused TE RMSNorm): rmsnorm over the head dim with the out_norm weight (+1 if zero-centred),
    times act_fn(gate), cast to the gate's (the model's) dtype only at the end."""
    import torch
    norm = self.out_norm
    xf = x.float()
    w = norm.weight.float()
    if getattr(norm, "zero_centered_gamma", False):
        w = w + 1
    eps = float(getattr(norm, "eps", None) or self.config.layernorm_epsilon)
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w
    y = y * self.act_fn(gate.float())
    return y.to(gate.dtype)


def init(args) -> None:
    _patch_gdn_fp32()
    print("sft.fp32init: Gated DeltaNet kernels on fp32 inputs, gated output norm in fp32", flush=True)
