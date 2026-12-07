"""--custom-megatron-init-path sft.init.init: installs the compact loss patches (compact_loss.install) and, for fp16
runs or when LAMPREY_GDN_FP32=1, the Gated DeltaNet fp32 patches (fp32init.init). slime takes one init path."""
import os


def init(args) -> None:
    from . import compact_loss
    compact_loss.install()
    if os.environ.get("PRECISION") == "fp16" or os.environ.get("LAMPREY_GDN_FP32") == "1":
        from . import fp32init
        fp32init.init(args)
