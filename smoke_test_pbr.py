"""Smoke test: verify the PBR synthesizer device-selection fix produces zero ValueError.

Covers the exact production failure:
    ValueError("Expected a torch.device with a specified index or an integer, but got: cuda")

1. Proves _pick_device now returns an *indexed* CUDA device (torch.device("cuda", current_device()))
   by simulating the CUDA-selected branch without requiring a physical GPU.
2. Runs a real tiny end-to-end synthesize() through _detect_mode/_negotiate_amp/_setup to
   confirm the code path is intact and raises no device error.
"""

import sys
import torch


def main() -> int:
    failures = []

    def check(name, cond, detail=""):
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {name}  {detail}")
        if not cond:
            failures.append(name)

    from noosura.architecture.spectral_pbr_4k_synthesizer import (
        SpectralPBR4KSynthesizer,
        SpectralPBRConfig,
        _pick_device,
    )

    # --- 1. Simulate the CUDA-selected branch (no GPU needed) -------------------------------
    orig_avail = torch.cuda.is_available
    orig_cur = torch.cuda.current_device
    try:
        torch.cuda.is_available = lambda: True
        torch.cuda.current_device = lambda: 0

        dev = _pick_device(None)
        check(
            "_pick_device(None) returns indexed CUDA device",
            dev.type == "cuda" and dev.index is not None,
            repr(dev),
        )

        dev2 = _pick_device("cuda")
        check(
            "_pick_device('cuda') returns indexed CUDA device",
            dev2.type == "cuda" and dev2.index is not None,
            repr(dev2),
        )

        # Two-argument form with an integer index must round-trip untouched.
        dev3 = _pick_device("cuda:1")
        check(
            "_pick_device('cuda:1') preserves explicit index",
            dev3.type == "cuda" and dev3.index == 1,
            repr(dev3),
        )
    finally:
        torch.cuda.is_available = orig_avail
        torch.cuda.current_device = orig_cur

    # --- 2. Real tiny synthesize on the available device (CPU on this box) -------------------
    try:
        cfg = SpectralPBRConfig.tiny_local(resolution=256, tile_size=128)
        synth = SpectralPBR4KSynthesizer(cfg)
        out = synth.synthesize(seed=0)
        check(
            "tiny synthesize() produced expected maps",
            {"Albedo", "Normal", "Roughness", "Metallic", "AO", "Spectral_LUT"} <= set(out.maps),
            sorted(out.maps),
        )
        synth.release()
    except ValueError as exc:
        check("tiny synthesize() raised no device ValueError", False, repr(exc))
    except Exception as exc:  # noqa: BLE001
        check("tiny synthesize() raised no unexpected exception", False, repr(exc))

    print()
    print("RESULT:", "ALL PASS" if not failures else f"FAILURES: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
