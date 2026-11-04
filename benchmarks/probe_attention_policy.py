"""CUDA correctness and actual launch-policy checks before a serving repeat.

Requires bench_attention_warps.py beside this file in the Colab bundle.
"""

import argparse
import hashlib
import json
from pathlib import Path
import traceback

import torch
import bench_attention_warps as base


JOBS = [
    ("prefill128", [(128, 0)], 16, 2),
    ("prefill512", [(512, 0)], 16, 2),
    ("prefill964", [(964, 0)], 16, 2),
    ("prefill2001", [(2001, 0)], 16, 2),
    ("prefill_page32", [(964, 0)], 32, 2),
    ("short_prefill_fallback", [(64, 0)], 16, 4),
    ("decode_2d_fallback", [(1, 127)], 16, 4),
    ("multi_sequence_fallback", [(128, 0), (128, 0)], 16, 4),
]


def launch_metadata(fn, kwargs):
    namespace = fn.__globals__
    real = namespace["kernel_unified_attention"]
    observed = {}

    class Observer:
        def __getitem__(self, grid):
            actual = real[grid]

            def launch(*args, **meta):
                kernel = actual(*args, **meta)
                observed.update(num_warps=kernel.metadata.num_warps,
                                block_m=meta["BLOCK_M"], block_q=meta["BLOCK_Q"],
                                grid=list(grid))
                return kernel

            return launch

    namespace["kernel_unified_attention"] = Observer()
    try:
        fn(**kwargs)
        torch.cuda.synchronize()
    finally:
        namespace["kernel_unified_attention"] = real
    return observed


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = dict(status="RUNNING", cases=[])
    try:
        source = Path(base.original.__file__)
        actual_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual_hash != args.expected_sha256:
            raise RuntimeError("Preflight imported a different source snapshot")
        if torch.cuda.get_device_capability() != (7, 5):
            raise RuntimeError("This repeat targets SM75")
        report.update(source_sha256=actual_hash, gpu=torch.cuda.get_device_name(0))
        torch.backends.cuda.matmul.allow_tf32 = False
        for index, (name, spec, block, expected) in enumerate(JOBS):
            base.BLOCK = block
            kwargs, reference = base.fixture(spec, 20261101 + index)
            checks = base.validate(base.original.unified_attention, kwargs, reference)
            launch = launch_metadata(base.original.unified_attention, kwargs)
            base.errors(kwargs, reference)
            if launch["num_warps"] != expected:
                raise AssertionError(f"{name}: expected {expected} warps, got {launch}")
            report["cases"].append(dict(name=name, spec=spec, page_size=block,
                                        expected_warps=expected, launch=launch, correctness=checks))
            print(f"preflight {name}: actual_warps={launch['num_warps']} "
                  f"scaled_error={checks['max_scaled_error']:.4f} PASS", flush=True)
            del kwargs, reference
        report["status"] = "PASS"
    except BaseException:
        report["status"] = "FAIL"
        report["error"] = traceback.format_exc()
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
