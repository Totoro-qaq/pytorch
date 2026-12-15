"""Compare CPU SDPA in fresh stock-wheel processes with default and N1 OpenBLAS."""
import ctypes
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def openblas_info(torch):
    # Query the wheel's loaded library, not a second copy from NumPy or the OS.
    libdir = Path(torch.__file__).resolve().parent / "lib"
    loaded = Path("/proc/self/maps").read_text()
    paths = [p for p in libdir.glob("libopenblas*.so*") if str(p.resolve()) in loaded]
    if not paths:
        raise RuntimeError("PyTorch's bundled OpenBLAS is not mapped")
    lib = ctypes.CDLL(str(paths[0]), mode=os.RTLD_NOLOAD)
    lib.openblas_get_config.restype = ctypes.c_char_p
    lib.openblas_get_corename.restype = ctypes.c_char_p
    return {
        "library": paths[0].name,
        "target": (lib.openblas_get_corename() or b"unknown").decode(),
        "config": (lib.openblas_get_config() or b"unknown").decode(),
    }


def measure(path):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention as sdpa

    if torch.__version__ != "2.14.0+cpu" or torch.version.cuda is not None:
        raise RuntimeError(f"Unexpected wheel {torch.__version__}")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(532)
    q = torch.randn(1, 512, 4, 256, dtype=torch.bfloat16).transpose(1, 2)
    k = torch.randn(1, 512, 1, 256, dtype=torch.bfloat16).transpose(1, 2)
    v = torch.randn_like(k)
    mask = torch.ones(512, 512, dtype=torch.bool).tril()
    kwargs = dict(attn_mask=mask, enable_gqa=True)

    def bf16():
        return sdpa(q, k, v, **kwargs)

    def fp32_casts():
        return sdpa(q.float(), k.float(), v.float(), **kwargs).bfloat16()

    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        y = bf16()
        z = fp32_casts()
        info = openblas_info(torch)
        samples = {"bf16": [], "fp32_casts": []}
        for i in range(6):
            for op in ((bf16, fp32_casts) if i % 2 == 0 else (fp32_casts, bf16)):
                start = time.perf_counter_ns()
                op()
                samples[op.__name__].append((time.perf_counter_ns() - start) / 1e6)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        ref = sdpa(q.double(), k.double(), v.double(), **kwargs)
        for value in (y, z):
            torch.testing.assert_close(value.double(), ref, atol=5e-3, rtol=1e-2)
    torch.save((q, k, v, y, z), path)
    print(json.dumps({
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "openblas": info,
        "requested": os.getenv("OPENBLAS_CORETYPE", "auto"),
        "median_ms": {k: statistics.median(v) for k, v in samples.items()},
        "samples_ms": samples,
        "relative_l2": {
            name: ((val.double() - ref).norm() / ref.norm()).item()
            for name, val in (("bf16", y), ("fp32_casts", z))
        },
    }))


def run():
    if platform.machine() != "aarch64" or len(os.sched_getaffinity(0)) < 4:
        raise RuntimeError("Expected Linux aarch64 with at least four CPUs")
    subprocess.run(["lscpu"], check=True)
    first = Path("/proc/cpuinfo").read_text().split("\n\n", 1)[0]
    cpu = {}
    for line in first.splitlines():
        key, _, value = line.partition(":")
        if key.strip() in ("Features", "CPU implementer", "CPU part", "CPU revision"):
            cpu[key.strip()] = value.strip()
    flags = set(cpu.get("Features", "").split())
    print("First CPU", cpu, flush=True)
    report = {
        "machine": platform.machine(),
        "linux": platform.release(),
        "cpu": cpu,
        "flags": {flag: flag in flags for flag in ("bf16", "sve", "sve2", "svebf16")},
        "arms": {},
    }
    env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               MKL_NUM_THREADS="4", OMP_DYNAMIC="FALSE")
    env.pop("OPENBLAS_CORETYPE", None)
    with tempfile.TemporaryDirectory() as tmp:
        for key in ("default", "force_n1"):
            if key == "force_n1":
                env["OPENBLAS_CORETYPE"] = "NEOVERSEN1"
            raw = subprocess.check_output(
                [sys.executable, __file__, str(Path(tmp) / key)], env=env, text=True
            )
            arm = report["arms"][key] = json.loads(raw.splitlines()[-1])
            print(key, json.dumps(arm), flush=True)
        import torch
        torch.set_num_threads(4)
        a, b = [torch.load(Path(tmp) / k, weights_only=True) for k in report["arms"]]
        if not all(torch.equal(x, y) for x, y in zip(a[:3], b[:3])):
            raise RuntimeError("The two processes did not receive identical Q/K/V")
        report["delta"] = {}
        for i, name in ((3, "bf16"), (4, "fp32_casts")):
            diff = (a[i].float() - b[i].float()).abs()
            report["delta"][name] = {
                "changed": diff.count_nonzero().item(),
                "elements": diff.numel(),
                "max_abs": diff.max().item(),
            }
    auto, forced = (arm["openblas"]["target"] for arm in report["arms"].values())
    report["distinct_targets"] = auto != forced
    print("SDPA_PROBE_RESULT " + json.dumps(report, separators=(",", ":")))
    if forced.lower() != "neoversen1":
        raise RuntimeError(f"OpenBLAS did not select N1, got {forced}")
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            print("### Stock PyTorch 2.14 CPU wheel on Linux Arm64", file=summary)
            print("512-token masked GQA, 4 threads, 6 calls per median. No PR code.\n", file=summary)
            print("| Requested | OpenBLAS target | BF16 (ms) | FP32 with casts (ms) |", file=summary)
            print("|---|---|---:|---:|", file=summary)
            for arm in report["arms"].values():
                ms = arm["median_ms"]
                print(f"| {arm['requested']} | {arm['openblas']['target']} | "
                      f"{ms['bf16']:.3f} | {ms['fp32_casts']:.3f} |", file=summary)
            if auto == forced:
                print("\nBoth settings selected the same OpenBLAS target.", file=summary)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        measure(sys.argv[1])
