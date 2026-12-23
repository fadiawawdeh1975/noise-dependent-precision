"""Compile the C kernels: python src/build.py

liblowprec.so works on any x86-64 CPU with GCC 12+. libamx.so is only needed for the timings in
experiments/10_timing.py and is only built on a CPU with Intel AMX (bfloat16).
"""
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def cc(source, target, *flags):
    subprocess.run(["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", "-ffp-contract=off", *flags,
                    "-o", str(HERE / target), str(HERE / source), "-lm"], check=True)
    print("built", target, *flags)


def cpu_flags():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("flags"):
                return set(line.split())
    except OSError:
        pass
    return set()


if __name__ == "__main__":
    f = cpu_flags()
    isa = ["-mfma", "-mavx2", "-mf16c"] if {"fma", "avx2", "f16c"} <= f else []
    if "avx512_fp16" in f:
        isa = ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512fp16", "-mfma"]
    cc("lowprec.c", "liblowprec.so", *isa)
    if "amx_bf16" in f:
        cc("amx_gram.c", "libamx.so", "-mamx-tile", "-mamx-bf16", "-mavx512f", "-mavx512bw", "-mavx512bf16")
    else:
        print("no AMX on this CPU: libamx.so skipped (only the timing experiment needs it)")
