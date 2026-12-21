"""
统计四组模型的 参数量 / FLOPs(MACs) / 推理时间 / 峰值内存(RSS)。
CPU 环境无 GPU 显存，显存一栏以进程 RSS 峰值代替并注明口径。
FLOPs 用 forward hook 手算 Conv2d/Linear/BatchNorm 的 MACs，不依赖 thop。

用法：
  .venv/Scripts/python.exe crack_seg/scripts/profile_model.py --exps D_on_on A_off_off B_on_off C_off_on
"""
import os
import sys
import json
import time
import argparse
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import load_config
from models.factory import build_model

torch.set_num_threads(4)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "2x2")
CFG_DIR = os.path.join(ROOT, "configs", "2x2")
RESULT_JSON = os.path.join(OUT, "profile_2x2.json")


def rss_mb():
    import ctypes
    import ctypes.wintypes as wt
    try:
        class PMC(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        k32 = ctypes.WinDLL("kernel32")
        h = k32.GetCurrentProcess()
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        ok = k32.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / 1024.0 / 1024.0 if ok else None
    except Exception:
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        return float(line.split()[1]) / 1024.0
        except Exception:
            return None


def count_macs(model, input_size=(1, 3, 128, 128)):
    macs = {"conv": 0, "linear": 0, "bn": 0}

    def hook_conv(m, inp, out):
        # out: [N, C_out, H, W];MACs = N*C_out*H*W*C_in*kh*kw/groups
        n, c_out = out.shape[0], out.shape[1]
        hw = out.shape[2] * out.shape[3]
        kh, kw = m.kernel_size
        macs["conv"] += n * c_out * hw * m.in_channels * kh * kw // m.groups

    def hook_linear(m, inp, out):
        n = inp[0].shape[0]
        macs["linear"] += n * m.in_features * m.out_features

    def hook_bn(m, inp, out):
        macs["bn"] += inp[0].numel()

    handles = []
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            handles.append(mod.register_forward_hook(hook_conv))
        elif isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(hook_linear))
        elif isinstance(mod, nn.BatchNorm2d):
            handles.append(mod.register_forward_hook(hook_bn))
    x = torch.randn(*input_size)
    with torch.no_grad():
        model(x)
    for h in handles:
        h.remove()
    return macs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", required=True)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=10)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    results = {}
    if os.path.exists(RESULT_JSON):
        with open(RESULT_JSON, "r", encoding="utf-8") as f:
            results = json.load(f)

    for exp in args.exps:
        cfg_path = os.path.join(CFG_DIR, f"{exp}.yaml")
        c = load_config(cfg_path)
        model = build_model(c).to("cpu")
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())

        macs = count_macs(model, (1, 3, args.size, args.size))
        total_macs = macs["conv"] + macs["linear"] + macs["bn"]

        x = torch.randn(1, 3, args.size, args.size)
        with torch.no_grad():
            for _ in range(args.warmup):
                model(x)
            t0 = time.perf_counter()
            for _ in range(args.repeat):
                model(x)
            dt = (time.perf_counter() - t0) / args.repeat * 1000.0  # ms/张

        results[exp] = dict(
            n_params=int(n_params),
            macs=int(total_macs),
            gflops=round(total_macs * 2 / 1e9, 4),  # 1 MAC = 2 FLOPs
            infer_ms=round(dt, 3),
            rss_mb=round(rss_mb(), 1) if rss_mb() else None,
            note="CPU; 显存口径以进程 RSS 峰值代替",
        )
        print(f"[完成] {exp:<12} 参数={n_params:,} MACs={total_macs:,} "
              f"GFLOPs={total_macs*2/1e9:.4f} 推理={dt:.2f}ms/张 "
              f"RSS={results[exp]['rss_mb']}MB", flush=True)
        with open(RESULT_JSON, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[存档] {RESULT_JSON}", flush=True)


if __name__ == "__main__":
    main()
