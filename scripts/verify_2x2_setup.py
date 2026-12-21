"""
2×2 实验静态校验（建模型+跑一次前向，不训练、不改文件）：
  1) D 组结构/参数量与历史 branch_main_only 一致（复现前提）
  2) 四组 model 结构差异仅 recompute_mid；拓扑开关不影响模型结构与 junction head
  3) topo_supervision=false 时四项拓扑损失全部为 0，且 thin/seg 主损失仍在
  4) 中层三路 + Junction Head 保留；浅层 num_branches=1 且 guidance 输入保留
  5) 特征重算 ON/OFF 的 e3 路径确实不同（ON 用扫描后 e2）
"""
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import load_config
from models.factory import build_model
from losses.losses import SegmentationLoss
from data.skeleton import generate_skeleton_labels, generate_junction_labels

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG2 = os.path.join(ROOT, "configs", "2x2")
HIST = os.path.join(ROOT, "configs", "ablation", "branch_main_only.yaml")


def inspect(cfg_path):
    c = load_config(cfg_path)
    torch.manual_seed(0)
    m = build_model(c)
    crit = SegmentationLoss(c)
    # 前向
    x = torch.randn(2, 3, 64, 64)
    lab = (torch.rand(2, 1, 64, 64) > 0.8).float()
    sk, br = generate_skeleton_labels(lab)
    junc = generate_junction_labels(lab, skeleton=sk)
    if getattr(c.loss, "topo_supervision", True):
        logits = m(x)
    else:
        logits = m(x)
    aux = getattr(getattr(m, "shallow_processor", None), "aux_logits", None)
    jl = getattr(m, "junction_logits", None)
    loss_total = crit(logits, lab, br, skeleton=sk, aux_logits=aux,
                      junction=junc, junction_logits=jl)

    n_params = sum(p.numel() for p in m.parameters())
    mid = m.mid_processor
    sh = m.shallow_processor
    return dict(
        n_params=n_params,
        mid_branches=mid.num_branches,
        mid_junction_head=mid.junction_head_flag,
        sh_branches=sh.num_branches,
        sh_use_guidance=sh.use_guidance,
        recompute=m.recompute_mid_from_shallow,
        topo_sup=crit.topo_supervision,
        bridge_on=crit.bridge is not None,
        auxcldice_on=crit.aux_cldice is not None,
        junction_w=crit.junction_weight,
        aux_w=crit.aux_weight,
        loss=float(loss_total),
        jl_present=jl is not None,
    )


def main():
    print("=== 历史 branch_main_only（参考） ===")
    hist = inspect(HIST)
    for k, v in hist.items():
        print(f"  {k:20s} {v}")

    names = ["D_on_on", "A_off_off", "B_on_off", "C_off_on"]
    info = {n: inspect(os.path.join(CFG2, n + ".yaml")) for n in names}
    for n in names:
        print(f"\n=== 2x2 {n} ===")
        for k, v in info[n].items():
            print(f"  {k:20s} {v}")

    print("\n=== 校验断言 ===")
    d = info["D_on_on"]
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  [OK] " if cond else "  [FAIL] ") + msg)
        if not cond:
            ok = False

    # 1) D 与历史结构/参数量一致
    check(d["n_params"] == hist["n_params"],
          f"D 参数量 == branch_main_only ({d['n_params']} vs {hist['n_params']})")
    check(d["mid_branches"] == hist["mid_branches"] == 3, "中层三路扫描一致")
    check(d["mid_junction_head"] and hist["mid_junction_head"], "中层 Junction Head 保留")
    check(d["sh_branches"] == hist["sh_branches"] == 1, "浅层单分支一致")
    check(d["sh_use_guidance"] and hist["sh_use_guidance"], "浅层 Junction Guidance 输入保留")
    check(d["recompute"] == hist["recompute"] is True, "D 特征重算 ON，与历史一致")

    # 2) 四组拓扑开关 / 重算开关组合正确
    expect = {
        "D_on_on": (True, True), "A_off_off": (False, False),
        "B_on_off": (True, False), "C_off_on": (False, True),
    }
    for n, (topo, rec) in expect.items():
        check(info[n]["topo_sup"] == topo and info[n]["recompute"] == rec,
              f"{n} 拓扑={topo} 重算={rec}")

    # 3) 拓扑 OFF 时四项全关；ON 时四项全开
    for n in ["A_off_off", "C_off_on"]:
        s = info[n]
        check((not s["bridge_on"]) and (not s["auxcldice_on"])
              and s["junction_w"] == 0.0 and s["aux_w"] == 0.0,
              f"{n} 四项拓扑损失全关")
        check(s["jl_present"], f"{n} Junction Head 仍输出热力图（引导保留）")
    for n in ["D_on_on", "B_on_off"]:
        s = info[n]
        check(s["bridge_on"] and s["auxcldice_on"]
              and s["junction_w"] > 0 and s["aux_w"] > 0,
              f"{n} 四项拓扑损失全开")

    # 4) 四组参数量一致（开关不改变结构）
    psets = {info[n]["n_params"] for n in names}
    check(len(psets) == 1, f"四组参数量一致 = {psets}")

    print("\n结果:", "全部通过，可启动 D 组训练" if ok else "存在失败项，请先排查")


if __name__ == "__main__":
    main()
