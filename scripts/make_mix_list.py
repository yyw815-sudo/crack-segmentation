"""
混合训练列表生成器 —— DeepCrack 训练集 + 外部数据（CrackTree/CFD）混采。

原则（对应报告"数据集扩充候选"）：
  1. DeepCrack 测试集（test.txt）绝不动 —— 所有已发表结果仍可比；
  2. 外部数据只进训练集；
  3. 混采而不是全替换，防域差把主测试集表现拉垮。

产出：crack_seg/data/train_ext.txt

用法：
  python scripts/make_mix_list.py                          # DeepCrack全量 + CrackTree全量 + CFD全量
  python scripts/make_mix_list.py --cracktree 100 --cfd 60 # 限定外部样本数
"""
import os
import random

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # crack_seg/
DATA = os.path.join(BASE, "data")

DEEPCRACK_TRAIN = "E:/code/实训/DeepCrack/train.txt"
EXT = {
    "cracktree": os.path.join(DATA, "cracktree_ext", "list.txt"),
    "cfd": os.path.join(DATA, "cfd_ext", "list.txt"),
}
OUT = os.path.join(DATA, "train_ext.txt")


def read_lines(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cracktree", type=int, default=0, help="外部样本数上限，0=全量")
    ap.add_argument("--cfd", type=int, default=0, help="外部样本数上限，0=全量")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    deep = read_lines(DEEPCRACK_TRAIN)
    print(f"DeepCrack 训练集: {len(deep)}")

    all_lines = list(deep)
    limits = {"cracktree": args.cracktree, "cfd": args.cfd}
    for name, path in EXT.items():
        lines = read_lines(path)
        cap = limits[name]
        if cap and len(lines) > cap:
            lines = rng.sample(lines, cap)
        # 校验外部样本路径都存在
        valid = [ln for ln in lines if all(os.path.exists(p) for p in ln.split())]
        print(f"{name}: {len(lines)} 条（有效 {len(valid)}）")
        all_lines.extend(valid)

    rng.shuffle(all_lines)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(all_lines) + "\n")
    print(f"混合训练列表: {OUT}（共 {len(all_lines)} 条）")


if __name__ == "__main__":
    main()
