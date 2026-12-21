"""
外部数据集转换工具 —— 把开源数据集转成项目统一格式（image + 二值 mask PNG + 列表文件）。

支持：
  cfd        CFD/CrackForest（.seg 标注：header + 'data' + 每行 'y x1 v x2'）
  cracktree  CrackTree200（GT PNG 直接是二值掩码，to be used after download）

产出目录结构：
  crack_seg/data/<name>_ext/img/xxx.jpg
  crack_seg/data/<name>_ext/lab/xxx.png   （255=裂缝, 0=背景）
  crack_seg/data/<name>_ext/list.txt      （每行：图路径 标签路径）

用法：
  python scripts/convert_external.py cfd
  python scripts/convert_external.py cracktree --src <解压目录>
"""
import os
import sys
import argparse
import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # crack_seg/
EXT = os.path.join(BASE, "data")


def convert_cfd():
    src = os.path.join(EXT, "external", "CrackForest-dataset")
    img_dir = os.path.join(src, "image")
    seg_dir = os.path.join(src, "seg")
    out_root = os.path.join(EXT, "cfd_ext")
    out_img = os.path.join(out_root, "img")
    out_lab = os.path.join(out_root, "lab")
    os.makedirs(out_img, exist_ok=True)
    os.makedirs(out_lab, exist_ok=True)

    def parse_seg(path, W, H):
        mask = np.zeros((H, W), np.uint8)
        with open(path, "r", errors="ignore") as f:
            lines = f.read().splitlines()
        try:
            di = lines.index("data") + 1
        except ValueError:
            return None
        for ln in lines[di:]:
            p = ln.split()
            if len(p) < 4:
                continue
            try:
                v, y, x1, x2 = int(p[0]), int(p[1]), int(p[2]), int(p[3])
            except ValueError:
                continue
            if 0 <= y < H:
                seg = mask[y, max(0, min(x1, x2)):max(x1, x2) + 1]
                if v == 1:
                    seg[:] = 255
        return mask

    lines_out = []
    n_ok, n_skip = 0, 0
    for name in sorted(os.listdir(seg_dir)):
        if not name.endswith(".seg"):
            continue
        stem = name[:-4]
        img_path = os.path.join(img_dir, stem + ".jpg")
        if not os.path.exists(img_path):
            n_skip += 1
            continue
        im = Image.open(img_path)
        W, H = im.size
        mask = parse_seg(os.path.join(seg_dir, name), W, H)
        if mask is None or mask.sum() == 0:
            n_skip += 1
            continue
        im.save(os.path.join(out_img, stem + ".jpg"), quality=95)
        Image.fromarray(mask).save(os.path.join(out_lab, stem + ".png"))
        lines_out.append(f"{os.path.join(out_img, stem + '.jpg')} {os.path.join(out_lab, stem + '.png')}")
        n_ok += 1

    list_path = os.path.join(out_root, "list.txt")
    with open(list_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines_out) + "\n")
    print(f"[CFD] 有效样本 {n_ok}（跳过 {n_skip}），列表: {list_path}")


def convert_cracktree(src_dir):
    """CrackTree200：GT PNG 本身就是二值掩码（白=裂纹）。src_dir 下应有 image/ 与 groundTruth/。"""
    src_dir = os.path.abspath(src_dir)
    # 兼容常见目录名
    cand_img = [d for d in ["image", "images"] if os.path.isdir(os.path.join(src_dir, d))]
    cand_gt = [d for d in ["groundTruth", "groundtruth", "gt", "masks"] if os.path.isdir(os.path.join(src_dir, d))]
    if not cand_img or not cand_gt:
        raise RuntimeError(f"在 {src_dir} 下找不到 image/ 与 groundTruth/ 目录，实际内容: {os.listdir(src_dir)}")
    img_dir = os.path.join(src_dir, cand_img[0])
    gt_dir = os.path.join(src_dir, cand_gt[0])

    out_root = os.path.join(EXT, "cracktree_ext")
    out_img = os.path.join(out_root, "img")
    out_lab = os.path.join(out_root, "lab")
    os.makedirs(out_img, exist_ok=True)
    os.makedirs(out_lab, exist_ok=True)

    lines_out = []
    n_ok, n_skip = 0, 0
    for name in sorted(os.listdir(img_dir)):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in (".jpg", ".png", ".bmp"):
            continue
        # 找对应 GT（常见后缀 .png / 同名）
        gt_path = None
        for g in (stem + ".png", stem + ".jpg", stem + "_label.png", stem + "_gt.png"):
            p = os.path.join(gt_dir, g)
            if os.path.exists(p):
                gt_path = p
                break
        if gt_path is None:
            n_skip += 1
            continue
        im = Image.open(os.path.join(img_dir, name)).convert("RGB")
        m = Image.open(gt_path).convert("L")
        if im.size != m.size:
            n_skip += 1
            continue
        mask = (np.array(m) > 127).astype(np.uint8) * 255
        if mask.sum() == 0:
            n_skip += 1
            continue
        im.save(os.path.join(out_img, stem + ".jpg"), quality=95)
        Image.fromarray(mask).save(os.path.join(out_lab, stem + ".png"))
        lines_out.append(f"{os.path.join(out_img, stem + '.jpg')} {os.path.join(out_lab, stem + '.png')}")
        n_ok += 1

    list_path = os.path.join(out_root, "list.txt")
    with open(list_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines_out) + "\n")
    print(f"[CrackTree] 有效样本 {n_ok}（跳过 {n_skip}），列表: {list_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["cfd", "cracktree"])
    ap.add_argument("--src", type=str, default=None, help="cracktree 解压目录")
    args = ap.parse_args()
    if args.dataset == "cfd":
        convert_cfd()
    else:
        if not args.src:
            raise SystemExit("cracktree 需要 --src 指定解压目录")
        convert_cracktree(args.src)


if __name__ == "__main__":
    main()
