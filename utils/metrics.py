"""
评价指标：复用实验一的 Dice/Precision/Recall/F1，并补上 IoU。
注意：实验一已经验证过——二值分割里 F1 == Dice，这里的计算会再次印证。
"""
import numpy as np


def confusion(label, pred):
    """label/pred 是 0/1 的 numpy 数组。"""
    label = np.asarray(label).astype(bool)
    pred = np.asarray(pred).astype(bool)
    TP = np.sum(label & pred)
    FP = np.sum(~label & pred)
    FN = np.sum(label & ~pred)
    TN = np.sum(~label & ~pred)
    return int(TP), int(FP), int(FN), int(TN)


def compute_metrics(label, pred):
    TP, FP, FN, TN = confusion(label, pred)
    dice = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) else 0.0
    precision = TP / (TP + FP) if (TP + FP) else 0.0
    recall = TP / (TP + FN) if (TP + FN) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    iou = TP / (TP + FP + FN) if (TP + FP + FN) else 0.0
    return dict(dice=dice, precision=precision, recall=recall, f1=f1, iou=iou,
                TP=TP, FP=FP, FN=FN, TN=TN)


class MetricAccumulator:
    """跨 batch 累积像素，算全局指标（比逐图平均更稳）。"""
    def __init__(self):
        self.TP = self.FP = self.FN = self.TN = 0

    def update(self, label, pred):
        tp, fp, fn, tn = confusion(label, pred)
        self.TP += tp; self.FP += fp; self.FN += fn; self.TN += tn

    def result(self):
        TP, FP, FN = self.TP, self.FP, self.FN
        dice = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) else 0.0
        precision = TP / (TP + FP) if (TP + FP) else 0.0
        recall = TP / (TP + FN) if (TP + FN) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        iou = TP / (TP + FP + FN) if (TP + FP + FN) else 0.0
        return dict(dice=dice, precision=precision, recall=recall, f1=f1, iou=iou)
