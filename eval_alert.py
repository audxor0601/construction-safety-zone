import glob
import os
import numpy as np
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset
from safety import overlap, make_zone, in_zone, find_warnings

data = check_det_dataset("construction-ppe.yaml")
imgs = sorted(glob.glob(data["val"] + "/*"))
model = YOLO("runs/detect/train/weights/best.pt")


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def read_labels(img_path, w, h):
    label_path = img_path.replace("/images/", "/labels/")
    label_path = os.path.splitext(label_path)[0] + ".txt"
    boxes = []
    classes = []
    for line in open(label_path):
        c, x, y, bw, bh = line.split()[:5]
        x = float(x) * w
        y = float(y) * h
        bw = float(bw) * w
        bh = float(bh) * h
        boxes.append([x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2])
        classes.append(int(c))
    return np.array(boxes), np.array(classes)


def count_matched(warnings, answers):
    matched = 0
    used = []
    for p in warnings:
        best = -1
        best_iou = 0.5
        for i in range(len(answers)):
            if i in used:
                continue
            if iou(p, answers[i]) >= best_iou:
                best = i
                best_iou = iou(p, answers[i])
        if best >= 0:
            used.append(best)
            matched += 1
    return matched


danger_hit, danger_answer, danger_warn = 0, 0, 0
helmet_hit, helmet_answer, helmet_warn = 0, 0, 0

for r in model.predict(imgs, stream=True, device="mps", verbose=False):
    h, w = r.orig_shape
    zone = make_zone(w, h)
    boxes, classes = read_labels(r.path, w, h)
    persons = boxes[classes == 5]
    no_helmets = boxes[classes == 6]

    danger_answers = []
    helmet_answers = []
    for p in persons:
        if in_zone(zone, p):
            danger_answers.append(p)
        for nh in no_helmets:
            if overlap(p, nh) > 0.5:
                helmet_answers.append(p)
                break

    danger_warnings = []
    helmet_warnings = []
    for p, danger, no_helmet, driver in find_warnings(r):
        if danger:
            danger_warnings.append(p)
        if no_helmet:
            helmet_warnings.append(p)

    danger_hit += count_matched(danger_warnings, danger_answers)
    danger_answer += len(danger_answers)
    danger_warn += len(danger_warnings)
    helmet_hit += count_matched(helmet_warnings, helmet_answers)
    helmet_answer += len(helmet_answers)
    helmet_warn += len(helmet_warnings)

print("DANGER    정답", danger_answer, "경고", danger_warn,
      "재현율", round(danger_hit / danger_answer, 3), "정밀도", round(danger_hit / danger_warn, 3))
print("NO HELMET 정답", helmet_answer, "경고", helmet_warn,
      "재현율", round(helmet_hit / helmet_answer, 3), "정밀도", round(helmet_hit / helmet_warn, 3))
