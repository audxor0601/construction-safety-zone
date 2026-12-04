import cv2
import numpy as np


def overlap(big, small):
    x1 = max(big[0], small[0])
    y1 = max(big[1], small[1])
    x2 = min(big[2], small[2])
    y2 = min(big[3], small[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = (small[2] - small[0]) * (small[3] - small[1])
    if area == 0:
        return 0
    return inter / area


def make_zone(w, h):
    return np.array([[w*0.2, h], [w*0.8, h], [w*0.65, h*0.6], [w*0.35, h*0.6]], np.int32)


def in_zone(zone, box):
    foot_x = (box[0] + box[2]) / 2
    foot_y = box[3]
    return cv2.pointPolygonTest(zone, (float(foot_x), float(foot_y)), False) >= 0


def find_warnings(r):
    h, w = r.orig_shape
    zone = make_zone(w, h)
    boxes = r.boxes.xyxy.cpu().numpy()
    classes = r.boxes.cls.cpu().numpy().astype(int)
    confs = r.boxes.conf.cpu().numpy()

    persons = boxes[(classes == 5) & (confs > 0.5)]
    no_helmets = boxes[(classes == 6) & (confs > 0.25)]
    forklifts = boxes[classes == 10]

    warnings = []
    for p in persons:
        driver = False
        for f in forklifts:
            if overlap(f, p) > 0.6:
                driver = True

        no_helmet = False
        for nh in no_helmets:
            if overlap(p, nh) > 0.5:
                no_helmet = True

        danger = in_zone(zone, p) and not driver
        warnings.append([p, danger, no_helmet, driver])
    return warnings


def draw(r):
    img = r.orig_img.copy()
    h, w = img.shape[:2]
    cv2.polylines(img, [make_zone(w, h)], True, (0, 255, 255), 3)

    for p, danger, no_helmet, driver in find_warnings(r):
        x1, y1, x2, y2 = p.astype(int)
        if driver:
            color = (255, 0, 0)
        elif danger:
            color = (0, 0, 255)
        elif no_helmet:
            color = (0, 165, 255)
        else:
            color = (0, 255, 0)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        cv2.circle(img, (int((x1 + x2) / 2), y2), 8, color, -1)

        text = ""
        if driver:
            text = "DRIVER"
        elif danger:
            text = "DANGER"
        if no_helmet:
            text = text + " NO HELMET"
        if text != "":
            cv2.putText(img, text.strip(), (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    return img
