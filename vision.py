"""The three vision models of the report (ONNX format). Every photo is resized to 512 x 512 pixels, as in training."""
import cv2
import numpy as np

NAMES = ["crack", "concrete loss", "rebar damage"]
COLORS = [(220, 40, 40), (255, 165, 0), (0, 120, 255)]
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)


def prepare(photo):
    return cv2.resize(photo, (512, 512), interpolation=cv2.INTER_AREA)


def _run(model, x, normalise=True):
    x = x.astype(np.float32) / 255
    x = ((x - MEAN) / STD if normalise else x).transpose(2, 0, 1)[None].astype(np.float32)
    return model.run(None, {model.get_inputs()[0].name: x})[0][0]


def classify(model, small):
    z = _run(model, cv2.resize(small, (224, 224), interpolation=cv2.INTER_AREA))
    e = np.exp(z - z.max())
    return e / e.sum()


def boxes(model, small, limit=.25, overlap=.7):
    """List of (type, score, x0, y0, x1, y1). The positions are shares of the width and height."""
    y = _run(model, small, False).T
    y = y[y[:, 4:].max(1) > limit]
    if not len(y):
        return []
    kind, score = y[:, 4:].argmax(1), y[:, 4:].max(1)
    x0, y0 = y[:, 0] - y[:, 2] / 2, y[:, 1] - y[:, 3] / 2
    moved = np.c_[x0 + 4096 * kind, y0, y[:, 2], y[:, 3]].astype(float).tolist()      # the types are kept apart
    keep = np.array(cv2.dnn.NMSBoxes(moved, score.astype(float).tolist(), limit, overlap)).ravel()
    place = np.clip(np.c_[x0, y0, x0 + y[:, 2], y0 + y[:, 3]] / 512, 0, 1)
    return [(int(kind[i]), float(score[i]), *place[i].tolist()) for i in keep]


def damaged_area(model, small):
    return _run(model, small).argmax(0).astype(np.uint8)


def overlay(photo, mask, a=.55):
    m, o = cv2.resize(mask, photo.shape[1::-1], interpolation=cv2.INTER_NEAREST), photo.copy()
    for c in (1, 2, 3):
        o[m == c] = ((1 - a) * photo[m == c] + a * np.array(COLORS[c - 1])).astype(np.uint8)
    return o


def draw_boxes(photo, found):
    o = photo.copy()
    h, w = o.shape[:2]
    line, size = max(2, round(max(h, w) / 250)), max(h, w) / 750
    thin, labels = max(1, line // 2), []
    for c, score, x0, y0, x1, y1 in found:
        text = f"{NAMES[c]} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thin)
        x, y = max(min(int(x0 * w), w - tw - 6), 0), max(int(y0 * h), th + 8)
        while any(abs(y - b) < th + 8 and x < a + n and a < x + tw + 6 for a, b, n in labels):      # labels must not hide each other
            y += th + 8
        labels.append((x, y, tw + 6))
        cv2.rectangle(o, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), COLORS[c], line)
        cv2.rectangle(o, (x, y - th - 8), (x + tw + 6, y), COLORS[c], -1)
        cv2.putText(o, text, (x + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), thin, cv2.LINE_AA)
    return o
