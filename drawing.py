import cv2

COLORS = {
    "helmet": (0, 200, 0),      # 绿色
    "no_helmet": (0, 0, 255),   # 红色
}


def draw_detections(image_bgr, detections):
    out = image_bgr.copy()
    for d in detections:
        x1, y1, x2, y2 = [int(v) for v in d.bbox]
        color = COLORS.get(d.label, (255, 255, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        text = f"{d.label} {d.score:.2f}"
        cv2.putText(
            out, text, (x1, max(12, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
        )
    return out
