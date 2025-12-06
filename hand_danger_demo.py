import cv2
import numpy as np
import time
import math


def clamp(val, vmin, vmax):
    return max(vmin, min(vmax, val))


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Cannot open camera. Check if another app is using it.")
        return

    prev_time = time.time()

    rect_x1 = rect_y1 = rect_x2 = rect_y2 = None

    MIN_HAND_AREA = 2500
    SAFE_DIST = 220
    WARN_DIST = 140

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Error: Failed to grab frame from camera.")
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        if rect_x1 is None:
            box_w, box_h = 220, 220
            rect_x1 = int(w * 0.6)
            rect_y1 = int(h * 0.55)
            rect_x2 = rect_x1 + box_w
            rect_y2 = rect_y1 + box_h

        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)

        lower = np.array([0, 133, 77], dtype=np.uint8)
        upper = np.array([255, 173, 127], dtype=np.uint8)

        mask = cv2.inRange(ycrcb, lower, upper)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        hand_center = None
        distance = None
        best_area = 0
        best_cnt = None

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_HAND_AREA:
                continue

            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue

            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            if rect_x1 <= cx <= rect_x2 and rect_y1 <= cy <= rect_y2:
                continue

            if area > best_area:
                best_area = area
                best_cnt = cnt
                hand_center = (cx, cy)

        if best_cnt is not None and hand_center is not None:
            cv2.drawContours(frame, [best_cnt], -1, (255, 0, 0), 2)
            cx, cy = hand_center
            cv2.circle(frame, hand_center, 8, (255, 0, 255), -1)
            cv2.putText(frame, "HAND", (cx + 10, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 0, 255), 2, cv2.LINE_AA)

        state = "NO HAND"
        box_color = (200, 200, 200)

        if hand_center is not None:
            cx, cy = hand_center

            closest_x = clamp(cx, rect_x1, rect_x2)
            closest_y = clamp(cy, rect_y1, rect_y2)

            dx = cx - closest_x
            dy = cy - closest_y
            distance = math.hypot(dx, dy)

            if distance > SAFE_DIST:
                state = "SAFE"
                box_color = (0, 255, 0)
            elif WARN_DIST < distance <= SAFE_DIST:
                state = "WARNING"
                box_color = (0, 255, 255)
            else:
                state = "DANGER"
                box_color = (0, 0, 255)

            cv2.line(frame, (cx, cy),
                     (int(closest_x), int(closest_y)),
                     (255, 255, 255), 1)

        cv2.rectangle(frame, (rect_x1, rect_y1), (rect_x2, rect_y2),
                      box_color, 3)

        cv2.putText(frame, f"STATE: {state}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    box_color, 2, cv2.LINE_AA)

        if distance is not None:
            cv2.putText(frame, f"dist: {int(distance)} px", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)

        if state == "DANGER":
            cv2.putText(frame, "DANGER DANGER",
                        (40, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0,
                        (0, 0, 255), 5, cv2.LINE_AA)

        if state == "NO HAND":
            cv2.putText(frame, "NO HAND DETECTED",
                        (20, h - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255), 2, cv2.LINE_AA)

        legend_y = h - 100
        cv2.circle(frame, (40, legend_y), 10, (0, 255, 0), -1)
        cv2.putText(frame, "SAFE", (60, legend_y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)

        cv2.circle(frame, (40, legend_y + 30), 10, (0, 255, 255), -1)
        cv2.putText(frame, "WARNING", (60, legend_y + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)

        cv2.circle(frame, (40, legend_y + 60), 10, (0, 0, 255), -1)
        cv2.putText(frame, "DANGER", (60, legend_y + 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)

        current_time = time.time()
        fps = 1.0 / (current_time - prev_time)
        prev_time = current_time

        cv2.putText(frame, f"FPS: {fps:.1f}",
                    (w - 150, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Hand Safety Demo", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
