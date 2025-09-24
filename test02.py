from __future__ import annotations
import argparse
import csv
import math
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

LM_SPEC = mp_drawing.DrawingSpec(thickness=2, circle_radius=2)
CONN_SPEC = mp_drawing.DrawingSpec(thickness=2)


# ---------------- 參數 ----------------


@dataclass
class Params:
    fall_vdrop: float = 0.40  # per image-height per second
    fall_angle_deg: float = 55.0  # torso angle vs vertical
    fall_aspect: float = 1.20  # bbox width/height
    fall_dwell_s: float = 0.5  # seconds
    candidate_window_s: float = 1  # seconds
    cooldown_s: float = 3.0  # seconds（僅抑制短時間重複觸發，不再用於自動解除 FALLEN）
    min_vis: float = 0.3
    recover_dwell_s: float = 0.7  # 恢復直立需持續多久才解除 FALLEN


# ---------------- 跌倒狀態機 ----------------


class FallDetector:
    def __init__(self, img_h: int, params: Params):
        self.h = img_h
        self.params = params
        self.prev_t: Optional[float] = None
        self.prev_center_y: Optional[float] = None
        self.vel_y: float = 0.0  # px/sec
        self.center_hist = deque(maxlen=15)

        # 狀態機
        self.state = "IDLE"  # IDLE -> CANDIDATE -> FALLEN
        self.candidate_t0: Optional[float] = None
        self.last_fall_time: float = -1e9
        self.recover_t0: Optional[float] = None  # 站回直立的計時起點

    def update(
        self, t: float, center_y_px: float, horizontal_ok: bool
    ) -> Tuple[str, Dict[str, float]]:
        # 速度估計
        if self.prev_t is not None:
            dt = max(1e-3, t - self.prev_t)
            self.vel_y = (center_y_px - (self.prev_center_y or center_y_px)) / dt
        self.prev_t = t
        self.prev_center_y = center_y_px
        self.center_hist.append(center_y_px)

        # 狀態轉移
        now = t
        state_info: Dict[str, float] = {}
        cooldown_ok = (now - self.last_fall_time) >= self.params.cooldown_s

        # 垂直下降速度（影像高度比例/秒）
        vdrop_ratio = (self.vel_y / self.h) if self.h > 0 else 0.0
        fast_drop = vdrop_ratio > self.params.fall_vdrop

        state_info.update(
            {
                "vel_y_px_s": self.vel_y,
                "vdrop_ratio": vdrop_ratio,
                "fast_drop": float(fast_drop),
            }
        )

        if self.state == "IDLE":
            if cooldown_ok and fast_drop:
                self.state = "CANDIDATE"
                self.candidate_t0 = now
                self.recover_t0 = None

        elif self.state == "CANDIDATE":
            elapsed = now - (self.candidate_t0 or now)
            state_info["candidate_elapsed"] = elapsed

            if not cooldown_ok:
                self.state = "IDLE"
                self.candidate_t0 = None
                self.recover_t0 = None
            else:
                if horizontal_ok and elapsed >= self.params.fall_dwell_s:
                    self.state = "FALLEN"
                    self.last_fall_time = now
                    self.recover_t0 = None
                elif elapsed > self.params.candidate_window_s:
                    self.state = "IDLE"
                    self.candidate_t0 = None
                    self.recover_t0 = None

        elif self.state == "FALLEN":
            # 姿勢驅動解除（不再用 cooldown 自動解除）
            if horizontal_ok:
                # 仍水平 → 維持 FALLEN
                self.recover_t0 = None
            else:
                # 疑似站起來 → 計時累積
                if self.recover_t0 is None:
                    self.recover_t0 = now
                recover_elapsed = now - self.recover_t0
                state_info["recover_elapsed"] = recover_elapsed
                if recover_elapsed >= self.params.recover_dwell_s:
                    self.state = "IDLE"
                    self.candidate_t0 = None
                    self.recover_t0 = None

        return self.state, state_info


# ---------------- 工具函式 ----------------


def _to_px(lm, w: int, h: int) -> Tuple[float, float, float]:
    return float(lm.x * w), float(lm.y * h), float(getattr(lm, "visibility", 0.0))


def _valid(p: Tuple[float, float, float], min_vis: float) -> bool:
    return p[2] >= min_vis


def _center(
    a: Tuple[float, float, float], b: Tuple[float, float, float]
) -> Tuple[float, float]:
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def _torso_angle_deg(
    shoulder_c: Tuple[float, float], hip_c: Tuple[float, float]
) -> float:
    dx = shoulder_c[0] - hip_c[0]
    dy = shoulder_c[1] - hip_c[1]
    # 與垂直方向夾角：0=垂直，90=水平
    angle = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))
    return float(angle)


def _bbox_from_landmarks(
    lms_px: List[Tuple[float, float]],
) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in lms_px]
    ys = [p[1] for p in lms_px]
    return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))


def _float_ok(x: Optional[float]) -> bool:
    return (x is not None) and (not math.isnan(x)) and (x > 0)


def estimate_input_fps(
    cap: cv2.VideoCapture, src: str, max_probe_frames: int = 120
) -> float:
    """
    盡可能回傳輸入來源的真實 FPS：
    1) 先讀 CAP_PROP_FPS
    2) 若無效且為「檔案」，以 grab() + CAP_PROP_POS_MSEC 估算平均幀間隔
    3) 最後回退 30.0
    """
    # 1) 直接讀 metadata
    fps = cap.get(cv2.CAP_PROP_FPS)
    if _float_ok(fps):
        return float(fps)

    # 2) 若是影片檔，嘗試以時間戳估算
    if not src.isdigit():
        times: List[float] = []
        # 保留當前位置
        cur_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
        # 從頭開始較準
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        for _ in range(max_probe_frames):
            ok = cap.grab()
            if not ok:
                break
            t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if _float_ok(t_ms):
                times.append(t_ms)
        # 復位
        cap.set(cv2.CAP_PROP_POS_FRAMES, cur_pos)

        if len(times) >= 2:
            dt_ms = (times[-1] - times[0]) / max(1, (len(times) - 1))
            dt_s = dt_ms / 1000.0
            if _float_ok(dt_s):
                est = 1.0 / dt_s
                return float(est)

    # 3) 回退
    return 30.0


def open_capture(src: str) -> cv2.VideoCapture:
    if src.isdigit():
        cap = cv2.VideoCapture(int(src))
    else:
        if not os.path.exists(src):
            raise FileNotFoundError(f"找不到輸入檔案：{src}")
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError("無法開啟輸入來源，請確認裝置/路徑/權限。")
    return cap


def init_writer(
    w: int, h: int, fps: float, out_path: Optional[str]
) -> Optional[cv2.VideoWriter]:
    if not out_path:
        return None
    if not _float_ok(fps):
        fps = 30.0
    fourcc = cv2.VideoWriter_fourcc(
        *("mp4v" if out_path.lower().endswith(".mp4") else "XVID")
    )
    writer = cv2.VideoWriter(out_path, fourcc, float(fps), (int(w), int(h)))
    if not writer.isOpened():
        raise RuntimeError("無法建立輸出影片，請確認路徑/副檔名。")
    return writer


# ---------------- CLI ----------------


def build_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MediaPipe Pose 33 跌倒辨識（啟發式）— 修正輸出 FPS 與姿勢驅動解除",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--input", type=str, default="test.MOV", help="攝影機索引（如 0）或影片路徑"
    )
    p.add_argument(
        "--output", type=str, default="output.mp4", help="輸出標註影片（.mp4/.avi）"
    )
    p.add_argument("--mirror", action="store_true", help="鏡像顯示（自拍視角）")
    p.add_argument("--no-draw", action="store_true", help="不畫圖，只偵測事件")
    p.add_argument("--show-debug", action="store_true", help="疊加偵測指標與狀態")

    p.add_argument(
        "--fall-vdrop", type=float, default=0.10, help="垂直下降門檻（影像高度比例/秒）"
    )
    p.add_argument(
        "--fall-angle", type=float, default=55.0, help="水平姿勢門檻（度，軀幹對垂直）"
    )
    p.add_argument(
        "--fall-aspect", type=float, default=1.00, help="水平姿勢門檻（bbox 寬/高）"
    )
    p.add_argument(
        "--fall-dwell", type=float, default=0.3, help="水平姿勢需持續時間（秒）"
    )
    p.add_argument(
        "--candidate-window",
        type=float,
        default=1,
        help="從快速下降起計的驗證窗口（秒）",
    )
    # 已移除 --cooldown

    p.add_argument("--min-vis", type=float, default=0.5, help="關鍵點最低可見度")
    p.add_argument(
        "--events-csv",
        type=str,
        default=None,
        help="輸出事件 CSV 檔（時間、指標、狀態）",
    )

    p.add_argument(
        "--model-complexity",
        type=int,
        default=1,
        choices=[0, 1, 2],
        help="Pose 模型複雜度",
    )
    p.add_argument("--min-detection", type=float, default=0.5, help="初始偵測信心")
    p.add_argument("--min-tracking", type=float, default=0.5, help="追蹤信心")
    p.add_argument(
        "--static-image-mode", action="store_true", help="逐幀偵測模式（較慢）"
    )
    return p.parse_args()


# ---------------- 主程式 ----------------


def main():
    args = build_args()

    cap = open_capture(args.input)

    # 先估算輸入 FPS，避免錯誤的 30fps 導致輸出變慢/變快
    input_fps = estimate_input_fps(cap, args.input)

    # 讀第一幀獲得尺寸
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("讀不到任何影格。")
    if args.mirror:
        frame = cv2.flip(frame, 1)
    H, W = frame.shape[:2]

    # 初始化 writer（用輸入的真實 FPS）
    writer = init_writer(W, H, input_fps, args.output)

    params = Params(
        fall_vdrop=args.fall_vdrop,
        fall_angle_deg=args.fall_angle,
        fall_aspect=args.fall_aspect,
        fall_dwell_s=args.fall_dwell,
        candidate_window_s=args.candidate_window,
        min_vis=args.min_vis,
        # cooldown_s 與 recover_dwell_s 使用 dataclass 預設
    )

    detector = FallDetector(img_h=H, params=params)

    # 事件 CSV
    csv_fh = None
    csv_writer = None
    if args.events_csv:
        csv_fh = open(args.events_csv, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_fh)
        csv_writer.writerow(
            [
                "timestamp",
                "frame",
                "state",
                "vel_y_px_s",
                "vdrop_ratio",
                "torso_angle_deg",
                "bbox_aspect",
            ]
        )

    pose = mp_pose.Pose(
        static_image_mode=args.static_image_mode,
        model_complexity=args.model_complexity,
        enable_segmentation=False,
        smooth_landmarks=True,
        min_detection_confidence=args.min_detection,
        min_tracking_confidence=args.min_tracking,
    )

    frame_idx = 0

    try:
        while True:
            # 已有第一幀 frame，其他幀才讀
            if frame_idx > 0:
                ok, frame = cap.read()
                if not ok:
                    break
                if args.mirror:
                    frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = pose.process(rgb)
            rgb.flags.writeable = True

            annotated = frame.copy()

            # ---- 計算姿勢指標 ----
            torso_angle = None
            bbox_aspect = None
            center_y_px = None
            horizontal_ok = False

            if results.pose_landmarks is not None:
                lms = results.pose_landmarks.landmark
                idx = mp_pose.PoseLandmark

                pts_req = {
                    "l_shoulder": lms[idx.LEFT_SHOULDER.value],
                    "r_shoulder": lms[idx.RIGHT_SHOULDER.value],
                    "l_hip": lms[idx.LEFT_HIP.value],
                    "r_hip": lms[idx.RIGHT_HIP.value],
                    "nose": lms[idx.NOSE.value],
                    "l_ankle": lms[idx.LEFT_ANKLE.value],
                    "r_ankle": lms[idx.RIGHT_ANKLE.value],
                }
                pts_px: Dict[str, Tuple[float, float, float]] = {
                    k: _to_px(v, W, H) for k, v in pts_req.items()
                }

                # 可見度過濾
                if all(
                    _valid(p, params.min_vis)
                    for p in [
                        pts_px["l_shoulder"],
                        pts_px["r_shoulder"],
                        pts_px["l_hip"],
                        pts_px["r_hip"],
                    ]
                ):
                    shoulder_c = _center(pts_px["l_shoulder"], pts_px["r_shoulder"])
                    hip_c = _center(pts_px["l_hip"], pts_px["r_hip"])
                    torso_angle = _torso_angle_deg(shoulder_c, hip_c)
                    center_y_px = (shoulder_c[1] + hip_c[1]) / 2.0

                    # bbox 以主要上/下身點估算（含鼻與腳踝，如可見）
                    lm_list_xy: List[Tuple[float, float]] = [
                        (shoulder_c[0], shoulder_c[1]),
                        (hip_c[0], hip_c[1]),
                    ]
                    for key in ("nose", "l_ankle", "r_ankle"):
                        if _valid(pts_px[key], params.min_vis):
                            lm_list_xy.append((pts_px[key][0], pts_px[key][1]))
                    if len(lm_list_xy) >= 2:
                        x1, y1, x2, y2 = _bbox_from_landmarks(lm_list_xy)
                        w_box = max(1.0, x2 - x1)
                        h_box = max(1.0, y2 - y1)
                        bbox_aspect = w_box / h_box

                    # 水平姿勢條件
                    if torso_angle is not None and bbox_aspect is not None:
                        horizontal_ok = (torso_angle >= params.fall_angle_deg) or (
                            bbox_aspect >= params.fall_aspect
                        )

            # ---- 狀態更新 ----
            now_t = time.time()
            if center_y_px is None:
                state = detector.state
                state_info = {}
            else:
                state, state_info = detector.update(now_t, center_y_px, horizontal_ok)

            # ---- 視覺化 ----
            if not args.no_draw:
                if results.pose_landmarks is not None:
                    mp_drawing.draw_landmarks(
                        annotated,
                        results.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=LM_SPEC,
                        connection_drawing_spec=CONN_SPEC,
                    )

                if args.show_debug:
                    y0 = 30
                    dy = 28

                    def put(txt: str):
                        nonlocal y0
                        cv2.putText(
                            annotated,
                            txt,
                            (10, y0),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 255),
                            2,
                        )
                        y0 += dy

                    put(f"STATE: {state}")
                    if torso_angle is not None:
                        put(f"torso_angle: {torso_angle:5.1f} deg")
                    if bbox_aspect is not None:
                        put(f"bbox_aspect: {bbox_aspect:4.2f}")
                    if "vel_y_px_s" in state_info:
                        put(
                            f"vel_y: {state_info['vel_y_px_s']:7.1f} px/s  (ratio {state_info['vdrop_ratio']:.3f})"
                        )
                    if "recover_elapsed" in state_info:
                        put(f"recover_elapsed: {state_info['recover_elapsed']:.2f}s")

                if state == "FALLEN":
                    overlay = annotated.copy()
                    cv2.rectangle(overlay, (0, 0), (W, H), (0, 0, 255), -1)
                    annotated = cv2.addWeighted(overlay, 0.20, annotated, 0.80, 0)
                    cv2.putText(
                        annotated,
                        "FALL DETECTED",
                        (40, 80),
                        cv2.FONT_HERSHEY_DUPLEX,
                        2.0,
                        (0, 0, 255),
                        3,
                    )

            # ---- 事件紀錄 ----
            if (
                csv_writer is not None
                and torso_angle is not None
                and bbox_aspect is not None
            ):
                csv_writer.writerow(
                    [
                        f"{now_t:.3f}",
                        frame_idx,
                        state,
                        f"{state_info.get('vel_y_px_s', float('nan')):.3f}",
                        f"{state_info.get('vdrop_ratio', float('nan')):.3f}",
                        f"{torso_angle:.2f}",
                        f"{bbox_aspect:.3f}",
                    ]
                )

            # ---- 顯示與輸出 ----
            if writer is not None:
                writer.write(annotated)
            if not args.no_draw:
                cv2.imshow("Fall Detection (Pose33)", annotated)
                # waitKey 只為了 GUI 事件，不影響輸出 FPS
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                    break

            frame_idx += 1

    finally:
        pose.close()
        cap.release()
        if writer is not None:
            writer.release()
        if csv_fh is not None:
            csv_fh.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
