# app.py
# -*- coding: utf-8 -*-
"""
Flask 多監視器 + MJPEG 串流（Monitor1） + Telegram；
畫面為「辨識視圖」：疊上 MediaPipe 姿態點與骨架、標示狀態。
在 FALLEN 狀態時：影像加紅色半透明覆蓋與警報文字。
"""
import os
import cv2
import time
import json
import queue
import math
import threading
from dataclasses import dataclass
from typing import Tuple, Dict, Optional, List

import numpy as np
import requests
from flask import Flask, Response, jsonify, render_template
from dotenv import load_dotenv

# 匯入使用者狀態機
try:
    from test02 import Params, FallDetector
except Exception as e:
    raise ImportError("請將使用者的 test02.py 放在專案根目錄，以便匯入 Params / FallDetector") from e

# MediaPipe
import mediapipe as mp
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# ---------- 環境 ----------
load_dotenv()
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID", "").strip()
VIDEO_SRC = os.getenv("VIDEO_SRC", "0").strip()
MIRROR    = os.getenv("MIRROR", "true").strip().lower() in ("1", "true", "yes", "y")
ROOM_NAME = os.getenv("ROOM_NAME", "room1").strip()

# ---------- Flask ----------
app = Flask(__name__)
event_q: "queue.Queue[dict]" = queue.Queue(maxsize=1000)

_latest_jpeg: Optional[bytes] = None
_latest_lock = threading.Lock()

def log_event(kind: str, msg: str, extra: Optional[dict] = None):
    payload = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "kind": kind,
        "msg": msg,
    }
    if extra:
        payload.update(extra)
    try:
        event_q.put(payload, timeout=1)
    except queue.Full:
        try:
            _ = event_q.get_nowait()
            event_q.put_nowait(payload)
        except queue.Empty:
            pass

def send_telegram(text: str):
    if not BOT_TOKEN or not CHAT_ID:
        return False, "Telegram BOT_TOKEN/CHAT_ID 未設定"
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    try:
        resp = requests.post(url, data={"chat_id": CHAT_ID, "text": text}, timeout=10)
        if resp.ok:
            return True, "sent"
        else:
            return False, f"HTTP {resp.status_code}: {resp.text[:120]}"
    except Exception as e:
        return False, f"exception: {e!r}"

# ---------- 偵測 Worker ----------
@dataclass
class RuntimeParams:
    fall_vdrop: float = 0.10
    fall_angle_deg: float = 55.0
    fall_aspect: float = 1.00
    fall_dwell_s: float = 0.30
    candidate_window_s: float = 1.0
    min_vis: float = 0.50
    model_complexity: int = 1
    min_detection: float = 0.5
    min_tracking: float = 0.5

def _to_px(lm, w: int, h: int) -> Tuple[float, float, float]:
    return float(lm.x * w), float(lm.y * h), float(getattr(lm, "visibility", 0.0))

def _valid(p: Tuple[float, float, float], min_vis: float) -> bool:
    return p[2] >= min_vis

def _center(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float]:
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)

def _torso_angle_deg(shoulder_c: Tuple[float, float], hip_c: Tuple[float, float]) -> float:
    dx = shoulder_c[0] - hip_c[0]
    dy = shoulder_c[1] - hip_c[1]
    return float(math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6)))

class DetectorWorker:
    def __init__(self, video_src: str, mirror: bool, rtp: RuntimeParams):
        self.video_src = video_src
        self.mirror = mirror
        self.rtp = rtp
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def _open_capture(self, src: str) -> cv2.VideoCapture:
        if src.isdigit():
            return cv2.VideoCapture(int(src))
        return cv2.VideoCapture(src)

    def _run(self):
        global _latest_jpeg
        log_event("system", f"偵測啟動：VIDEO_SRC={self.video_src} MIRROR={self.mirror} ROOM={ROOM_NAME}")
        cap = self._open_capture(self.video_src)
        if not cap.isOpened():
            log_event("error", f"無法開啟影像來源：{self.video_src}")
            return

        ok, frame = cap.read()
        if not ok:
            log_event("error", "讀不到任何影格")
            cap.release()
            return
        if self.mirror:
            frame = cv2.flip(frame, 1)
        H, W = frame.shape[:2]

        p = Params(
            fall_vdrop=self.rtp.fall_vdrop,
            fall_angle_deg=self.rtp.fall_angle_deg,
            fall_aspect=self.rtp.fall_aspect,
            fall_dwell_s=self.rtp.fall_dwell_s,
            candidate_window_s=self.rtp.candidate_window_s,
            min_vis=self.rtp.min_vis,
        )
        fsm = FallDetector(img_h=H, params=p)

        pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=self.rtp.model_complexity,
            enable_segmentation=False,
            smooth_landmarks=True,
            min_detection_confidence=self.rtp.min_detection,
            min_tracking_confidence=self.rtp.min_tracking,
        )

        prev_state = fsm.state
        last_notify_t = 0.0
        notify_cooldown_s = 5.0

        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                if self.mirror:
                    frame = cv2.flip(frame, 1)

                # 作為展示的影像
                disp = frame.copy()

                # ---- 姿態推理 ----
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                res = pose.process(rgb)
                rgb.flags.writeable = True

                torso_angle = None
                bbox_aspect = None
                center_y_px = None
                horizontal_ok = False

                if res.pose_landmarks is not None:
                    # 疊上骨架（辨識視圖）
                    mp_drawing.draw_landmarks(
                        disp,
                        res.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style()
                    )
                    lms = res.pose_landmarks.landmark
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
                    H_i, W_i = frame.shape[0], frame.shape[1]
                    pts_px = {k: _to_px(v, W_i, H_i) for k, v in pts_req.items()}

                    min_vis = p.min_vis
                    if all(_valid(pts_px[k], min_vis) for k in ("l_shoulder", "r_shoulder", "l_hip", "r_hip")):
                        shoulder_c = _center(pts_px["l_shoulder"], pts_px["r_shoulder"])
                        hip_c = _center(pts_px["l_hip"], pts_px["r_hip"])
                        torso_angle = _torso_angle_deg(shoulder_c, hip_c)
                        center_y_px = (shoulder_c[1] + hip_c[1]) / 2.0

                        pts_xy: List[Tuple[float, float]] = [(shoulder_c[0], shoulder_c[1]), (hip_c[0], hip_c[1])]
                        for k in ("nose", "l_ankle", "r_ankle"):
                            if _valid(pts_px[k], min_vis):
                                pts_xy.append((pts_px[k][0], pts_px[k][1]))
                        if len(pts_xy) >= 2:
                            xs = [x for x, _ in pts_xy]
                            ys = [y for _, y in pts_xy]
                            w_box = max(1.0, max(xs) - min(xs))
                            h_box = max(1.0, max(ys) - min(ys))
                            bbox_aspect = w_box / h_box

                        if (torso_angle is not None) and (bbox_aspect is not None):
                            horizontal_ok = (torso_angle >= p.fall_angle_deg) or (bbox_aspect >= p.fall_aspect)

                        # 畫 bbox（辨識視圖常見元素）
                        x1, x2 = int(min(xs)), int(max(xs))
                        y1, y2 = int(min(ys)), int(max(ys))
                        cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 255, 255), 2)

                now_t = time.time()
                if center_y_px is not None:
                    state, info = fsm.update(now_t, float(center_y_px), bool(horizontal_ok))
                else:
                    state = fsm.state

                # ---- 疊上狀態文字 ----
                color = (0, 255, 0) if state != "FALLEN" else (0, 0, 255)
                cv2.putText(disp, f"{ROOM_NAME} | {state}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                # FALLEN 視覺警示：紅色半透明覆蓋 + 大字
                if state == "FALLEN":
                    overlay = disp.copy()
                    cv2.rectangle(overlay, (0,0), (disp.shape[1], disp.shape[0]), (0,0,255), -1)
                    alpha = 0.25
                    cv2.addWeighted(overlay, alpha, disp, 1 - alpha, 0, disp)
                    cv2.putText(disp, "FALL DOWN!", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0,0,255), 5)

                # ---- 輸出 MJPEG 影格 ----
                ok_jpg, buf = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                if ok_jpg:
                    with _latest_lock:
                        _latest_jpeg = bytes(buf)

                # ---- 首次轉入 FALLEN → Telegram ----
                if prev_state != "FALLEN" and fsm.state == "FALLEN":
                    prev_state = "FALLEN"
                    text = (f"⚠️ 跌倒警報 | {ROOM_NAME}\n"
                            f"{ROOM_NAME} 有人摔倒\n"
                            f"時間：{time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                            f"來源：{self.video_src}")
                    ok, resp = send_telegram(text)
                    log_event("alert", f"FALLEN 觸發；Telegram 傳送：{'OK' if ok else 'FAIL'}", {"detail": resp, "room": ROOM_NAME})
                elif fsm.state != "FALLEN":
                    prev_state = fsm.state

            log_event("system", "偵測結束")
        finally:
            try:
                pose.close()
            except Exception:
                pass
            cap.release()

worker: Optional[DetectorWorker] = None

# ---------- 路由 ----------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/events")
def sse_events():
    def gen():
        yield f"data: {json.dumps({'ts': time.strftime('%Y-%m-%d %H:%M:%S'), 'kind':'system', 'msg':'SSE 連線建立'})}\n\n"
        while True:
            item = event_q.get()
            yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
    headers = {"Content-Type":"text/event-stream","Cache-Control":"no-cache","Connection":"keep-alive","X-Accel-Buffering":"no"}
    return Response(gen(), headers=headers)

@app.route("/status")
def status():
    return jsonify({
        "running": bool(worker and worker.running),
        "telegram_ready": bool(BOT_TOKEN and CHAT_ID),
        "video_src": VIDEO_SRC,
        "room_name": ROOM_NAME,
    })

@app.route("/stream")
def stream():
    boundary = "frame"
    def gen():
        import numpy as np, cv2, time
        while True:
            with _latest_lock:
                frame = _latest_jpeg
            if frame is None:
                img = np.zeros((360, 640, 3), dtype=np.uint8)
                cv2.putText(img, "Waiting for frames...", (30, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
                ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                data = bytes(buf) if ok else None
            else:
                data = frame
            if data is not None:
                yield (f"--{boundary}\r\n"
                       "Content-Type: image/jpeg\r\n"
                       f"Content-Length: {len(data)}\r\n\r\n").encode("utf-8") + data + b"\r\n"
            time.sleep(0.05)
    headers = {"Content-Type": f"multipart/x-mixed-replace; boundary={boundary}"}
    return Response(gen(), headers=headers)

@app.route("/start", methods=["POST"])
def start():
    global worker
    if worker and worker.running:
        return jsonify({"ok": True, "msg": "偵測已在執行"})
    if not (BOT_TOKEN and CHAT_ID):
        log_event("warn", "未設定 TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID；將無法推送通知")
    rtp = RuntimeParams()
    worker = DetectorWorker(VIDEO_SRC, MIRROR, rtp)
    worker.start()
    return jsonify({"ok": True, "msg": "偵測啟動"})

@app.route("/stop", methods=["POST"])
def stop():
    global worker, _latest_jpeg
    if worker and worker.running:
        worker.stop()
        with _latest_lock:
            _latest_jpeg = None
        log_event("system", "收到停止指令")
        return jsonify({"ok": True, "msg": "已停止"})
    return jsonify({"ok": True, "msg": "偵測原本就未執行"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
