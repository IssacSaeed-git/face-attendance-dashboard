"""Live video with OpenCV only: one background thread owns the camera.

The thread reads frames with cv2.VideoCapture, recognizes the faces in them, draws the
boxes, marks attendance and keeps the newest JPEG. The Streamlit page just asks for
that JPEG, so the page can refresh as often as it likes without touching the camera.
"""

from __future__ import annotations

__version__ = "2026-12-07.7"   # app.py checks this, so mismatched files are caught

import http.server
import os
import socket
import threading
import time

import cv2
import numpy as np

import face_engine as fe

PROCESS_EVERY = 2        # recognize one frame out of two
UNKNOWN_COOLDOWN = 2.5   # seconds between updates of the "new person" crops
MAX_UNKNOWNS = 3         # how many unnamed faces the side panel can hold at once
UNKNOWN_MATCH = 42.0     # two crops closer than this (0-130 scale) are the same face
UNKNOWN_MIN_HITS = 8     # frames a face must stay before it earns a card (about 1 second)
UNKNOWN_FORGET = 60.0    # seconds a dismissed face is ignored for
UNKNOWN_PENDING = 12     # faces being watched before they earn a card
MARK_RETRY_SECONDS = 60  # retry a failed attendance write after a minute
JPEG_QUALITY = 75
TARGET_FPS = 24          # the capture loop never runs faster than this
OPEN_TIMEOUT = 6.0       # seconds to wait for the first frame before giving up

# Camera backends. Windows often needs DirectShow for a USB or built-in camera;
# the default backend sometimes opens the device and then never delivers a frame.
BACKENDS = {
    "auto": "Auto",
    "dshow": "DirectShow",
    "msmf": "Media Foundation",
    "any": "Default",
}


def _backend_order(choice: str) -> list[tuple[str, int]]:
    """Which OpenCV backends to try, in order, for the chosen setting."""
    dshow = getattr(cv2, "CAP_DSHOW", None)
    msmf = getattr(cv2, "CAP_MSMF", None)
    order = []
    if choice == "dshow" and dshow is not None:
        order = [("DirectShow", dshow)]
    elif choice == "msmf" and msmf is not None:
        order = [("Media Foundation", msmf)]
    elif choice == "any":
        order = [("Default", cv2.CAP_ANY)]
    else:                                   # auto
        if os.name == "nt":
            if dshow is not None:
                order.append(("DirectShow", dshow))
            if msmf is not None:
                order.append(("Media Foundation", msmf))
        order.append(("Default", cv2.CAP_ANY))
    return order


class CameraWorker:
    """Holds the camera in a background thread and keeps the newest annotated frame."""

    def __init__(self, source=0, width: int = 640, height: int = 480,
                 backend: str = "auto") -> None:
        self.source = source
        self.width = width
        self.height = height
        self.backend = backend
        self.backend_used = ""
        self._lock = threading.RLock()
        self._thread = None
        self._capture = None
        self._running = False
        self.model = None
        self.names = []
        self.threshold = fe.DEFAULT_THRESHOLD
        self.auto_mark = True
        self.recent = {}
        self.unknowns = []                       # every unknown face waiting for a name
        self._unknown_sigs = {}                  # card id -> face signature
        self._unknown_pending = []               # faces seen too briefly for a card yet
        self._dismissed = []                     # (signature, when) of skipped faces
        self._unknown_seq = 0
        self.frames = 0
        self.last_seen = 0.0
        self.fps = 0.0
        self.error = ""
        self._jpeg = None
        self._boxes = []
        self._labels = []
        self._marked = {}
        self._last_unknown = 0.0

    # ---------------------------------------------------------------- controls
    @property
    def running(self):
        return self._running

    def start(self):
        """Open the camera and start the thread. Returns False when it cannot open."""
        with self._lock:
            if self._running:
                return True
            capture, used, tried = None, "", []
            for name, api in _backend_order(self.backend):
                tried.append(name)
                candidate = cv2.VideoCapture(self.source, api)
                if candidate.isOpened():
                    capture, used = candidate, name
                    break
                candidate.release()
            if capture is None:
                self.error = (
                    "Could not open camera {}. Tried {}. Check that it is connected, that "
                    "no other program is using it (Zoom, Teams, the Windows Camera app), "
                    "that Settings > Privacy > Camera allows desktop apps, and try another "
                    "camera number or another backend in the sidebar.".format(
                        self.source, ", ".join(tried) or "the default backend"))
                return False
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._capture = capture
            self.backend_used = used
            self.error = ""
            self._running = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            threading.Thread(target=self._watchdog, args=(capture,), daemon=True).start()
            return True

    def _watchdog(self, capture):
        """Say so plainly when a camera opens but never delivers a picture.

        A blocked capture.read() can hang for minutes on Windows, so this runs in its
        own thread instead of inside the capture loop.
        """
        deadline = time.time() + OPEN_TIMEOUT
        while time.time() < deadline:
            time.sleep(0.5)
            with self._lock:
                if not self._running or self.frames > 0:
                    return
        with self._lock:
            if not self._running or self.frames > 0:
                return
            self.error = (
                "Camera {} opened with {} but sent no picture for {:.0f} seconds. "
                "Another program is probably holding the camera (Zoom, Teams, the Windows "
                "Camera app), or this backend does not work with it. Try another backend in "
                "the sidebar, or switch Camera source to Browser camera and let the page use "
                "the camera instead.".format(self.source, self.backend_used or "the default backend",
                                             OPEN_TIMEOUT))
            self._running = False

    def stop(self):
        with self._lock:
            self._running = False
            thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
        with self._lock:
            self._thread = None
            if self._capture is not None:
                self._capture.release()
                self._capture = None

    # ---------------------------------------------------------------- from the UI
    def update_model(self, model, names, threshold, auto_mark=True):
        with self._lock:
            self.model = model
            self.names = list(names)
            self.threshold = float(threshold)
            self.auto_mark = bool(auto_mark)

    def snapshot(self):
        with self._lock:
            return {
                "jpeg": self._jpeg,
                "recent": dict(self.recent),
                "unknowns": [{k: v for k, v in u.items() if k != "sig"}
                             for u in self.unknowns],
                "frames": self.frames,
                "last_seen": self.last_seen,
                "fps": self.fps,
                "error": self.error,
                "running": self._running,
                "backend": self.backend_used,
            }

    def latest_jpeg(self):
        with self._lock:
            return self._jpeg

    def take_unknown(self, uid=None):
        """Remove one unknown face (or all of them) once it has been named."""
        with self._lock:
            if uid is None:
                self.unknowns.clear()
                self._unknown_sigs.clear()
                return
            self.unknowns = [u for u in self.unknowns if u["id"] != uid]
            self._unknown_sigs.pop(uid, None)

    def dismiss_unknown(self, uid=None):
        """Not this person: drop the card and ignore that face for a minute."""
        with self._lock:
            if uid is None:
                self.unknowns.clear()
                self._unknown_sigs.clear()
                return
            signature = self._unknown_sigs.pop(uid, None)
            if signature is not None:
                self._dismissed.append((signature, time.time()))
            self.unknowns = [u for u in self.unknowns if u["id"] != uid]

    def _same_face(self, first, second) -> bool:
        if first is None or second is None:
            return False
        return fe.signature_distance(first, second) < UNKNOWN_MATCH

    def _track_unknown(self, signature, shot, dist, now):
        """One card per distinct unknown face. Called with the lock held."""
        self._dismissed = [d for d in self._dismissed if now - d[1] < UNKNOWN_FORGET]
        for old_signature, _when in self._dismissed:
            if self._same_face(signature, old_signature):
                return
        for entry in self.unknowns:                 # already has a card: update in place
            if self._same_face(signature, self._unknown_sigs.get(entry["id"])):
                entry["dist"] = dist
                entry["at"] = now
                entry["png"] = shot
                entry["hits"] = entry.get("hits", 1) + 1
                self._last_unknown = now
                return
        for pending in self._unknown_pending:       # still on probation: count the sighting
            if self._same_face(signature, pending["sig"]):
                pending["hits"] += 1
                pending["png"] = shot
                pending["dist"] = dist
                pending["at"] = now
                if pending["hits"] >= UNKNOWN_MIN_HITS:
                    self._promote_unknown(pending, now)
                return
        self._unknown_pending.append({"sig": signature, "png": shot, "dist": dist,
                                      "at": now, "hits": 1})
        if len(self._unknown_pending) > UNKNOWN_PENDING:
            self._unknown_pending.pop(0)

    def _promote_unknown(self, pending, now):
        """A face that stayed long enough becomes one card, and duplicates collapse."""
        self._unknown_pending = [p for p in self._unknown_pending if p is not pending]
        for entry in list(self.unknowns):
            if self._same_face(pending["sig"], self._unknown_sigs.get(entry["id"])):
                entry["dist"] = pending["dist"]
                entry["at"] = now
                entry["png"] = pending["png"]
                self._last_unknown = now
                return
        while len(self.unknowns) >= MAX_UNKNOWNS:
            old = self.unknowns.pop(0)
            self._unknown_sigs.pop(old["id"], None)
        self._unknown_seq += 1
        uid = self._unknown_seq
        self.unknowns.append({"id": uid, "png": pending["png"], "dist": pending["dist"],
                              "at": now, "hits": pending["hits"]})
        self._unknown_sigs[uid] = pending["sig"]
        self._last_unknown = now

    def clear_recent(self):
        with self._lock:
            self.recent.clear()
            self._marked.clear()

    # ---------------------------------------------------------------- the thread
    def _grab(self):
        """Return (ok, frame) for one capture step."""
        with self._lock:
            capture = self._capture
        if capture is None:
            return False, None
        return capture.read()

    def _after_miss(self):
        """Called when a read fails. Return True to retry immediately."""
        if isinstance(self.source, str):          # a video file: start it again
            with self._lock:
                capture = self._capture
            if capture is not None:
                capture.release()
                capture = cv2.VideoCapture(self.source)
                with self._lock:
                    self._capture = capture
            time.sleep(0.05)
            return True
        time.sleep(0.02)
        return False

    def _loop(self):
        frame_interval = 1.0 / TARGET_FPS
        last_stamp = time.time()
        while True:
            with self._lock:
                if not self._running:
                    break
                model, names = self.model, list(self.names)
                threshold, auto_mark = self.threshold, self.auto_mark
            started = time.time()
            ok, frame = self._grab()
            if not ok or frame is None:
                if self._after_miss():
                    continue
                continue
            try:
                self._process_frame(frame, model, names, threshold, auto_mark, started, last_stamp)
            except Exception as exc:          # never let the thread die silently
                with self._lock:
                    self.error = ("Face detection stopped: {}: {}".format(
                        type(exc).__name__, exc))
                    self.frames = 0               # makes the page show the red error box
                    self._running = False
                break
            now = time.time()
            spent = now - last_stamp
            if spent > 0:
                with self._lock:
                    rate = min(1.0 / spent, TARGET_FPS * 1.5)
                    self.fps = rate if not self.fps else 0.8 * self.fps + 0.2 * rate
            last_stamp = now
            rest = frame_interval - (now - started)
            if rest > 0:
                time.sleep(rest)

    def _process_frame(self, frame, model, names, threshold, auto_mark, started, last_stamp):
        """Detect, recognize, draw and store one frame. Shared by both camera sources."""
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))

        with self._lock:
            self.frames += 1
            count = self.frames

        if count % PROCESS_EVERY == 1 or not self._boxes:
            boxes, faces = fe.prepare(frame)
            results = [fe.predict(model, names, face, threshold) for face in faces]
            with self._lock:
                self._boxes = boxes
                self._labels = [name if name else "new" for name, _ in results]
            if boxes:
                self.last_seen = time.time()
            self._register(boxes, faces, results, auto_mark)

        annotated = fe.annotate(frame, self._boxes, self._labels)
        good, buffer = cv2.imencode(".jpg", annotated,
                                    [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if good:
            with self._lock:
                self._jpeg = buffer.tobytes()

    def _register(self, boxes, faces, results, auto_mark):
        """Mark known faces present and keep the latest unknown face."""
        now = time.time()
        for _box, face, (name, dist) in zip(boxes, faces, results):
            if name:
                with self._lock:
                    entry = self.recent.setdefault(
                        name, {"first": now, "last": now, "dist": dist, "count": 0})
                    entry["last"] = now
                    entry["dist"] = dist
                    entry["count"] += 1
                    last_try = self._marked.get(name, 0)
                if auto_mark and now - last_try > MARK_RETRY_SECONDS:
                    fe.mark_attendance(name, dist, "live camera")
                    with self._lock:
                        self._marked[name] = now
            else:
                face_bgr = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
                good, buffer = cv2.imencode(".png", face_bgr)
                if not good:
                    continue
                shot = buffer.tobytes()
                try:
                    signature = fe.face_signature(face)
                except Exception:
                    signature = None
                with self._lock:
                    self._track_unknown(signature, shot, float(dist), now)


class BrowserWorker(CameraWorker):
    """Runs on frames pushed from the browser's own camera.

    Some Windows setups open the camera with OpenCV and then never deliver a picture.
    For those, the page itself can ask the browser for the camera (getUserMedia), draw
    each frame into a JPEG and post it to /push on the local server. This worker then
    recognizes those frames exactly like camera frames, so the rest of the dashboard
    does not change at all.
    """

    def __init__(self) -> None:
        super().__init__(source="browser")
        self._pushed = None
        self._pushed_at = 0.0
        self._last_used = 0.0

    def start(self):
        with self._lock:
            if self._running:
                return True
            self.error = ""
            self.backend_used = "Browser camera"
            self._running = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            return True

    def push(self, data: bytes) -> None:
        """A JPEG frame sent by the page."""
        if not data:
            return
        with self._lock:
            self._pushed = data
            self._pushed_at = time.time()

    def _grab(self):
        with self._lock:
            data, at = self._pushed, self._pushed_at
        if not data or at <= self._last_used:
            time.sleep(0.02)
            return False, None
        self._last_used = at
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return False, None
        return True, frame

    def _after_miss(self):
        time.sleep(0.02)
        return False


class StreamServer:
    """Serves the newest frame as an MJPEG stream on 127.0.0.1.

    The page shows this stream inside an <img>, so the browser draws real video at the
    camera's own speed instead of waiting for Streamlit to redraw an image. Everything
    stays on the local machine: the server listens on the loopback address only.
    """

    def __init__(self, worker: CameraWorker) -> None:
        self.worker = worker
        self.port = None
        self._httpd = None
        self._thread = None

    def start(self):
        if self._httpd is not None:
            return self.port
        worker = self.worker

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _cors(self):
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

            def do_OPTIONS(self):
                self.send_response(204)
                self._cors()
                self.end_headers()

            def do_POST(self):
                if not self.path.startswith("/push"):
                    self.send_response(404)
                    self.end_headers()
                    return
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = 0
                body = self.rfile.read(length) if length else b""
                if hasattr(worker, "push"):
                    worker.push(body)
                self.send_response(204)
                self._cors()
                self.end_headers()

            def do_GET(self):
                if not self.path.startswith("/stream"):
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Content-Type",
                                 "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        jpeg = worker.latest_jpeg()
                        if jpeg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                            self.wfile.write(b"Content-Length: " + str(len(jpeg)).encode())
                            self.wfile.write(b"\r\n\r\n" + jpeg + b"\r\n")
                        time.sleep(1.0 / 20.0)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self._httpd.daemon_threads = True
        self.port = port
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return port

    def stop(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd = None
