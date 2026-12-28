"""Face detection + recognition, dataset storage and attendance records.

Method: Haar Cascade for face detection + LBPH for recognition.
Everything here is UI-free, so it can be tested from a plain script.
"""

from __future__ import annotations

__version__ = "2026-12-08.5"   # app.py checks this, so mismatched files are caught

import csv
import datetime as dt
import glob
import importlib
import json
import os
import re
import sys
import threading
import zipfile

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
ATTENDANCE_DIR = os.path.join(BASE_DIR, "attendance")
ATTENDANCE_CSV = os.path.join(ATTENDANCE_DIR, "attendance.csv")
ATTENDANCE_XLSX = os.path.join(ATTENDANCE_DIR, "attendance.xlsx")   # names only, no photos

FACE_SIZE = (200, 200)      # every face is cropped and resized to 200x200
DISTANCE_SCALE = 100.0      # chi-square -> the 0-130 scale the threshold uses
MARGIN = 0.10               # small margin around the detected face box
DEFAULT_THRESHOLD = 65.0    # below this distance = known, above = new person
AUGMENT = True              # add shifted / rescaled / re-lit copies at training time
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
# One list decides the CSV columns, the Excel columns and their order.
PERSON_FIELDS = (("student_id", "Student ID"), ("faculty", "Faculty"), ("major", "Major"),
                 ("section", "Section"), ("group", "Group"), ("level", "Level"))
SESSION_FIELDS = ("faculty", "major", "course_code", "lecture_number", "start", "late_after")
EXTRA_COLUMNS = ("Student ID", "Faculty", "Major", "Section", "Group", "Level",
                 "Course Code", "Lecture Number", "Status")
CSV_HEADER = ["Date", "Time", "Name"] + list(EXTRA_COLUMNS) + ["Distance", "Source"]
PEOPLE_META = os.path.join(DATASET_DIR, "people.json")      # per-person details
SESSION_FILE = os.path.join(ATTENDANCE_DIR, "session.json")  # course/session settings

_cascade = None
_csv_lock = threading.RLock()


# ---------------------------------------------------------------- detection
CASCADE_FILES = ("haarcascade_frontalface_default.xml",
                 "haarcascade_frontalface_alt2.xml",
                 "haarcascade_frontalface_alt.xml",
                 "haarcascade_frontalface_alt_tree.xml")
YUNET_FILES = ("face_detection_yunet_2023mar.onnx", "yunet.onnx")
YUNET_SCORE = 0.6           # confidence a box needs before it counts as a face
YUNET_NMS = 0.3
YUNET_MIN_SIDE = 28         # ignore boxes smaller than this, in pixels
_detectors: dict = {}       # (kind, width, height) -> a detector ready for that frame size
_detect_lock = threading.RLock()   # OpenCV's DNN detector is not safe from two threads
_detector_kind = ""
_cascade = None


def _find_attr(name):
    """Look for a name in cv2 and in whichever submodule this build keeps it in."""
    seen, places = {id(cv2)}, [cv2]
    for module_name in ("objdetect", "face", "legacy", "misc", "cv2"):
        module = getattr(cv2, module_name, None)
        if module is None:
            try:
                module = importlib.import_module("cv2." + module_name)
            except Exception:
                module = None
        if module is not None and id(module) not in seen:
            seen.add(id(module))
            places.append(module)
    for module in list(sys.modules.values()):
        modname = getattr(module, "__name__", "") or ""
        if modname.startswith("cv2") and id(module) not in seen:
            seen.add(id(module))
            places.append(module)
    for module in places:
        found = getattr(module, name, None)
        if found is not None:
            return found
    package = os.path.dirname(getattr(cv2, "__file__", "") or "")
    if package and os.path.isdir(package):          # last resort: every cv2 submodule
        for module_name in sorted(os.listdir(package)):
            if not os.path.isdir(os.path.join(package, module_name)):
                continue
            try:
                module = importlib.import_module("cv2." + module_name)
            except Exception:
                continue
            found = getattr(module, name, None)
            if found is not None:
                return found
    return None


def yunet_class():
    """The YuNet detector class, wherever this OpenCV build keeps it."""
    return _find_attr("FaceDetectorYN")


def cascade_class():
    """The old Haar cascade class, wherever this OpenCV build keeps it."""
    return _find_attr("CascadeClassifier")


def cascade_file() -> str:
    """Find a frontal-face cascade XML inside the OpenCV package, if the build has one."""
    roots = []
    data = getattr(cv2, "data", None)
    folder = getattr(data, "haarcascades", None) if data is not None else None
    if folder:
        roots.append(folder)
    package = os.path.dirname(getattr(cv2, "__file__", "") or "")
    if package:
        roots += [package, os.path.join(package, "data"), os.path.dirname(package)]
    for root in roots:
        for name in CASCADE_FILES:
            candidate = os.path.join(root, name)
            if os.path.isfile(candidate):
                return candidate
    for root in roots:                      # last resort: look one tree down
        if not os.path.isdir(root):
            continue
        for folder_path, _dirs, files in os.walk(root):
            for name in CASCADE_FILES:
                if name in files:
                    return os.path.join(folder_path, name)
    return ""


def _search_dirs() -> list[str]:
    """Folders the YuNet model could be sitting in: next to this file, and where you ran from."""
    dirs = [BASE_DIR, os.getcwd()]
    main_file = getattr(sys.modules.get("__main__"), "__file__", "") or ""
    if main_file:
        dirs.append(os.path.dirname(os.path.abspath(main_file)))
    out = []
    for folder in dirs:
        if folder and folder not in out:
            out.append(folder)
    return out


def yunet_model() -> str:
    """The YuNet face model file, or "" when it is not there."""
    dirs = _search_dirs()
    for folder in dirs:
        for name in YUNET_FILES:
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                return path
    for folder in dirs:                     # accept a renamed copy too
        for pattern in ("face_detection_yunet*.onnx", "*yunet*.onnx"):
            for path in sorted(glob.glob(os.path.join(folder, pattern))):
                if os.path.isfile(path):
                    return path
    return ""


def _missing_detector_message() -> str:
    version = getattr(cv2, "__version__", "?")
    where = getattr(cv2, "__file__", "?")
    if yunet_class() is None and cascade_class() is None:
        return ("This OpenCV build has no face detector this dashboard can use: it has "
                "neither FaceDetectorYN nor CascadeClassifier (OpenCV {} at {}). Put {} "
                "next to face_engine.py, or send this message to Instinct.".format(
                    version, where, YUNET_FILES[0]))
    if yunet_class() is not None and not yunet_model():
        return ("The face detector model {} is missing. Put it in the same folder as "
                "face_engine.py ({}) and start the dashboard again. Send this message to "
                "Instinct if you do not have the file.".format(YUNET_FILES[0], BASE_DIR))
    return ("This OpenCV build has no usable face detector (OpenCV {} at {}). Send this "
            "message to Instinct.".format(version, where))


def get_detector(size: tuple[int, int]):
    """Return (kind, detector) for one frame size, built once and reused.

    YuNet first, because it is the accurate one. Haar is only used when this OpenCV
    build actually has both the class and the XML file.
    """
    global _detector_kind
    key = (int(size[0]), int(size[1]))
    with _detect_lock:
        if key in _detectors:
            return _detectors[key]
        yunet = yunet_class()
        model = yunet_model()
        if yunet is not None and model:
            detector = yunet.create(model, "", key, YUNET_SCORE, YUNET_NMS, 5000)
            _detectors[key] = ("yunet", detector)
            _detector_kind = "yunet"
            return _detectors[key]
        cascade = cascade_class()
        xml = cascade_file()
        if cascade is not None and xml:
            _detectors[key] = ("haar", cascade(xml))
            _detector_kind = "haar"
            return _detectors[key]
    raise RuntimeError(_missing_detector_message())


def get_cascade():
    """The old Haar detector, for callers that still ask for it by name."""
    global _cascade
    if _cascade is not None:
        return _cascade
    cascade = cascade_class()
    xml = cascade_file()
    if cascade is None or not xml:
        raise RuntimeError(_missing_detector_message())
    _cascade = cascade(xml)
    if _cascade.empty():
        raise RuntimeError("Could not read the face detector file: " + xml)
    return _cascade


def _square_box(x: float, y: float, w: float, h: float,
                frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    """YuNet's box is taller than wide and reaches past the chin; a square keeps the crop
    framed like the training photos, which is what the recognizer compares against."""
    side = max(w, h)
    cx, cy = x + w / 2.0, y + h / 2.0
    left = int(round(cx - side / 2.0))
    top = int(round(cy - side / 2.0))
    side = int(round(side))
    left = max(0, min(left, frame_w - 1))
    top = max(0, min(top, frame_h - 1))
    side = max(1, min(side, frame_w - left, frame_h - top))
    return (left, top, side, side)


def _yunet_rows(detector, bgr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Run YuNet on one frame after telling it the frame size."""
    setter = getattr(detector, "setInputSize", None)
    if setter is not None:
        setter(size)
    _retval, faces = detector.detect(bgr)
    if faces is None:
        return np.zeros((0, 15), dtype=np.float32)
    rows = np.asarray(faces, dtype=np.float32)
    if rows.size == 0:
        return np.zeros((0, 15), dtype=np.float32)
    return rows.reshape(-1, 15)


def detect_faces(bgr: np.ndarray, scale_factor: float = 1.1,
                 min_neighbors: int = 5, min_size: int = 60) -> list[tuple[int, int, int, int]]:
    """Return face boxes (x, y, w, h), largest first.

    scale_factor, min_neighbors and min_size are kept so older calls still work;
    they only matter for the Haar fallback. YuNet keeps faces down to YUNET_MIN_SIDE.
    """
    height, width = bgr.shape[:2]
    with _detect_lock:
        return _detect_locked(bgr, scale_factor, min_neighbors, min_size, width, height)


def _detect_locked(bgr, scale_factor, min_neighbors, min_size, width, height):
    """The body of detect_faces, run one caller at a time."""
    kind, detector = get_detector((width, height))
    boxes: list[tuple[int, int, int, int]] = []
    if kind == "yunet":
        limit = YUNET_MIN_SIDE
        for row in _yunet_rows(detector, bgr, (width, height)):
            x, y, w, h = (float(v) for v in row[:4])
            if float(row[-1]) < YUNET_SCORE:
                continue
            box = _square_box(x, y, w, h, width, height)
            if box[2] < limit or box[3] < limit:
                continue
            boxes.append(box)
    else:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        found = detector.detectMultiScale(
            gray, scaleFactor=scale_factor, minNeighbors=min_neighbors,
            minSize=(min_size, min_size),
        )
        boxes = [tuple(int(v) for v in f) for f in found]
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes


def detector_info() -> str:
    """A short line for the log: which detector and which model file are in use."""
    yunet, model = yunet_class(), yunet_model()
    if yunet is not None and model:
        return "FaceDetectorYN / " + os.path.basename(model)
    cascade, xml = cascade_class(), cascade_file()
    if cascade is not None and xml:
        return "{}.{} / {}".format(cascade.__module__, cascade.__name__,
                                   os.path.basename(xml))
    return "no face detector in OpenCV " + getattr(cv2, "__version__", "?")


def crop_and_normalize(bgr: np.ndarray, box: tuple[int, int, int, int],
                       size: tuple[int, int] = FACE_SIZE,
                       margin: float = MARGIN) -> np.ndarray:
    """Crop the face with a margin, convert to gray, resize and equalize contrast."""
    x, y, w, h = box
    mx, my = int(w * margin), int(h * margin)
    H, W = bgr.shape[:2]
    x1, y1 = max(0, x - mx), max(0, y - my)
    x2, y2 = min(W, x + w + mx), min(H, y + h + my)
    patch = bgr[y1:y2, x1:x2]
    if patch.size == 0:
        patch = bgr
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(gray)


def prepare(bgr: np.ndarray) -> tuple[list[tuple[int, int, int, int]], list[np.ndarray]]:
    """Detect and normalize every face in one image."""
    boxes = detect_faces(bgr)
    return boxes, [crop_and_normalize(bgr, b) for b in boxes]


def augment_faces(face: np.ndarray, shifts=(-4, -2, 2, 4),
                  scales=(0.94, 1.06), brights=(-12, 12)) -> list[np.ndarray]:
    """Small variants of the same face: shifted, rescaled and re-lit.

    This keeps the model from being too sensitive to small changes in
    position or lighting.
    """
    out = [face]
    s = face.shape[0]
    for d in shifts:
        out.append(cv2.warpAffine(face, np.float32([[1, 0, d], [0, 1, 0]]), (s, s),
                                  borderMode=cv2.BORDER_REPLICATE))
        out.append(cv2.warpAffine(face, np.float32([[1, 0, 0], [0, 1, d]]), (s, s),
                                  borderMode=cv2.BORDER_REPLICATE))
    for sc in scales:
        M = cv2.getRotationMatrix2D((s / 2, s / 2), 0, sc)
        out.append(cv2.warpAffine(face, M, (s, s), borderMode=cv2.BORDER_REPLICATE))
    for b in brights:
        out.append(np.clip(face.astype(np.int16) + b, 0, 255).astype(np.uint8))
    return out


# ---------------------------------------------------------------- dataset
def sanitize_name(name: str) -> str:
    """Make a name safe to use as a folder name."""
    name = (name or "").strip()
    name = re.sub(r'[\\/:*?"<>|\r\n\t]+', " ", name)
    name = re.sub(r"\s+", " ", name).strip(" .")
    return name[:40]


def ensure_dirs() -> None:
    os.makedirs(DATASET_DIR, exist_ok=True)
    os.makedirs(ATTENDANCE_DIR, exist_ok=True)


def list_people() -> dict[str, list[str]]:
    """{name: [face image paths]} read from the dataset folder."""
    ensure_dirs()
    people: dict[str, list[str]] = {}
    for entry in sorted(os.listdir(DATASET_DIR)):
        folder = os.path.join(DATASET_DIR, entry)
        if not os.path.isdir(folder) or entry.startswith("."):
            continue
        files = [os.path.join(folder, f) for f in sorted(os.listdir(folder))
                 if f.lower().endswith(IMAGE_EXTS)]
        if files:
            people[entry] = files
    return people


def dataset_signature(people: dict[str, list[str]] | None = None) -> str:
    """Cheap fingerprint of the dataset, used to know when to retrain."""
    people = list_people() if people is None else people
    return "|".join(f"{name}:{len(paths)}" for name, paths in sorted(people.items()))


def add_person_photo(name: str, bgr: np.ndarray, box=None) -> str:
    """Crop the face from the photo and save it under dataset/<name>/."""
    name = sanitize_name(name)
    if not name:
        raise ValueError("Name is empty")
    if box is None:
        boxes = detect_faces(bgr)
        if not boxes:
            raise ValueError("No clear face found in the image")
        box = boxes[0]
    return save_face_crop(name, crop_and_normalize(bgr, box))


def save_face_crop(name: str, face_gray: np.ndarray) -> str:
    """Save an already cropped, normalized face (200x200 gray) under dataset/<name>/."""
    name = sanitize_name(name)
    if not name:
        raise ValueError("Name is empty")
    face_gray = cv2.resize(face_gray, FACE_SIZE, interpolation=cv2.INTER_AREA)
    folder = os.path.join(DATASET_DIR, name)
    os.makedirs(folder, exist_ok=True)
    existing = [f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS)]
    path = os.path.join(folder, f"{len(existing) + 1:03d}.png")
    cv2.imwrite(path, face_gray)
    return path


def delete_person(name: str) -> None:
    folder = os.path.join(DATASET_DIR, name)
    if os.path.isdir(folder):
        for f in os.listdir(folder):
            os.remove(os.path.join(folder, f))
        os.rmdir(folder)
    meta = load_people_meta()
    if name in meta:
        meta.pop(name, None)
        save_people_meta(meta)


def delete_photo(path: str) -> None:
    if os.path.isfile(path):
        os.remove(path)


def build_training_data(people: dict[str, list[str]] | None = None):
    """Return (faces, labels, names): every image -> face array + person id."""
    people = list_people() if people is None else people
    names = sorted(people.keys())
    faces, labels = [], []
    for idx, name in enumerate(names):
        for path in people[name]:
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, FACE_SIZE, interpolation=cv2.INTER_AREA)
            img = cv2.equalizeHist(img)
            for variant in (augment_faces(img) if AUGMENT else [img]):
                faces.append(variant)
                labels.append(idx)
    return faces, np.array(labels, dtype=np.int32), names


class LBPHModel:
    """LBPH written with numpy only: local binary patterns, cell histograms, chi-square match.

    cv2.face.LBPHFaceRecognizer needs opencv-contrib-python. This class does the same
    thing with the core library, so plain opencv-python is enough to run the dashboard.
    """

    def __init__(self, radius: int = 1, neighbors: int = 8, grid: tuple[int, int] = (10, 10)):
        self.radius = radius
        self.neighbors = neighbors
        self.grid = grid
        self.samples = None
        self.labels = None

    def _lbp(self, face: np.ndarray) -> np.ndarray:
        """One byte per pixel: its 8 neighbours compared with it, as bits."""
        face = face.astype(np.float32)
        height, width = face.shape
        r = self.radius
        center = face[r:height - r, r:width - r]
        codes = np.zeros(center.shape, dtype=np.uint8)
        angles = 2.0 * np.pi * np.arange(self.neighbors) / self.neighbors
        for bit, angle in enumerate(angles):
            dy = int(round(-r * np.sin(angle)))
            dx = int(round(r * np.cos(angle)))
            neighbour = face[r + dy:height - r + dy, r + dx:width - r + dx]
            codes |= ((neighbour >= center).astype(np.uint8) << bit)
        return codes

    def features(self, face: np.ndarray) -> np.ndarray:
        """Concatenated normalized histograms, one per cell of the grid."""
        codes = self._lbp(face)
        height, width = codes.shape
        rows, cols = self.grid
        parts = []
        for i in range(rows):
            for j in range(cols):
                cell = codes[i * height // rows:(i + 1) * height // rows,
                             j * width // cols:(j + 1) * width // cols]
                hist = np.bincount(cell.ravel(), minlength=256).astype(np.float32)
                parts.append(hist)
        vector = np.concatenate(parts)
        total = vector.sum()
        return vector / total if total else vector

    def train(self, faces, labels) -> None:
        self.samples = np.stack([self.features(face) for face in faces])
        self.labels = np.asarray(labels, dtype=np.int32)

    def predict(self, face: np.ndarray) -> tuple[int, float]:
        """Nearest neighbour by chi-square distance, scaled to the usual 0-130 range."""
        query = self.features(face)
        numerator = (query - self.samples) ** 2
        denominator = query + self.samples + 1e-6
        distances = (numerator / denominator).sum(axis=1)
        best = int(np.argmin(distances))
        return int(self.labels[best]), float(distances[best]) * DISTANCE_SCALE


_signature_model = None


def face_signature(face: np.ndarray) -> np.ndarray:
    """A compact descriptor for one normalized face, used to tell unknown faces apart."""
    global _signature_model
    if _signature_model is None:
        _signature_model = LBPHModel(radius=1, neighbors=8, grid=(10, 10))
    face = cv2.resize(face, FACE_SIZE, interpolation=cv2.INTER_AREA)
    return _signature_model.features(face)


def signature_distance(first: np.ndarray, second: np.ndarray) -> float:
    """Chi-square distance between two face signatures, on the same 0-130 scale as a match."""
    numerator = (first - second) ** 2
    denominator = first + second + 1e-6
    return float(np.sum(numerator / denominator) * DISTANCE_SCALE)


def train_model(faces, labels):
    """Train the LBPH model (our own numpy version, no cv2.face needed)."""
    model = LBPHModel(radius=1, neighbors=8, grid=(10, 10))
    model.train(faces, labels)
    return model


def _load_faces(people: dict[str, list[str]]) -> tuple[list[np.ndarray], list[int], list[str]]:
    """Every photo as a normalized face, without augmentation, for calibration."""
    names = sorted(people.keys())
    faces, labels = [], []
    for idx, name in enumerate(names):
        for path in people[name]:
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, FACE_SIZE, interpolation=cv2.INTER_AREA)
            faces.append(cv2.equalizeHist(img))
            labels.append(idx)
    return faces, labels, names


def calibrate_threshold(people: dict[str, list[str]] | None = None,
                        lowest: float = 35.0, highest: float = 110.0) -> dict:
    """Work out a match threshold from the dataset itself.

    The same recogniser the app uses measures two kinds of distance:
    - genuine: hide one photo of a person, train on the rest (with the same augmentation
      the app uses), and ask where that photo lands. Its distance to its own person is a
      "same person" distance.
    - impostor: train without a person entirely, then ask where that person's photos
      land. Their distance to the nearest other person is a "different person" distance.

    The threshold is the value that keeps the best balance between accepting the same
    person and rejecting a different one; when several values tie, the one furthest from
    any mistake wins. A person with a single photo cannot produce a genuine distance,
    because nothing of theirs is left to compare against, so their photos only count on
    the impostor side.
    """
    people = list_people() if people is None else people
    faces, labels, names = _load_faces(people)
    result = {"threshold": DEFAULT_THRESHOLD, "genuine_max": None, "impostor_min": None,
              "genuine": [], "impostor": [], "people": len(names), "photos": len(faces),
              "single_photo": [n for n in names if len(people[n]) == 1],
              "overlap": False, "balanced_accuracy": None}
    if len(names) < 2 or len(faces) < 3:
        return result

    labels_arr = np.array(labels, dtype=np.int32)
    variants = [augment_faces(face) if AUGMENT else [face] for face in faces]

    def train(keep):
        samples, labs = [], []
        for j in keep:
            for variant in variants[j]:
                samples.append(variant)
                labs.append(int(labels[j]))
        model = LBPHModel(radius=1, neighbors=8, grid=(10, 10))
        model.train(samples, np.array(labs, dtype=np.int32))
        return model

    # keep the run short on a big dataset: sample evenly instead of every photo
    photo_idx = list(range(len(faces)))
    if len(photo_idx) > 30:
        step = len(photo_idx) / 30.0
        photo_idx = [photo_idx[int(k * step)] for k in range(30)]
    people_idx = list(range(len(names)))
    if len(people_idx) > 10:
        step = len(people_idx) / 10.0
        people_idx = [people_idx[int(k * step)] for k in range(10)]

    # genuine distances: leave one photo out at a time
    for i in photo_idx:
        keep = [j for j in range(len(faces)) if j != i]
        if len(set(labels_arr[keep])) < 2:
            continue
        label, distance = train(keep).predict(faces[i])
        if int(label) == labels[i]:
            result["genuine"].append(float(distance))

    # impostor distances: train without the person, then test that person's photos
    for idx in people_idx:
        keep = [j for j in range(len(faces)) if labels[j] != idx]
        mine = [j for j in range(len(faces)) if labels[j] == idx]
        if not keep or not mine:
            continue
        model = train(keep)
        for j in mine:
            _label, distance = model.predict(faces[j])
            result["impostor"].append(float(distance))

    genuine, impostor = result["genuine"], result["impostor"]
    if genuine:
        result["genuine_max"] = max(genuine)
    if impostor:
        result["impostor_min"] = min(impostor)

    if genuine and impostor:
        best, best_score, best_margin = None, -1.0, -1.0
        for candidate in range(int(lowest), int(highest) + 1):
            accepted = sum(1 for d in genuine if d <= candidate)
            rejected = sum(1 for d in impostor if d > candidate)
            score = accepted / len(genuine) + rejected / len(impostor)
            margin = min([candidate - d for d in genuine] +
                         [d - candidate for d in impostor])
            if score > best_score + 1e-9 or (abs(score - best_score) <= 1e-9
                                             and margin > best_margin):
                best, best_score, best_margin = float(candidate), score, margin
        result["threshold"] = best
        result["balanced_accuracy"] = best_score / 2.0
        result["overlap"] = max(genuine) >= min(impostor)
    elif genuine:
        result["threshold"] = max(genuine) * 1.25
    else:
        result["threshold"] = DEFAULT_THRESHOLD

    result["threshold"] = float(min(highest, max(lowest, result["threshold"])))
    return result


def train_from_disk():
    """Return (model, names), or (None, []) when the dataset is empty."""
    faces, labels, names = build_training_data()
    if len(faces) == 0:
        return None, []
    return train_model(faces, labels), names


def predict(model, names: list[str], face: np.ndarray,
            threshold: float = DEFAULT_THRESHOLD) -> tuple[str | None, float]:
    """Recognize one face. Returns (name or None for a new person, distance)."""
    if model is None or not names:
        return None, float("inf")
    label, distance = model.predict(face)
    distance = float(distance)
    if 0 <= int(label) < len(names) and distance <= threshold:
        return names[int(label)], distance
    return None, distance


# ---------------------------------------------------------------- attendance
# ---------------------------------------------------------------- people details
_meta_lock = threading.RLock()


def load_people_meta() -> dict:
    """{name: {"student_id": ..., "faculty": ...}} from dataset/people.json."""
    with _meta_lock:
        if not os.path.exists(PEOPLE_META):
            return {}
        try:
            with open(PEOPLE_META, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}


def save_people_meta(meta: dict) -> None:
    ensure_dirs()
    tmp = PEOPLE_META + ".tmp"
    with _meta_lock:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2, ensure_ascii=False, sort_keys=True)
        os.replace(tmp, PEOPLE_META)


def person_details(name: str) -> dict:
    """The stored details for one person, or {}."""
    return dict(load_people_meta().get(sanitize_name(name), {}))


def set_person_details(name: str, details: dict) -> None:
    """Store details for one person. Empty values are not written at all."""
    name = sanitize_name(name)
    if not name:
        return
    clean = {key: str(value).strip() for key, value in (details or {}).items()
             if value is not None and str(value).strip()}
    meta = load_people_meta()
    if clean:
        meta[name] = clean
    else:
        meta.pop(name, None)
    save_people_meta(meta)


_session_cache: dict = {}


def get_session() -> dict:
    """Course and session settings shared by every row: faculty, major, course code,
    lecture number, session start ("HH:MM") and the late-after minutes."""
    global _session_cache
    if _session_cache:
        return dict(_session_cache)
    settings = {}
    try:
        with open(SESSION_FILE, encoding="utf-8") as fh:
            loaded = json.load(fh)
        if isinstance(loaded, dict):
            settings = loaded
    except (OSError, ValueError):
        settings = {}
    _session_cache = dict(settings)
    return dict(settings)


def set_session(settings: dict) -> None:
    """Save the session settings, so they survive a restart and are used by the
    camera thread as well as the page."""
    global _session_cache
    clean = {key: ("" if value is None else str(value).strip())
             for key, value in (settings or {}).items() if key in SESSION_FIELDS}
    _session_cache = dict(clean)
    ensure_dirs()
    tmp = SESSION_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, indent=2, ensure_ascii=False, sort_keys=True)
    os.replace(tmp, SESSION_FILE)


def attendance_status(now: dt.datetime | None = None, session: dict | None = None) -> str:
    """Present, or Late once the session started more than the late-after minutes ago."""
    now = now or dt.datetime.now()
    session = get_session() if session is None else session
    start = str(session.get("start") or "").strip()
    try:
        late_after = int(float(session.get("late_after") or 15))
    except (TypeError, ValueError):
        late_after = 15
    if not start:
        return "Present"
    try:
        hour, minute = (int(part) for part in start.split(":")[:2])
        started = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    except (TypeError, ValueError):
        return "Present"
    return "Late" if now > started + dt.timedelta(minutes=late_after) else "Present"


def attendance_row(name: str, distance=None, source: str = "camera",
                   now: dt.datetime | None = None, details: dict | None = None,
                   session: dict | None = None) -> dict:
    """Every cell of one attendance row, in CSV_HEADER order."""
    now = now or dt.datetime.now()
    details = person_details(name) if details is None else dict(details)
    session = get_session() if session is None else dict(session)

    def pick(key: str) -> str:
        own = str(details.get(key) or "").strip()
        return own or str(session.get(key) or "").strip()

    dist = "" if distance is None or distance == float("inf") else f"{float(distance):.1f}"
    return {
        "Date": now.date().isoformat(),
        "Time": now.strftime("%H:%M:%S"),
        "Name": name,
        "Student ID": pick("student_id"),
        "Faculty": pick("faculty"),
        "Major": pick("major"),
        "Section": pick("section"),
        "Group": pick("group"),
        "Level": pick("level"),
        "Course Code": str(session.get("course_code") or "").strip(),
        "Lecture Number": str(session.get("lecture_number") or "").strip(),
        "Status": attendance_status(now, session),
        "Distance": dist,
        "Source": source,
    }


def _write_csv(rows: list[dict]) -> None:
    ensure_dirs()
    tmp = ATTENDANCE_CSV + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_HEADER, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in CSV_HEADER})
    os.replace(tmp, ATTENDANCE_CSV)


def _ensure_csv() -> None:
    """Create the file, and rewrite it when the columns have changed."""
    ensure_dirs()
    if not os.path.exists(ATTENDANCE_CSV):
        _write_csv([])
        return
    try:
        with open(ATTENDANCE_CSV, newline="", encoding="utf-8-sig") as fh:
            header = next(csv.reader(fh), [])
    except OSError:
        return
    if header != CSV_HEADER:
        _write_csv(read_attendance())


XLSX_WIDTHS = [12, 10, 26, 14, 22, 22, 10, 8, 8, 12, 9, 10, 10, 16]


def _xml_text(value) -> str:
    """Escape a value for an XML text node."""
    text = "" if value is None else str(value)
    text = "".join(ch for ch in text if ch == "\t" or ch == "\n" or ord(ch) >= 32)
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def _xlsx_cell(ref: str, value, style: int = 0) -> str:
    """One cell: a number when the value looks numeric, otherwise inline text."""
    if value is None or value == "":
        return f'<c r="{ref}" s="{style}"/>'
    try:
        number = float(str(value))
    except (TypeError, ValueError):
        return (f'<c r="{ref}" s="{style}" t="inlineStr"><is><t>'
                f'{_xml_text(value)}</t></is></c>')
    if number == int(number) and abs(number) < 1e15:
        return f'<c r="{ref}" s="{style}"><v>{int(number)}</v></c>'
    return f'<c r="{ref}" s="{style}"><v>{number}</v></c>'


def _column_letter(index: int) -> str:
    letters = ""
    while index > 0:
        index, rest = divmod(index - 1, 26)
        letters = chr(65 + rest) + letters
    return letters


def _write_xlsx(data_rows: list[list]) -> None:
    """Write attendance.xlsx with the standard library only (no openpyxl).

    The workbook is a zip of the six small XML parts Excel needs. The header row is
    bold and frozen, the columns have fixed widths, and every row is plain text or a
    number, so the file never carries a photo.
    """
    ensure_dirs()
    header = list(CSV_HEADER)
    rows_xml = []
    for r, values in enumerate([header] + data_rows, start=1):
        style = 1 if r == 1 else 0
        cells = "".join(
            _xlsx_cell(f"{_column_letter(c)}{r}", value, style)
            for c, value in enumerate(values, start=1)
        )
        rows_xml.append(f'<row r="{r}">{cells}</row>')

    cols = "".join(
        f'<col min="{i}" max="{i}" width="{w}" customWidth="1"/>'
        for i, w in enumerate(XLSX_WIDTHS, start=1)
    )
    sheet = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetViews><sheetView workbookViewId="0">'
        '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
        '</sheetView></sheetViews>'
        f'<cols>{cols}</cols>'
        f'<sheetData>{"".join(rows_xml)}</sheetData>'
        '</worksheet>'
    )
    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2">'
        '<font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><name val="Calibri"/></font>'
        '</fonts>'
        '<fills count="2"><fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill></fills>'
        '<borders count="1"><border/></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>'
        '</cellXfs>'
        '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
        '</styleSheet>'
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Attendance" sheetId="1" r:id="rId1"/></sheets>'
        '</workbook>'
    )
    workbook_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        '</Relationships>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '</Types>'
    )

    tmp = ATTENDANCE_XLSX + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
        zf.writestr("xl/styles.xml", styles)
        zf.writestr("xl/worksheets/sheet1.xml", sheet)
    os.replace(tmp, ATTENDANCE_XLSX)


def _ensure_xlsx() -> None:
    """Create the workbook with a bold header the first time it is needed."""
    ensure_dirs()
    if os.path.exists(ATTENDANCE_XLSX):
        return
    _write_xlsx([])


def _append_xlsx(row: dict | None = None) -> None:
    """Rewrite attendance.xlsx from the CSV rows, names only, no photos."""
    rows = [[r.get(key, "") for key in CSV_HEADER] for r in read_attendance()]
    _write_xlsx(rows)


def read_attendance() -> list[dict]:
    """Every attendance row as a list of dicts."""
    with _csv_lock:
        if not os.path.exists(ATTENDANCE_CSV):
            return []
        with open(ATTENDANCE_CSV, newline="", encoding="utf-8-sig") as fh:
            return [dict(row) for row in csv.DictReader(fh)]


def is_present_today(name: str, day: str | None = None) -> bool:
    day = day or dt.date.today().isoformat()
    return any(r.get("Name") == name and r.get("Date") == day for r in read_attendance())


def mark_attendance(name: str, distance: float | None = None, source: str = "camera",
                    allow_duplicate: bool = False,
                    now: dt.datetime | None = None,
                    details: dict | None = None,
                    session: dict | None = None) -> tuple[bool, str]:
    """Write one attendance row. Returns (marked?, message)."""
    now = now or dt.datetime.now()
    name = sanitize_name(name)
    if not name:
        return False, "Type a name first."
    day = now.date().isoformat()
    with _csv_lock:
        _ensure_csv()
        if not allow_duplicate and is_present_today(name, day):
            return False, f"{name} is already marked present today"
        row = attendance_row(name, distance, source, now, details, session)
        with open(ATTENDANCE_CSV, "a", newline="", encoding="utf-8-sig") as fh:
            csv.DictWriter(fh, fieldnames=CSV_HEADER, extrasaction="ignore").writerow(row)
        _append_xlsx(row)
    return True, f"Marked {name} present"


def clear_attendance() -> None:
    with _csv_lock:
        ensure_dirs()
        with open(ATTENDANCE_CSV, "w", newline="", encoding="utf-8-sig") as fh:
            csv.writer(fh).writerow(CSV_HEADER)
        if os.path.exists(ATTENDANCE_XLSX):
            os.remove(ATTENDANCE_XLSX)
        _ensure_xlsx()


def today_summary() -> tuple[int, int]:
    """(people present today, people in the dataset)."""
    day = dt.date.today().isoformat()
    present = {r.get("Name") for r in read_attendance() if r.get("Date") == day}
    return len(present), len(list_people())


# ---------------------------------------------------------------- helpers
def decode_image(data: bytes) -> np.ndarray | None:
    """bytes (from the camera or a file) -> OpenCV image."""
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def annotate(bgr: np.ndarray, boxes, labels: list[str]) -> np.ndarray:
    """Draw a box and an index number on every face (numbers, not names)."""
    out = bgr.copy()
    for i, (x, y, w, h) in enumerate(boxes):
        color = (60, 190, 60) if labels[i] != "new" else (40, 120, 230)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 3)
        cv2.putText(out, str(i + 1), (x + 6, max(30, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    return out


def to_rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
