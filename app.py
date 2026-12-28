"""Face Recognition Attendance Dashboard (Pattern Recognition course project).

Run it with:  streamlit run app.py
"""

import datetime as dt
import html as _html
import os
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import face_engine as fe
import live_camera

APP_BUILD = "2026-12-07.7"   # must match __version__ in live_camera.py

THEME_TOML = """[theme]
primaryColor = "#0f766e"
backgroundColor = "#f6f7f9"
secondaryBackgroundColor = "#ffffff"
textColor = "#0f172a"
font = "sans serif"
"""


ENGINE_NEEDS = ("calibrate_threshold", "dataset_signature", "mark_attendance", "save_face_crop",
                "list_people", "prepare", "predict", "train_from_disk", "today_summary",
                "read_attendance", "clear_attendance", "add_person_photo", "delete_person",
                "sanitize_name", "decode_image", "to_rgb", "annotate")


def build_mismatch() -> list[str]:
    """Which of the other files is not the build this app.py expects."""
    problems = []
    version = getattr(live_camera, "__version__", None)
    if version != APP_BUILD:
        problems.append(f"live_camera.py is {version or 'an older build without a version'}, "
                        f"this app.py needs {APP_BUILD}")
    missing = [name for name in ENGINE_NEEDS if not hasattr(fe, name)]
    if missing:
        problems.append("face_engine.py is missing " + ", ".join(missing))
    if not hasattr(live_camera, "BrowserWorker"):
        problems.append("live_camera.py has no BrowserWorker, so the browser camera "
                        "option will not work")
    return problems


def ensure_theme_file() -> None:
    """Write .streamlit/config.toml into the folder the app is started from, if missing.

    Streamlit reads its colours at start-up, so a file written here applies from the
    next start. An existing file is never touched.
    """
    path = os.path.join(os.getcwd(), ".streamlit", "config.toml")
    if os.path.exists(path):
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(THEME_TOML)
    except OSError:
        pass


ensure_theme_file()

st.set_page_config(page_title="Face Recognition Attendance",
                   page_icon="🧑‍🏫", layout="wide")

# ------------------------------------------------------------------ style
ACCENT = "#0f766e"

st.markdown("""
<style>
  :root {
    --fr-ink: #0f172a; --fr-muted: #64748b; --fr-line: #e5e9f0;
    --fr-surface: #ffffff; --fr-canvas: #f6f7f9;
    --fr-accent: #0f766e; --fr-accent-soft: #e6f4f1;
  }
  html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
                 "Helvetica Neue", Arial, sans-serif;
    color: var(--fr-ink);
  }
  .stApp { background: var(--fr-canvas); }
  [data-testid="stHeader"] { background: transparent; }
  [data-testid="stMainBlockContainer"] { padding-top: 1.4rem; max-width: 1200px;
                                         padding-bottom: 3rem; }
  .stButton > button, .stDownloadButton > button { width: 100%; border-radius: 10px;
                                                   font-weight: 600; }
  .stButton > button[kind="primary"], .stDownloadButton > button {
    background: var(--fr-accent); border-color: var(--fr-accent); color: #ffffff; }
  .stButton > button[kind="primary"]:hover, .stDownloadButton > button:hover {
    background: #0b5f59; border-color: #0b5f59; color: #ffffff; }
  div[data-testid="stTabs"] button { font-weight: 600; }
  [data-testid="stFormSubmitButton"] button { background: var(--fr-accent);
    border-color: var(--fr-accent); color: #fff; border-radius: 10px; font-weight: 600; }
  code, pre { direction: ltr; text-align: left; }
  /* photo thumbnails: one row that scrolls sideways, four in view, never clipped */
  div[class*="st-key-fr_scroll"] [data-testid="stHorizontalBlock"] {
    flex-wrap: nowrap; overflow-x: auto; overflow-y: hidden; gap: 8px;
    max-width: 440px; margin-left: 0;                 /* four thumbnails in view */
    padding-bottom: 10px; scrollbar-width: thin; scrollbar-color: #9aa7b4 transparent; }
  div[class*="st-key-fr_scroll"] [data-testid="stHorizontalBlock"]::-webkit-scrollbar {
    height: 10px; }
  div[class*="st-key-fr_scroll"] [data-testid="stHorizontalBlock"]::-webkit-scrollbar-thumb {
    background: #9aa7b4; border-radius: 6px; }
  div[class*="st-key-fr_scroll"] [data-testid="stHorizontalBlock"]::-webkit-scrollbar-track {
    background: #eef2f5; border-radius: 6px; }
  div[class*="st-key-fr_scroll"] [data-testid="stColumn"] {
    flex: 0 0 104px; min-width: 104px; }
  div[class*="st-key-fr_scroll"] [data-testid="stImage"] img {
    width: 96px; height: 96px; object-fit: cover; border-radius: 8px; display: block; }

  /* header band */
  .fr-hero { border-radius: 18px; padding: 22px 26px 20px; margin-bottom: 18px;
             background: linear-gradient(135deg, #0f766e 0%, #0b5f59 100%);
             color: #fff; }
  .fr-hero-kicker { font-size: .72rem; letter-spacing: .14em; text-transform: uppercase;
                    font-weight: 600; opacity: .85; }
  .fr-hero h1 { font-size: 1.8rem; line-height: 1.15; margin: .3rem 0 .4rem;
                font-weight: 700; letter-spacing: -.02em; color: #fff; }
  .fr-hero p { margin: 0; max-width: 66ch; font-size: .95rem; line-height: 1.55;
               opacity: .93; }
  .fr-hero-chips { margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap; }
  .fr-chip { display: inline-flex; align-items: center; gap: 6px; font-size: .75rem;
             font-weight: 600; padding: 5px 11px; border-radius: 999px;
             background: rgba(255,255,255,.16); color: #fff;
             border: 1px solid rgba(255,255,255,.28); }
  .fr-dot { width: 7px; height: 7px; border-radius: 50%; background: #7ff0dc;
            display: inline-block; }
  .fr-chip-ok { background: #e8f6f2; color: #0b5f59; border-color: #cbe8e2; }
  .fr-chip-new { background: #fff3e6; color: #9a4b00; border-color: #f6dcc0; }

  /* KPI cards */
  .fr-kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
             gap: 14px; margin: 2px 0 4px; }
  .fr-kpis-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  .fr-kpis-2 .fr-kpi { padding: 12px 14px; }
  .fr-kpis-2 .fr-kpi-value { font-size: 1.45rem; margin-top: 4px; }
  .fr-kpis-2 .fr-kpi-hint { font-size: .72rem; }
  @media (max-width: 700px) {
    .fr-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  }
  .fr-kpi { background: var(--fr-surface); border: 1px solid var(--fr-line);
            border-radius: 14px; padding: 15px 17px; }
  .fr-kpi-label { font-size: .7rem; text-transform: uppercase; letter-spacing: .1em;
                  color: var(--fr-muted); font-weight: 600; }
  .fr-kpi-value { font-size: 1.85rem; font-weight: 700; letter-spacing: -.02em;
                  margin-top: 6px; font-variant-numeric: tabular-nums; }
  .fr-kpi-hint { font-size: .78rem; color: var(--fr-muted); margin-top: 2px; }

  /* section headings */
  .fr-section { display: flex; align-items: center; gap: 10px; margin: 8px 0 12px; }
  .fr-section-num { width: 24px; height: 24px; border-radius: 8px;
                    background: var(--fr-accent-soft); color: var(--fr-accent);
                    font-size: .78rem; font-weight: 700; display: flex;
                    align-items: center; justify-content: center; }
  .fr-section-title { font-size: 1.05rem; font-weight: 650; letter-spacing: -.01em; }

  /* live video frame */
  [data-testid="stIFrame"] { border-radius: 16px; overflow: hidden;
                             border: 1px solid var(--fr-line); background: #0b1220;
                             box-shadow: 0 1px 2px rgba(15,23,42,.06),
                                         0 14px 30px -20px rgba(15,23,42,.45); }
  [data-testid="stIFrame"] iframe, [data-testid="stIFrame"] > div { border-radius: 15px; }

  /* rows and small chips in the side panel */
  .fr-row { display: flex; align-items: center; gap: 8px; padding: 8px 0;
            border-bottom: 1px solid var(--fr-line); font-size: .9rem; }
  .fr-row:last-child { border-bottom: none; }
  .fr-row .fr-name { font-weight: 600; }
  .fr-row .fr-meta { margin-left: auto; color: var(--fr-muted); font-size: .78rem;
                     font-variant-numeric: tabular-nums; }
  .fr-cardchip { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; }
  .fr-cardchip .fr-meta { color: var(--fr-muted); font-size: .78rem; }

  /* sidebar and surfaces */
  [data-testid="stSidebar"] { background: #fff; border-right: 1px solid var(--fr-line); }
  [data-testid="stSidebar"] h2 { font-size: .74rem; letter-spacing: .12em;
                                text-transform: uppercase; color: var(--fr-muted); }
  [data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px; }
  [data-testid="stDataFrame"] { border: 1px solid var(--fr-line); border-radius: 14px;
                                overflow: hidden; background: #fff; }
</style>
""", unsafe_allow_html=True)


def hero(title: str, subtitle: str, chips: list[str] | None = None,
         kicker: str = "Pattern Recognition · course project") -> None:
    """The band at the top of every page."""
    chips_html = ""
    if chips:
        chips_html = '<div class="fr-hero-chips">' + "".join(chips) + "</div>"
    st.markdown(
        f'<div class="fr-hero"><div class="fr-hero-kicker">{_html.escape(kicker)}</div>'
        f'<h1>{_html.escape(title)}</h1>'
        f'<p>{_html.escape(subtitle)}</p>{chips_html}</div>',
        unsafe_allow_html=True)


def chip(text: str, kind: str = "", dot: bool = False) -> str:
    cls = "fr-chip" + (f" fr-chip-{kind}" if kind else "")
    dot_html = '<span class="fr-dot"></span>' if dot else ""
    return f'<span class="{cls}">{dot_html}{_html.escape(text)}</span>'


def kpi_grid(cards: list[tuple], columns: int = 4) -> None:
    """Small bordered cards for the numbers. (label, value, hint) per card."""
    cells = "".join(
        f'<div class="fr-kpi"><div class="fr-kpi-label">{_html.escape(str(label))}</div>'
        f'<div class="fr-kpi-value">{_html.escape(str(value))}</div>'
        f'<div class="fr-kpi-hint">{_html.escape(str(hint))}</div></div>'
        for label, value, hint in cards)
    cls = "fr-kpis fr-kpis-2" if columns == 2 else "fr-kpis"
    st.markdown(f'<div class="{cls}">{cells}</div>', unsafe_allow_html=True)


def section(number: str, title: str) -> None:
    st.markdown(
        f'<div class="fr-section"><div class="fr-section-num">{_html.escape(number)}</div>'
        f'<div class="fr-section-title">{_html.escape(title)}</div></div>',
        unsafe_allow_html=True)


# ------------------------------------------------------------------ model
@st.cache_resource(show_spinner="Training the model on the dataset...")
def get_model(signature: str):
    """Training runs once and repeats automatically when the dataset changes."""
    return fe.train_from_disk()


def model_state():
    people = fe.list_people()
    signature = fe.dataset_signature(people)
    model, names = get_model(signature)
    return people, model, names


@st.cache_data(show_spinner="Measuring same-person and different-person distances...")
def get_calibration(signature: str):
    """The threshold the dataset itself suggests. Recomputed when the dataset changes."""
    return fe.calibrate_threshold()


def calibration_state():
    people = fe.list_people()
    return get_calibration(fe.dataset_signature(people))


def calibration_notes(calib: dict, auto_threshold: int) -> None:
    """The sidebar expander: what the dataset said, and where it is unsure."""
    genuine, impostor = calib["genuine"], calib["impostor"]
    st.markdown(f"**Automatic threshold: {auto_threshold}**")
    if genuine and impostor:
        st.markdown(
            f"- Same person: {min(genuine):.1f} to {max(genuine):.1f} "
            f"({len(genuine)} pairs)\n"
            f"- Different people: {min(impostor):.1f} to {max(impostor):.1f} "
            f"({len(impostor)} pairs)")
        if calib["overlap"]:
            st.warning(
                f"The two ranges overlap: a different person scored as low as "
                f"{min(impostor):.1f} and the same person scored as high as "
                f"{max(genuine):.1f}. With {calib['photos'] // max(1, calib['people'])} "
                f"photos per person that is expected. Add more photos of each person, "
                f"and use the slider above if a real person is still refused.")
        else:
            st.success("The two ranges are separate, so this threshold has room on both sides.")
        if calib.get("balanced_accuracy") is not None:
            st.caption(f"At {auto_threshold}, {calib['balanced_accuracy'] * 100:.0f}% of the "
                       f"tests come out right (half of the same-person tests, half of the "
                       f"different-person tests).")
    elif genuine:
        st.markdown("There are no different-person pairs to compare against, so the "
                    "threshold is set from the same-person distances alone.")
    if calib["single_photo"]:
        st.info("Only one photo, so no same-person distance could be measured for: "
                + ", ".join(calib["single_photo"])
                + ". Two or three photos fix that.")
    st.caption("The slider above starts at this value. Move it to override.")


def gray_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


def show_metrics():
    present, total_people = fe.today_summary()
    photos = sum(len(v) for v in fe.list_people().values())
    records = len(fe.read_attendance())
    kpi_grid([
        ("People in dataset", total_people, "people the model knows"),
        ("Dataset photos", photos, "training photos in total"),
        ("Present today", present, "marked automatically"),
        ("Total records", records, "every day since the start"),
    ])


# ------------------------------------------------------------------ result panel
def render_results(current, model, names, threshold, auto_mark, allow_duplicate):
    """Show the uploaded photo with boxes plus one card per face."""
    source = current[0]
    bgr = fe.decode_image(current[1])
    if bgr is None:
        st.error("Could not read this image. Try another one.")
        return

    boxes, faces = fe.prepare(bgr)
    if not boxes:
        st.warning("No clear face in this image. Move closer and check the lighting.")
        return

    results = [fe.predict(model, names, f, threshold) for f in faces]
    labels = [name if name else "new" for name, _ in results]
    st.image(fe.to_rgb(fe.annotate(bgr, boxes, labels)), width=470)

    shot_id = hash(current[1])
    marked = st.session_state.setdefault("marked", {}).setdefault(shot_id, set())

    for i, (box, face, (name, dist)) in enumerate(zip(boxes, faces, results), start=1):
        with st.container(border=True):
            cimg, cinfo = st.columns([1, 2.4])
            with cimg:
                st.image(gray_to_rgb(face), width=130)
            with cinfo:
                if name:
                    st.markdown(f"**{i}. {name}**")
                    st.caption(f"Distance {dist:.1f}, below the threshold {threshold:.0f}, so known")
                    if auto_mark and name not in marked:
                        ok, msg = fe.mark_attendance(name, dist, source, allow_duplicate)
                        marked.add(name)
                        if ok:
                            st.success(msg)
                        else:
                            st.info(msg)
                    elif fe.is_present_today(name):
                        st.success(f"{name} is present today")
                else:
                    st.markdown(f"**{i}. Not in the dataset**")
                    st.caption(f"Distance {dist:.1f}, above the threshold {threshold:.0f}. "
                               "To add this person, use **Manage people**: the details are "
                               "typed once there and you can add as many photos as you like.")


# ------------------------------------------------------------------ dashboard
@st.fragment(run_every=0.5)
def video_panel(worker):
    """The newest frame from the camera thread, refreshed as often as Streamlit can send it."""
    snap = worker.snapshot() if hasattr(worker, "snapshot") else {}
    fps = snap.get("fps") or 0.0
    frames = snap.get("frames") or 0
    error = snap.get("error")
    running = snap.get("running")
    backend = snap.get("backend")

    if error and frames == 0:
        st.error(error)
        st.caption("The camera is closed. Fix the cause above, or switch **Camera source** "
                   "to *Browser camera* in the sidebar, then press START again.")
        return

    stream = get_stream(worker) if (running or frames) else None
    if stream and frames:
        components.html(
            '<img src="http://127.0.0.1:{}/stream" '
            'style="width:100%;border-radius:8px;display:block">'.format(stream),
            height=430)
        st.caption("{:.0f} frames per second from the camera{}".format(
            fps, " · " + backend if backend else ""))
    elif snap.get("jpeg"):
        st.image(snap["jpeg"], width=560)
        st.caption("{:.0f} frames per second from the camera".format(fps))
    elif running:
        st.warning("The camera is open but no picture is arriving yet. If this stays like "
                   "this, switch **Camera source** to *Browser camera* in the sidebar.")
    else:
        st.info("Starting the camera...")


BROWSER_CAPTURE = """
<div style="font:13px system-ui,-apple-system,'Segoe UI',sans-serif;color:#334155">
  <video id="bv" autoplay playsinline muted
         style="width:100%;max-height:130px;border-radius:10px;background:#0b1220"></video>
  <div id="bs" style="margin-top:8px">Waiting for permission...</div>
</div>
<script>
const v = document.getElementById('bv');
const s = document.getElementById('bs');
const c = document.createElement('canvas');
const ctx = c.getContext('2d');
let busy = false;
async function start() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({video: {width: 640, height: 480}});
    v.srcObject = stream;
    s.textContent = 'Browser camera is sending frames to the dashboard.';
    setInterval(grab, 120);
  } catch (e) {
    s.textContent = 'The browser blocked the camera (' + e.name + '). Allow the camera in '
                  + 'the address bar, then reload the page.';
  }
}
function grab() {
  if (busy || !v.videoWidth) return;
  busy = true;
  c.width = v.videoWidth;
  c.height = v.videoHeight;
  ctx.drawImage(v, 0, 0);
  c.toBlob(function (blob) {
    if (!blob) { busy = false; return; }
    fetch('http://127.0.0.1:__PORT__/push', {method: 'POST', body: blob, mode: 'no-cors'})
      .catch(function () { s.textContent = 'The dashboard stopped receiving frames.'; })
      .finally(function () { busy = false; });
  }, 'image/jpeg', 0.75);
}
start();
</script>
"""


def browser_capture(worker):
    """Ask the browser for its own camera and push the frames to the local server."""
    port = get_stream(worker)
    if not port:
        st.error("Could not start the local frame receiver on 127.0.0.1.")
        return
    components.html(BROWSER_CAPTURE.replace("__PORT__", str(port)), height=235)


def get_stream(worker):
    """The local video stream for this camera, started once per worker."""
    key = "stream_{}".format(id(worker))
    server = st.session_state.get(key)
    if server is None:
        server = live_camera.StreamServer(worker)
        try:
            server.start()
        except OSError:
            return None
        st.session_state[key] = server
    return server.port


def camera_source():
    """Camera number from the sidebar, or a video file when FACE_CAMERA points at one."""
    override = os.environ.get("FACE_CAMERA")
    if override:
        return int(override) if override.isdigit() else override
    return st.session_state.get("camera_index", 0)


def worker_key(source, backend: str = "auto", mode: str = "opencv") -> str:
    return "worker_{}_{}_{}".format(source, backend, mode)


def get_worker(source, backend: str = "auto", mode: str = "opencv"):
    """One camera thread per source, backend and mode, kept across reruns."""
    key = worker_key(source, backend, mode)
    worker = st.session_state.get(key)
    if worker is None:
        for name, value in list(st.session_state.items()):
            if name.startswith("worker_") and hasattr(value, "stop"):
                value.stop()
        if mode == "browser":
            worker = live_camera.BrowserWorker()
        else:
            try:
                worker = live_camera.CameraWorker(source, backend=backend)
            except TypeError:      # an older live_camera.py without the backend argument
                worker = live_camera.CameraWorker(source)
        st.session_state[key] = worker
    return worker


@st.fragment(run_every=2)
def live_panel(proc, allow_duplicate: bool):
    """Side panel that refreshes every two seconds without reloading the page."""
    snap = proc.snapshot() if hasattr(proc, "snapshot") else {}
    present, total = fe.today_summary()
    kpi_grid([("Present today", present, "marked so far"),
              ("People in dataset", total, "known faces")], columns=2)

    st.markdown('<div class="fr-cardchip"><span class="fr-section-title">Recently seen</span>'
                '</div>', unsafe_allow_html=True)
    recent = snap.get("recent") or {}
    if recent:
        ordered = sorted(recent.items(), key=lambda kv: kv[1]["last"], reverse=True)
        rows = []
        for name, info in ordered[:6]:
            when = time.strftime("%H:%M:%S", time.localtime(info["last"]))
            rows.append(
                f'<div class="fr-row"><span class="fr-name">{_html.escape(name)}</span>'
                f'{chip("present", "ok")}'
                f'<span class="fr-meta">{when} · {info["dist"]:.0f}</span></div>')
        st.markdown("".join(rows), unsafe_allow_html=True)
    else:
        st.caption("Nobody has appeared yet.")

    st.divider()
    st.markdown('<div class="fr-cardchip"><span class="fr-section-title">New people?</span>'
                '</div>', unsafe_allow_html=True)
    unknowns = snap.get("unknowns") or []
    if not unknowns:
        st.caption("Any unknown face shows up here, one card each, so you can name it.")
    else:
        waiting = len(unknowns)
        st.caption(f"{waiting} new face{'s' if waiting != 1 else ''} waiting just below. "
                   "Type a name there and press Enter.")
    # The name boxes below are not rebuilt on this timer, because a box that is
    # re-created while you type loses the text. When new faces arrive, this button
    # pulls them in on your word instead of doing it behind your back.
    face_ids = tuple(sorted(entry["id"] for entry in unknowns))
    if unknowns and st.session_state.get("unknown_ids") != face_ids:
        if not st.session_state.get("unknown_ids"):
            # nothing is on screen yet, so nothing can be lost: bring the first batch in
            st.session_state["unknown_ids"] = face_ids
            st.rerun(scope="app")
        elif st.button("Show the new faces", key="show_new_faces", type="primary"):
            st.session_state["unknown_ids"] = face_ids
            st.rerun(scope="app")


def new_face_cards(proc, allow_duplicate: bool) -> None:
    """One form per unknown face, outside the auto-refreshing panel.

    A text box that is re-created every couple of seconds loses focus and its value, so
    these live here and only the panel above refreshes on a timer. Each card is a form:
    typing does not rerun anything, and Enter or the button submits.
    """
    snap = proc.snapshot() if hasattr(proc, "snapshot") else {}
    unknowns = snap.get("unknowns") or []
    if not unknowns:
        return
    for entry in unknowns:
        bgr = fe.decode_image(entry["png"])
        if bgr is None:
            continue
        uid = entry["id"]
        key = f"live_name_{uid}"
        st.session_state.setdefault(key, "")
        with st.container(border=True):
            ci, cf = st.columns([1, 2.2])
            ci.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), width=104)
            with cf:
                st.markdown('<div class="fr-cardchip">' + chip("New face", "new")
                            + f'<span class="fr-meta">distance {entry["dist"]:.0f}</span></div>',
                            unsafe_allow_html=True)
                with st.form(key=f"newface_{uid}", clear_on_submit=False, border=False):
                    nm = st.text_input("Name", key=key, placeholder="Type the name")
                    sid = st.text_input("Student ID", key=f"live_sid_{uid}",
                                        placeholder="e.g. 20231234")
                    fa, fb = st.columns(2)
                    fac = fa.text_input("Faculty (optional)", key=f"live_fac_{uid}",
                                        placeholder="from session settings")
                    maj = fb.text_input("Major (optional)", key=f"live_maj_{uid}",
                                        placeholder="from session settings")
                    fc, fd = st.columns(2)
                    sec = fc.text_input("Section (optional)", key=f"live_sec_{uid}",
                                        placeholder="e.g. A2")
                    grp = fd.text_input("Group (optional)", key=f"live_grp_{uid}",
                                        placeholder="e.g. G1")
                    lvl = st.text_input("Level (optional)", key=f"live_lvl_{uid}",
                                        placeholder="e.g. 3")
                    submitted = st.form_submit_button("Add and mark present",
                                                      type="primary")
                if st.button("Not this person", key=f"skip_{uid}"):
                    proc.dismiss_unknown(uid)
                    st.rerun(scope="app")
                if submitted:
                    clean = fe.sanitize_name(nm)
                    if not clean:
                        st.error("Type the name first.")
                    elif not sid.strip():
                        st.error("Type the student ID first.")
                    else:
                        fe.set_person_details(clean, {"student_id": sid, "faculty": fac,
                                                      "major": maj, "section": sec,
                                                      "group": grp, "level": lvl})
                        fe.save_face_crop(clean, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
                        fe.mark_attendance(clean, None, "live camera", allow_duplicate)
                        proc.take_unknown(uid)
                        for leftover in (key, f"live_sid_{uid}", f"live_fac_{uid}",
                                         f"live_maj_{uid}", f"live_sec_{uid}",
                                         f"live_grp_{uid}", f"live_lvl_{uid}"):
                            st.session_state.pop(leftover, None)
                        get_model.clear()
                        st.rerun(scope="app")


@st.fragment(run_every=2)
def metrics_row():
    """The top numbers refresh on their own while the camera keeps running."""
    show_metrics()


def _clock(value) -> dt.time:
    """A saved "HH:MM" string as a time widget value."""
    try:
        hour, minute = (int(part) for part in str(value or "09:00").split(":")[:2])
        return dt.time(hour=hour, minute=minute)
    except (TypeError, ValueError):
        return dt.time(hour=9, minute=0)


def session_settings_panel() -> None:
    """Course and session details, set once and used by every student and every row."""
    saved = fe.get_session()
    with st.expander("Session settings: course, faculty, lecture and the late rule",
                     expanded=not saved):
        c1, c2, c3 = st.columns(3)
        faculty = c1.text_input("Faculty", value=saved.get("faculty", ""), key="sess_faculty",
                                placeholder="e.g. Faculty of Engineering")
        major = c2.text_input("Major", value=saved.get("major", ""), key="sess_major",
                              placeholder="e.g. Computer Engineering")
        course = c3.text_input("Course code", value=saved.get("course_code", ""),
                               key="sess_course", placeholder="e.g. CSE312")
        d1, d2, d3 = st.columns(3)
        lecture = d1.text_input("Lecture number", value=saved.get("lecture_number", ""),
                                key="sess_lecture", placeholder="e.g. 7")
        start = d2.time_input("Session start", value=_clock(saved.get("start")),
                              key="sess_start", step=300)
        late = d3.number_input("Late after (minutes)", min_value=0, max_value=180,
                               value=int(float(saved.get("late_after") or 15)), step=5,
                               key="sess_late")
        st.caption("These fill every new student and every attendance row, so you never "
                   "retype them. A student's own value wins over these.")
    settings = {"faculty": faculty.strip(), "major": major.strip(),
                "course_code": course.strip(), "lecture_number": lecture.strip(),
                "start": start.strftime("%H:%M"), "late_after": str(int(late))}
    if settings != saved:
        fe.set_session(settings)


def page_dashboard(threshold: float, auto_mark: bool, allow_duplicate: bool,
                   backend: str = "auto", mode: str = "opencv"):
    people, model, names = model_state()

    source = camera_source() if mode == "opencv" else "browser"
    worker_early = st.session_state.get(worker_key(source, backend, mode))
    running = bool(getattr(worker_early, "running", False))
    hero("Face Recognition Attendance",
         "Leave the camera running: any face it sees is recognized and marked present "
         "automatically. An unknown face appears on the side so you can add it by name.",
         chips=[chip("Camera running", dot=True) if running
                else chip("Camera stopped")])
    session_settings_panel()
    metrics_row()   # its own fragment, so the numbers stay current while the camera runs

    if not people:
        st.info("The dataset is empty, so nobody can be recognized yet. Either run "
                "**make_sample_dataset.py** in this folder (it writes five sample people), "
                "or go to **Manage people** and add the first person with the camera or a "
                "photo.")

    st.write("")
    col_cam, col_live = st.columns([1.4, 1], gap="large")

    worker = get_worker(source, backend, mode)
    worker.update_model(model, names, threshold, auto_mark)

    with col_cam:
        section("1", "Live camera")
        row = st.columns([1, 3])
        if not worker.running:
            if row[0].button("START", type="primary", key="cam_start"):
                if not worker.start():
                    st.session_state["camera_error"] = worker.error
                else:
                    st.session_state.pop("camera_error", None)
                st.rerun()
        else:
            if row[0].button("STOP", key="cam_stop"):
                worker.stop()
                st.rerun()
        row[1].caption("Source: {}".format(
            "this page's camera" if mode == "browser" else worker.source))
        if st.session_state.get("camera_error") and not worker.running:
            st.error(st.session_state["camera_error"])
        if mode == "browser" and worker.running:
            browser_capture(worker)
        video_panel(worker)
        st.caption("Press START once and leave it running. A recognized face is marked "
                   "present automatically, with no buttons.")

    with col_live:
        section("2", "Happening now")
        if not worker.running:
            st.info("Press START to open the camera.")
        else:
            live_panel(worker, allow_duplicate)
            new_face_cards(worker, allow_duplicate)

    with st.expander("Or test with a photo from your device (no camera)"):
        up = st.file_uploader("Choose a photo", type=[e.lstrip(".") for e in fe.IMAGE_EXTS],
                              key="up", label_visibility="collapsed")
        if up is not None:
            st.session_state["shot"] = ("uploaded photo", up.getvalue())
        current = st.session_state.get("shot")
        if current:
            render_results(current, model, names, threshold, auto_mark, allow_duplicate)
            if st.button("Clear current photo", key="clear_shot"):
                st.session_state.pop("shot", None)
                st.rerun()
        else:
            st.caption("Upload a photo with one or more faces and the dashboard runs "
                       "the same pipeline on it.")



# ------------------------------------------------------------------ manage
def _shot_list() -> list[dict]:
    """The photos collected for the person being added, kept across reruns."""
    return st.session_state.setdefault("new_person_shots", [])


def _add_shot(blob: bytes, source: str) -> bool:
    """Add one photo to that list unless it is already there."""
    shots = _shot_list()
    if any(item["blob"] == blob for item in shots):
        return False
    seq = int(st.session_state.get("shot_seq", 0)) + 1
    st.session_state["shot_seq"] = seq
    shots.append({"id": seq, "blob": blob, "source": source})
    return True


def _live_worker():
    """The camera worker, when one is already running on this page."""
    for value in st.session_state.values():
        if hasattr(value, "snapshot") and getattr(value, "running", False):
            return value
    return None


def _capture_quality(frame) -> tuple[bool, str]:
    """Exactly one face, sharp and roughly centred, or the reason it is not usable."""
    boxes, faces = fe.prepare(frame)
    if not boxes:
        return False, "no face in the picture"
    if len(boxes) > 1:
        return False, "more than one face in the picture"
    x, y, w, h = boxes[0]
    height, width = frame.shape[:2]
    cx, cy = x + w / 2.0, y + h / 2.0
    if not (0.15 * width < cx < 0.85 * width and 0.10 * height < cy < 0.90 * height):
        return False, "move a little towards the middle"
    sharpness = float(cv2.Laplacian(faces[0], cv2.CV_64F).var())
    if sharpness < 45.0:
        return False, "hold still, the picture is soft"
    return True, ""


def _shot_preview(container, width: int = 110) -> None:
    """The strip of photos collected so far, newest last."""
    shots = _shot_list()
    with container:
        with st.container(key="fr_scroll_auto"):
            columns = st.columns(max(len(shots), 1))   # one row, scrolls sideways
            for index, item in enumerate(shots):
                image = fe.decode_image(item["blob"])
                if image is not None:
                    columns[index].image(
                        cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width=width)


def auto_capture(live, target: int = 10) -> None:
    """Take the shots by itself: one every 0.6 s while exactly one face is in view."""
    progress = st.progress(0.0, text=f"0 of {target}")
    preview = st.empty()
    note = st.empty()
    taken = 0
    shown = -1
    last_note = ""
    deadline = time.time() + 16.0
    while taken < target and time.time() < deadline:
        started = time.time()
        jpeg = live.snapshot().get("jpeg")
        frame = fe.decode_image(jpeg) if jpeg else None
        if frame is not None:
            usable, reason = _capture_quality(frame)
            if usable:
                if _add_shot(jpeg, "auto"):
                    taken += 1
                message = "Got it. Keep turning your head slowly."
            else:
                message = f"Waiting: {reason}."
            if message != last_note:
                note.caption(message)
                last_note = message
        if taken != shown:                       # the counter is cheap, the grid is not
            progress.progress(min(taken / float(target), 1.0), text=f"{taken} of {target}")
            if shown < 0 or taken == target or taken % 3 == 0:
                _shot_preview(preview, width=96)
            shown = taken
        time.sleep(max(0.05, 0.6 - (time.time() - started)))
    if taken:
        st.session_state["flash"] = (f"Captured {taken} photo(s). Check the strip, then press Save person.")
    st.rerun()


def page_manage():
    people, model, names = model_state()
    hero("Manage people",
         "Add people and their photos here, or remove someone you no longer need. "
         "Any change retrains the model automatically.")

    flash = st.session_state.pop("flash", "")
    if flash:
        st.success(flash)
    st.subheader("Add a person")
    st.caption("Fill the details once, then take or upload as many photos as you like. "
               "Front, side and angled shots all help, and they are saved together under "
               "this one person.")

    d1, d2, d3 = st.columns(3)
    name = d1.text_input("Name (required)", key="np_name", placeholder="e.g. Ahmed Mohamed")
    m_sid = d2.text_input("Student ID", key="np_sid", placeholder="e.g. 20231234")
    m_sec = d3.text_input("Section (optional)", key="np_sec", placeholder="e.g. A2")
    d4, d5, d6, d7 = st.columns(4)
    m_grp = d4.text_input("Group (optional)", key="np_grp", placeholder="e.g. G1")
    m_fac = d5.text_input("Faculty (optional)", key="np_fac", placeholder="from session settings")
    m_maj = d6.text_input("Major (optional)", key="np_maj", placeholder="from session settings")
    m_lvl = d7.text_input("Level (optional)", key="np_lvl", placeholder="e.g. 3")

    live = _live_worker()
    if live is not None:
        st.markdown("**Auto capture**")
        st.caption("Press the button and turn your head slowly left and right. It takes "
                   "up to 10 photos by itself, about one every half second, only while "
                   "exactly one face is in the picture, and stops on its own.")
        if st.button("Start auto capture", type="primary", key="auto_capture"):
            auto_capture(live)
    else:
        st.info("To capture photos from the camera, start the camera on the Dashboard "
                "first. You can also take one photo or upload files below.")
    c_cam, c_up = st.columns(2)
    with c_cam:
        round_key = st.session_state.get("cap_round", 0)
        shot = st.camera_input("Or take a photo here", key=f"cap_{round_key}")
        if shot is not None and _add_shot(shot.getvalue(), "camera"):
            st.session_state["cap_round"] = round_key + 1
            st.rerun()
    with c_up:
        ups = st.file_uploader("Or upload photos (several at once)",
                               type=[e.lstrip(".") for e in fe.IMAGE_EXTS],
                               accept_multiple_files=True, key="np_ups")
        if ups:
            fresh = sum(1 for f in ups if _add_shot(f.getvalue(), "upload"))
            if fresh:
                st.rerun()

    shots = _shot_list()
    if shots:
        st.markdown(f"**{len(shots)} photo(s) ready for this person**")
        with st.container(key="fr_scroll_panel"):
            cols = st.columns(max(len(shots), 1))    # one row, scrolls sideways
            for index, item in enumerate(list(shots)):
                column = cols[index]
                preview = fe.decode_image(item["blob"])
                if preview is not None:
                    column.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), width=96)
                column.caption(item["source"])
                if column.button("Remove", key=f"rm_shot_{item['id']}"):
                    shots.remove(item)
                    st.rerun()
    else:
        st.caption("No photos yet. Take one or upload some, and they line up here.")

    clean = fe.sanitize_name(name)
    if clean and clean in people:
        st.info(f"**{clean}** is already in the dataset with {len(people[clean])} photo(s). "
                "Saving adds these photos to that person, not a new entry.")
    save_label = f"Add photos to {clean}" if clean and clean in people else "Save person"
    save_col, clear_col = st.columns([1, 1])
    if save_col.button(save_label, type="primary", key="save_person"):
        if not clean:
            st.error("Type the name first.")
        elif not shots:
            st.error("Take or upload at least one photo first.")
        else:
            added, failed = 0, 0
            for item in list(shots):
                image = fe.decode_image(item["blob"])
                if image is None:
                    failed += 1
                    continue
                try:
                    fe.add_person_photo(clean, image)
                    added += 1
                except ValueError:
                    failed += 1
            fe.set_person_details(clean, {"student_id": m_sid, "faculty": m_fac,
                                          "major": m_maj, "section": m_sec,
                                          "group": m_grp, "level": m_lvl})
            get_model.clear()
            get_calibration.clear()
            st.session_state["new_person_shots"] = []
            st.session_state["cap_round"] = st.session_state.get("cap_round", 0) + 1
            for field in ("np_name", "np_sid", "np_sec", "np_grp", "np_fac", "np_maj",
                          "np_lvl"):
                st.session_state.pop(field, None)
            message = ""
            if added:
                message = (f"Saved {added} photo(s) for {clean}. Press Retrain once in the "
                           "sidebar to include them.")
            if failed:
                message += f" {failed} photo(s) had no clear face and were skipped."
            st.session_state["flash"] = message.strip()
            st.rerun()
    if clear_col.button("Start over", key="clear_shots"):
        st.session_state["new_person_shots"] = []
        st.session_state["cap_round"] = st.session_state.get("cap_round", 0) + 1
        st.rerun()

    st.divider()
    st.subheader(f"People in the dataset ({len(people)})")
    if not people:
        st.info("Nobody in the dataset yet.")
        return

    for person, paths in people.items():
        with st.container(border=True):
            c1, c3 = st.columns([5, 1.4])
            with c1:
                st.markdown(f"### {person}")
                oldest = dt.date.fromtimestamp(min(os.path.getmtime(p) for p in paths))
                st.caption(f"{len(paths)} photo(s), first one added {oldest}")
            with c3:
                confirm = st.checkbox("Sure", key=f"conf_{person}")
                if st.button("Delete person", key=f"del_{person}", disabled=not confirm):
                    fe.delete_person(person)
                    get_model.clear()
                    st.rerun()
            scroll_key = "fr_scroll_p_" + "".join(
                ch if ch.isalnum() else "_" for ch in person)
            with st.container(key=scroll_key):
                columns = st.columns(max(len(paths), 1))  # one row, scrolls sideways
                for index, path in enumerate(paths):
                    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        columns[index].image(gray_to_rgb(img), width=96)


# ------------------------------------------------------------------ records
def page_records():
    hero("Attendance records",
         "Every mark the dashboard made, saved as a CSV and as an Excel workbook.")
    rows = fe.read_attendance()
    if not rows:
        st.info("No attendance records yet.")
        return

    df = pd.DataFrame(rows)
    dates = sorted(df["Date"].unique(), reverse=True)
    choice = st.selectbox("Filter by date", ["All days"] + dates)
    view = df if choice == "All days" else df[df["Date"] == choice]

    st.dataframe(view, width="stretch", hide_index=True)
    st.caption(f"{len(view)} record(s), today: {len(df[df['Date'] == dt.date.today().isoformat()])}")

    c1, c2 = st.columns(2)
    c1.download_button("Download CSV", view.to_csv(index=False).encode("utf-8-sig"),
                       file_name="attendance.csv", mime="text/csv", key="dl_att")
    if os.path.exists(fe.ATTENDANCE_XLSX):
        with open(fe.ATTENDANCE_XLSX, "rb") as fh:
            c2.download_button("Download Excel", fh.read(),
                               file_name="attendance.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               key="dl_xlsx")
    st.caption("Both files live in the attendance folder. The Excel workbook holds names only, "
               "no photos.")

    st.divider()
    with st.expander("Clear all records"):
        sure = st.checkbox("I am sure I want to clear every record", key="sure_clear")
        if st.button("Clear all records", disabled=not sure, key="clear_att"):
            fe.clear_attendance()
            st.rerun()


# ------------------------------------------------------------------ how it works
def page_explain():
    hero("How it works",
         "For the report and the defence: the pipeline, the threshold, and what this method can "
         "and cannot do.")
    st.markdown("""
The dashboard is a clear Pattern Recognition pipeline, and every step has a reason.

### 1. Detection: Haar Cascade
The face is found with OpenCV's `haarcascade_frontalface_default.xml`.
The detector works on **Haar-like features**: rectangles that measure the difference in
brightness between one region and the region beside it (an eye is darker than a cheek).
**AdaBoost** then selects the strongest features, and a **cascade** arranges them in stages
so most of the image is rejected quickly.

### 2. Preprocessing
- Crop the face with a 10% margin.
- Convert to grayscale (colour does not help recognition, texture and shape do).
- Resize to **200x200** so every sample has the same dimensions.
- `equalizeHist` to normalize contrast and lighting.

### 3. Description: LBPH
Every face is described by **Local Binary Patterns Histograms**:
- Split the image into a **8x8** grid of cells.
- Compare each pixel with its 8 neighbours: 1 if the neighbour is brighter, 0 otherwise,
  which gives a number from 0 to 255.
- Build a **histogram** of those numbers in every cell.
- Concatenate the histograms into one feature vector: the face signature.

LBP is robust to small lighting changes and captures texture (skin detail and edges).

### 4. Matching: nearest neighbour
For a new face we compute the **Chi-square distance** to every training sample and take
the closest one:
""")
    st.latex(r"D(I_1, I_2) = \sum_{i} \frac{(H_1(i) - H_2(i))^2}{H_1(i) + H_2(i)}")
    st.markdown("""
- If the closest distance is **below the threshold** the person is **known**.
- If it is above, the person is **new**, and the dashboard asks for a name and adds them.

### 5. Choosing the threshold from the data
The threshold is not a guess. At start-up the app measures two kinds of distance on the
dataset itself, using the same recogniser:

- **same person**: hide one photo of a person, train on the rest, and see where that photo
  lands. Its distance to its own person is a *genuine* distance.
- **different people**: train without a person entirely, then see where that person's
  photos land. Their distance to the nearest other person is an *impostor* distance.

The app then picks the value that gets the most of those tests right, and starts the slider
there. The two ranges are shown in the sidebar; when they overlap, the app says so, because
that means the dataset is too thin to separate people cleanly (three photos per person is
the minimum, five or more is better). A person with a single photo cannot produce a
same-person distance, since nothing of theirs is left to compare against, so their photo
only counts on the different-people side.

The slider is still there: move it to override the automatic value for the session, for
example lower it if the model confuses two people, or raise it if it refuses someone who is
already in the dataset.

### 5. Data augmentation
Every training photo produces extra copies: small shifts, a 6% zoom in or out, and
plus or minus 12 brightness levels. That keeps the model from being too sensitive to
small changes in position or lighting.

### 6. Live video
The camera feed is processed one frame out of two inside a separate thread, so the video
keeps moving while recognition runs. Known faces are written to `attendance.csv` once per
day; unknown faces are kept as a single crop for the side panel.

### 7. Evaluation
- **Precision / Recall / F1** on a test set: photos of people in the dataset plus photos
  of people who are not.
- **Confusion matrix** between people.
- **ROC** by sweeping the threshold: a true positive is a known person recognized,
  a false positive is a new person accepted as known.
- **Response time**: detection plus recognition takes a fraction of a second per frame.
""")
    st.info("Be honest in the report: this method is right for a course project but not for a "
            "security gate, because a printed photo can fool it. The natural next step is deep "
            "learning (FaceNet or ArcFace) with liveness detection.")


# ------------------------------------------------------------------ run
def main():
    people, model, names = model_state()
    with st.sidebar:
        st.header("Settings")
        page = st.radio("Page", ["Dashboard", "Manage people", "Attendance", "How it works"],
                        label_visibility="collapsed")
        st.divider()
        calib = calibration_state()
        auto_threshold = int(round(calib["threshold"]))
        threshold = st.slider("Match threshold (distance)", 30, 130,
                              auto_threshold, step=1,
                              help="Below this the face counts as known. Lower means stricter. "
                                   "Starts at the value the dataset itself suggests.")
        if threshold == auto_threshold:
            st.caption(f"Automatic: {auto_threshold} from your dataset "
                       f"({calib['people']} people, {calib['photos']} photos).")
        else:
            st.caption(f"Manual override: {threshold}. Automatic would be {auto_threshold}.")
        with st.expander("How this number was picked"):
            calibration_notes(calib, auto_threshold)
        mode = {"This computer's camera (OpenCV)": "opencv",
                "Browser camera (this page)": "browser"}[st.selectbox(
                    "Camera source", ["This computer's camera (OpenCV)",
                                      "Browser camera (this page)"], index=0,
                    help="Use the browser option when OpenCV opens the camera but no "
                         "picture arrives. The page then asks the browser for the camera "
                         "and the dashboard recognizes those frames instead.")]
        if mode == "opencv":
            st.session_state["camera_index"] = int(st.number_input(
                "Camera number", min_value=0, max_value=5, value=0, step=1,
                help="0 is the built-in camera. Change it if the laptop has more than one."))
        backend = "auto"
        if mode == "opencv":
            backend = {"Auto": "auto", "DirectShow": "dshow",
                       "Media Foundation": "msmf", "Default": "any"}[st.selectbox(
                           "Camera backend", ["Auto", "DirectShow", "Media Foundation", "Default"],
                           index=0,
                           help="Leave it on Auto: it tries DirectShow, then Media Foundation, "
                                "then the default. Change it only if the camera does not open "
                                "or stays black.")]
        auto_mark = st.toggle("Mark attendance automatically", value=True)
        allow_duplicate = st.toggle("Allow more than one record per day", value=False)
        st.divider()
        st.caption(f"Model trained on {len(names)} people")
        if st.button("Retrain model"):
            get_model.clear()
            get_calibration.clear()
            st.rerun()
        st.caption("If recognition is off: adjust the threshold, and add two or three "
                   "photos per person.")
        st.caption(f"Build {APP_BUILD} · camera {getattr(live_camera, '__version__', '?')}"
                   f" · engine {'ok' if not any('face_engine' in p for p in build_mismatch()) else 'out of date'}"
                   " · auto capture")
        problems = build_mismatch()
        if problems:
            st.error("These files do not belong together, so the dashboard may crash: "
                     + "; ".join(problems)
                     + ". Replace app.py, face_engine.py and live_camera.py with the three "
                       "from the same download, then start the app again.")

    if page == "Dashboard":
        page_dashboard(threshold, auto_mark, allow_duplicate, backend, mode)
    elif page == "Manage people":
        page_manage()
    elif page == "Attendance":
        page_records()
    else:
        page_explain()


main()
