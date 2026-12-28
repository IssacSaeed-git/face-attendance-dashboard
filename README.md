# Face Recognition Attendance Dashboard

A Streamlit app that takes class attendance from a live camera. It recognises the faces it has been taught against a folder of photos and marks each known person present as they appear. When it sees a face it does not know, a card opens with that photo so you can type a name and student ID, and the app saves the face into the dataset so the person is known next time.

Course project for Pattern Recognition.

## Screenshots

![The dashboard with the camera running on the sample dataset](screenshot-dashboard.png)

The dashboard running on the sample dataset, with a video file standing in for the camera. Jackie Chan's photo is recognised and marked present.

![The attendance records page](screenshot-attendance.png)

The Attendance page with one record. It reads Late because the session start was still at its default 09:00 and the mark came hours later; with the session start set to the lecture time, the same mark reads Present.


## What it does

**Live camera attendance**
- Continuous recognition from the camera, several faces at once.
- Known faces are marked automatically. By default a person gets one record per day; a sidebar toggle allows more than one.
- An unknown face opens a card with its photo, a required name and student ID, and optional faculty, major, section, group and level that start from the session settings. "Add and mark present" saves the face to the dataset, retrains, and marks the person present.
- Camera source can be the machine's own camera through OpenCV (with Auto, DirectShow, Media Foundation or default backend), or the browser's own camera for when OpenCV opens the camera but no frames arrive.
- A still photo can be uploaded on the Dashboard page to run the same detection and recognition on it.

**People and the dataset**
- `dataset/<name>/` holds one folder per person with that person's photos. Two or three photos each is enough to start; front, side and angled shots help.
- Manage people: fill in the details once, then upload photos (several at a time), take a photo with the page, or press Start auto capture and turn your head slowly. Auto capture takes up to ten photos by itself, about one every half second, only while exactly one sharp, centred face is in the picture. The strip of collected photos can be reviewed and trimmed before saving.
- A person can also be deleted, and `make_sample_dataset.py` writes five sample people with three photos each so the app can be tried before any real data exists.

**Session and status**
- Session settings: faculty, major, course code, lecture number, session start and late-after minutes. They fill every new person and every attendance row.
- A mark is recorded as Present, or as Late when it comes more than the late-after minutes after the session start.

**Records**
- `attendance/attendance.csv` and `attendance/attendance.xlsx` are written as each mark is made.
- The Attendance page filters by date and offers both files as downloads, plus a button to clear every record.
- The Excel workbook is written with the Python standard library, so it needs no extra package, and it holds names and course details only, never photos.

**Recognition**
- Detection uses YuNet through OpenCV's `FaceDetectorYN` with the bundled `face_detection_yunet_2023mar.onnx`. If that file is missing, it falls back to OpenCV's Haar cascade.
- Recognition is LBPH, implemented in `face_engine.py` with numpy, so `opencv-contrib` is not needed. Training uses the dataset photos plus small shifted, rescaled and re-lit variants of each one.
- The match threshold starts at a value calibrated from the dataset itself and can be overridden with a slider (30 to 130). The model retrains when the dataset changes.

## Install and run

You need Python and a webcam. It was developed and run on Windows with Python 3.14; `requirements.txt` leaves the package versions unpinned.

```bash
git clone https://github.com/IssacSaeed-git/face-attendance-dashboard.git
cd face-attendance-dashboard
python -m pip install -r requirements.txt
python make_sample_dataset.py     # optional: five sample people to try it with
python -m streamlit run app.py
```

Open http://localhost:8501, choose the camera source in the sidebar, and press START next to the camera once. Keep it running.

Keep `face_detection_yunet_2023mar.onnx` in the same folder as the `.py` files, since the app looks for it there.

## Using it

1. Open **Session settings** on the Dashboard and set the faculty, major, course code, lecture number, session start and late-after minutes.
2. Add the people you need under **Manage people**, or leave the dashboard to learn them as they arrive.
3. On the Dashboard, start the camera. Known faces are marked as they appear; new faces appear on the side as cards.
4. Open **Attendance** to review the records and download the CSV or Excel file.

## File layout

```
app.py                             Streamlit pages, session settings, unknown-face cards
face_engine.py                     Detection, LBPH recognition, dataset storage, CSV/Excel records
live_camera.py                     Camera thread: frames, recognition, annotations, newest JPEG
make_sample_dataset.py             Writes a five-person sample dataset
face_detection_yunet_2023mar.onnx  YuNet face detector (third-party, see below)
requirements.txt
.streamlit/config.toml             Theme colours
dataset/                           created at run time: <name>/001.jpg ... plus people.json
attendance/                        created at run time: attendance.csv, attendance.xlsx, session.json
```

## Third-party model

`face_detection_yunet_2023mar.onnx` is the YuNet face detector from [OpenCV Zoo](https://github.com/opencv/opencv_zoo) (`models/face_detection_yunet`). It is released under the MIT License, Copyright (c) 2020 Shiqi Yu, and is redistributed here under that license, reproduced in `MODEL_LICENSE.txt`. All other code in this repository is the project's own.

The sample photos that `make_sample_dataset.py` writes come from Wikimedia Commons under free licenses, and the script writes a `CREDITS.txt` listing each photo, its license and its author next to the dataset.

## Privacy

Face photos and attendance records stay on the machine that runs the app, and nothing is uploaded anywhere. `dataset/` and `attendance/` are git-ignored, so no photos from a real class end up in this repository.

## Limitations

- One camera and one lecture at a time.
- Recognition quality depends on the photos in the dataset and on lighting. Add two or three photos per person from the same camera, and adjust the threshold when it is unsure.
- LBPH recognition is a course-level method, not a verification system. There is no liveness or anti-spoofing check, so a printed photo held up to the camera is not detected as such.
- The Excel export is a single-sheet workbook written by hand, not a full spreadsheet library.
