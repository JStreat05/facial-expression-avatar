"""Guided recording session: all 45 labeled clips, then the transitions video, in one window.

The window shows a mirrored live preview with the face box (so you can check framing and lighting),
tells you which expression, head angle and lighting comes next, counts down, records 10 s, and moves on.
Files are saved exactly like record_webcam.py, into data/webcam/<person>/.

    python scripts/record_session.py --person nissi

Keys (click the window first so it gets them):
    SPACE  start the next clip / continue        R  redo the clip you just recorded
    S      skip this clip                        Q  quit (progress is kept)
Quitting is safe: run the same command again and it picks up at the first clip not yet recorded.
"""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer import CLASSES  # noqa: E402
from fer.webcam import LIGHTING, POSES  # noqa: E402

LIGHT_HELP = {"bright": "Face a window or lamp so your face is evenly lit.",
              "dim": "Turn the room lights off or low (mostly screen glow).",
              "side": "One lamp or window off to ONE side, other lights off."}
POSE_HELP = {"center": "look straight at the camera",
             "left": "turn your head a little to YOUR left",
             "right": "turn your head a little to YOUR right"}
EXPR_HELP = {"happy": "smile", "sad": "frown, inner eyebrows up", "angry": "brows down and together, lips pressed",
             "surprised": "brows up, eyes wide, mouth open", "neutral": "relaxed face"}
KEYS = "  ".join(f"{i + 1} {c}" for i, c in enumerate(CLASSES))   # 1 angry  2 happy  3 neutral ...
DISPLAY_W = 960
WHITE, RED, GREEN, YELLOW = (255, 255, 255), (60, 60, 235), (90, 210, 90), (60, 215, 255)


def text(img, s, org, scale=0.7, color=WHITE, thick=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


class Session:
    def __init__(self, camera, show_face=True):
        self.cap = cv2.VideoCapture(int(camera) if str(camera).isdigit() else camera)
        ok, frame = self.cap.read() if self.cap.isOpened() else (False, None)
        if not ok:
            sys.exit("Could not open the camera. On a Mac: System Settings > Privacy & Security > Camera, "
                     "allow the app you started this from (for example Terminal), then try again.")
        self.h, self.w = frame.shape[:2]
        self.k = DISPLAY_W / self.w            # the preview is drawn at a fixed width so text fits
        self.dw, self.dh = DISPLAY_W, round(self.h * self.k)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.detector = None
        if show_face:
            try:
                from fer.detect import FaceDetector
                self.detector = FaceDetector()
            except Exception as e:  # the recording still works without the face box
                print(f"(face box disabled: {e})")
        self.window = "Recording session - click here, then use the keys"

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            sys.exit("The camera stopped sending frames.")
        return frame

    def show(self, frame, lines, footer="", big=None, recording=False):
        """Mirrored preview + text. Returns the key pressed (or -1)."""
        view = cv2.resize(cv2.flip(frame, 1), (self.dw, self.dh))
        if self.detector is not None:
            box = self.detector.largest_face(frame)
            if box:
                x, y, bw, bh = (round(v * self.k) for v in box)
                cv2.rectangle(view, (self.dw - x - bw, y), (self.dw - x, y + bh), GREEN, 2)
            else:
                text(view, "no face found - move into the light / closer", (20, self.dh - 60), 0.7, RED)
        bar = view.copy()
        cv2.rectangle(bar, (0, 0), (self.dw, 34 + 30 * len(lines)), (0, 0, 0), -1)
        view = cv2.addWeighted(bar, 0.55, view, 0.45, 0)
        for i, (s, scale, color) in enumerate(lines):
            text(view, s, (16, 34 + 30 * i), scale, color)
        if recording:
            cv2.circle(view, (self.dw - 30, 30), 12, RED, -1)
        if big:
            size = cv2.getTextSize(big, cv2.FONT_HERSHEY_SIMPLEX, 4, 8)[0]
            text(view, big, (self.dw - size[0] - 40, (self.dh + size[1]) // 2), 4, YELLOW, 8)
        if footer:
            text(view, footer, (16, self.dh - 20), 0.6, WHITE, 1)
        cv2.imshow(self.window, view)
        return cv2.waitKey(1) & 0xFF

    def wait_for(self, lines, footer, keys):
        """Show live preview until one of `keys` is pressed; returns it."""
        while True:
            k = self.show(self.read(), lines, footer)
            if k != 255 and chr(k).lower() in keys:
                return chr(k).lower()

    def countdown(self, lines, seconds=3):
        for n in range(seconds, 0, -1):
            end = time.time() + 1
            while time.time() < end:
                if self.show(self.read(), lines, big=str(n)) in (ord("q"), ord("Q")):
                    return False
        return True

    def record(self, path: Path, seconds: float, lines) -> bool:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (self.w, self.h))
        start, n = time.time(), 0
        while (elapsed := time.time() - start) < seconds:
            frame = self.read()
            writer.write(frame)
            n += 1
            rec = [(f"RECORDING  {seconds - elapsed:4.1f} s left", 0.8, RED)] + lines
            if self.show(frame, rec, "hold the expression until the red dot goes away", recording=True) in (ord("q"), ord("Q")):
                writer.release()
                path.unlink(missing_ok=True)
                return False
        writer.release()
        elapsed = time.time() - start
        write_meta(path, n, elapsed, self.fps)
        return True

    def close(self):
        self.cap.release()
        if self.detector is not None:
            self.detector.close()
        cv2.destroyAllWindows()


def write_meta(video: Path, frames: int, seconds: float, nominal_fps: float):
    meta = {"frames": frames, "seconds": seconds, "effective_fps": frames / seconds if seconds else None,
            "nominal_fps": nominal_fps}
    video.with_name(video.stem + "_meta.json").write_text(json.dumps(meta, indent=2))


def clip_path(out: Path, person, light, pose, expr) -> Path:
    return out / f"{person}_{expr}_{light}_{pose}.mp4"


def is_done(p: Path) -> bool:
    return p.exists() and p.with_name(p.stem + "_meta.json").exists()


def remove_clip(p: Path):
    p.unlink(missing_ok=True)
    p.with_name(p.stem + "_meta.json").unlink(missing_ok=True)


def run_clips(s: Session, out: Path, person: str, seconds: float, countdown: int) -> bool:
    """Returns False if the person quit."""
    plan = [(li, po, ex) for li in LIGHTING for po in POSES for ex in CLASSES]
    i, last, light_ready = 0, None, None
    while i < len(plan):
        light, pose, expr = plan[i]
        path = clip_path(out, person, light, pose, expr)
        if is_done(path):
            i += 1
            continue
        if light != light_ready:
            key = s.wait_for([(f"LIGHTING: {light.upper()}", 1.0, YELLOW), (LIGHT_HELP[light], 0.7, WHITE),
                              ("Check there is a green box on your face, then press SPACE.", 0.65, WHITE)],
                             "SPACE continue   Q quit", " q")
            if key == "q":
                return False
            light_ready = light
        done = sum(is_done(clip_path(out, person, *c)) for c in plan)
        lines = [(f"Next: {expr.upper()}  ({EXPR_HELP[expr]})", 1.0, YELLOW),
                 (f"Head: {POSE_HELP[pose]}     Light: {light}", 0.7, WHITE),
                 (f"Clip {done + 1} of {len(plan)}. Get into the expression, then press SPACE.", 0.65, WHITE)]
        footer = "SPACE record    R redo last clip    S skip    Q quit (progress is saved)"
        key = s.wait_for(lines, footer, " rsq")
        if key == "q":
            return False
        if key == "s":
            i += 1
            continue
        if key == "r":
            if last is not None:
                remove_clip(clip_path(out, person, *plan[last]))
                i, light_ready = last, plan[last][0]
            continue
        rec_lines = [(f"{expr.upper()}  |  {POSE_HELP[pose]}  |  {light}", 0.7, YELLOW)]
        if not s.countdown(rec_lines, countdown):
            continue
        if s.record(path, seconds, rec_lines):
            last = i
            i += 1
    return True


def run_transitions(s: Session, out: Path, person: str, countdown: int):
    key = s.wait_for([("LAST STEP: TRANSITIONS VIDEO (1-2 minutes)", 0.9, YELLOW),
                      ("Bright light, look at the camera.", 0.65, WHITE),
                      ("Press a number the moment you START each new expression:", 0.65, WHITE),
                      (KEYS, 0.65, WHITE),
                      ("Follow the 'next' hints, hold each 5-8 s. Press Q after 1-2 minutes.", 0.65, WHITE)],
                     "SPACE start   Q skip for now", " q")
    if key == "q":
        return
    if not s.countdown([("Press the number for your first expression right away", 0.7, YELLOW)], countdown):
        return
    name = f"{person}_transitions_{int(time.time())}"
    path = out / f"{name}.mp4"
    order = CLASSES * 3
    random.shuffle(order)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), s.fps, (s.w, s.h))
    marks, current, n, start = [], None, 0, time.time()
    while True:
        frame = s.read()
        writer.write(frame)
        elapsed = time.time() - start
        nxt = next((c for c in order if c != current), CLASSES[0])
        status = ("press the number for your FIRST expression" if current is None
                  else f"now: {current}   -   next: {nxt.upper()} (key {CLASSES.index(nxt) + 1})")
        k = s.show(frame, [(f"RECORDING  {int(elapsed) // 60}:{int(elapsed) % 60:02d}", 0.8, RED),
                           (status, 0.75, YELLOW), (KEYS, 0.6, WHITE)],
                   "hold each expression 5-8 s   |   Q finish (after 1-2 min)", recording=True)
        if ord("1") <= k <= ord(str(len(CLASSES))):
            current = CLASSES[k - ord("1")]
            marks.append((n, current))
            if current in order:
                order.remove(current)
            if not order:
                order = CLASSES * 2
                random.shuffle(order)
        elif k in (ord("q"), ord("Q")):
            break
        n += 1
    writer.release()
    seconds = time.time() - start
    write_meta(path, n, seconds, s.fps)
    with open(out / f"{name}_marks.csv", "w", newline="") as f:
        csv.writer(f).writerows([("frame", "expression"), *marks])
    print(f"transitions: {seconds:.0f} s, {len(marks)} expression changes marked -> {path}")
    if seconds < 60 or len(marks) < 8:
        print("  that is short; consider recording it again (aim for 1-2 min and 10+ changes)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True, help="your first name, lowercase")
    ap.add_argument("--camera", default="0")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--countdown", type=int, default=3)
    ap.add_argument("--out", default="data/webcam")
    ap.add_argument("--transitions-only", action="store_true", help="record (another) transitions video")
    ap.add_argument("--no-face-box", action="store_true")
    args = ap.parse_args(argv)

    person = args.person.strip().lower().replace(" ", "_")
    out = Path(args.out) / person
    out.mkdir(parents=True, exist_ok=True)
    s = Session(args.camera, show_face=not args.no_face_box)
    try:
        finished = args.transitions_only or run_clips(s, out, person, args.seconds, args.countdown)
        has_transitions = any(out.glob(f"{person}_transitions_*_marks.csv"))
        if finished and (args.transitions_only or not has_transitions):
            run_transitions(s, out, person, args.countdown)
    finally:
        s.close()

    clips = [p for p in out.glob(f"{person}_*.mp4") if "_transitions_" not in p.name and is_done(p)]
    trans = list(out.glob(f"{person}_transitions_*_marks.csv"))
    print(f"\n{len(clips)} of 45 clips and {len(trans)} transitions video(s) in {out}")
    if len(clips) < 45:
        print("Run the same command again to record the rest.")
    elif trans:
        print(f"All done! Zip the folder {out} and upload it to the team's shared Drive folder (not GitHub).")
    return out


if __name__ == "__main__":
    main()
