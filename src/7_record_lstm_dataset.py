
import cv2
from pathlib import Path
from datetime import datetime

# Project and dataset paths
ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "datasets" / "raw_lstm_videos"

# Camera settings
WIDTH = 640
HEIGHT = 480
FPS = 15

alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
label_index = 0

recording = False
writer = None
video_path = None
frame_count = 0

def get_next_filename(label):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return DATASET_DIR / label / f"{label}_{timestamp}.mp4"


# Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Could not open webcam.")
    raise SystemExit

camera.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
camera.set(cv2.CAP_PROP_FPS, FPS)

print("\nISL LSTM DATASET RECORDER")
print("------------------------")
print("N = Next alphabet")
print("P = Previous alphabet")
print("R = Start recording")
print("S = Stop and save recording")
print("Q = Quit")
print("\nRecord one alphabet sign per clip.")
print("Aim for approximately 2 seconds per clip.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read webcam frame.")
        break

    frame = cv2.flip(frame, 1)
    label = alphabet[label_index]

    # Display instructions
    cv2.putText(
        frame, f"Selected Letter: {label}",
        (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
        0.9, (0, 255, 0), 2
    )

    status = "RECORDING" if recording else "READY"

    cv2.putText(
        frame, f"Status: {status}",
        (15, 75), cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (0, 0, 255) if recording else (255, 255, 0), 2
    )

    cv2.putText(
        frame, "N:Next  P:Previous  R:Record",
        (15, HEIGHT - 65), cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (255, 255, 255), 1
    )

    cv2.putText(
        frame, "S:Save/Stop  Q:Quit",
        (15, HEIGHT - 30), cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (255, 255, 255), 1
    )

    if recording:
        cv2.circle(frame, (WIDTH - 30, 30), 10, (0, 0, 255), -1)
        writer.write(frame)
        frame_count += 1

        # Automatically stop after 45 frames (about 3 seconds)
        if frame_count >= 45:
            recording = False
            saved_path = video_path
            writer.release()
            writer = None

            print(f"Saved: {saved_path}")
            print(f"Frames recorded: {frame_count}")

            video_path = None
    cv2.imshow("ISL LSTM Dataset Recorder", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    elif key == ord("n") and not recording:
        label_index = (label_index + 1) % len(alphabet)

    elif key == ord("p") and not recording:
        label_index = (label_index - 1) % len(alphabet)

    elif key == ord("r") and not recording:
        video_path = get_next_filename(label)

        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            FPS,
            (WIDTH, HEIGHT)
        )

        if writer.isOpened():
            recording = True
            frame_count = 0
            print(f"Recording letter {label}...")
        else:
            print("ERROR: Could not create video file.")
            writer.release()
            writer = None

    elif key == ord("s") and recording:
        recording = False
        writer.release()
        writer = None

        print(f"Saved: {video_path}")
        print(f"Frames recorded: {frame_count}")

        video_path = None

# Save any recording still in progress
if recording and writer is not None:
    writer.release()
    print(f"Saved: {video_path}")
    print(f"Frames recorded: {frame_count}")

camera.release()
cv2.destroyAllWindows()

print("\nRecording program closed.")
