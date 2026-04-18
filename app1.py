import os
import urllib.request
import speech_recognition as sr
import pyttsx3
from nltk.chat.util import Chat
import webbrowser as web
import cv2
import pyautogui
from time import time
from math import hypot
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import queue
from gtts import gTTS
from pygame import mixer
import threading
from tkinter import *

# ─────────────────────────────────────────────────────────────────────────────
# Landmark index constants  (BlazePose 33-point model — same numbers as old API)
# ─────────────────────────────────────────────────────────────────────────────
LEFT_EYE       = 2
RIGHT_EYE      = 5
LEFT_SHOULDER  = 11
RIGHT_SHOULDER = 12
LEFT_WRIST     = 15
RIGHT_WRIST    = 16

# Pose skeleton connections for manual drawing
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
]

# ─────────────────────────────────────────────────────────────────────────────
# Auto-download the pose landmarker model on first run
# ─────────────────────────────────────────────────────────────────────────────
_HERE       = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(_HERE, "pose_landmarker_lite.task")
MODEL_URL   = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/"
    "pose_landmarker_lite.task"
)

if not os.path.exists(MODEL_PATH):
    print("Downloading MediaPipe pose model (first run only) …")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Download complete.")

# ─────────────────────────────────────────────────────────────────────────────
# Build the PoseLandmarker in VIDEO mode (stateful tracker, fastest for webcam)
# ─────────────────────────────────────────────────────────────────────────────
_video_options = mp_vision.PoseLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=mp_vision.RunningMode.VIDEO,
    min_pose_detection_confidence=0.7,
    min_pose_presence_confidence=0.7,
    min_tracking_confidence=0.7,
)
pose_video = mp_vision.PoseLandmarker.create_from_options(_video_options)

# Monotonically-increasing timestamp base (required by VIDEO mode)
_T0_MS = int(time() * 1000)

# ─────────────────────────────────────────────────────────────────────────────
# Drawing helper  (replaces mp.solutions.drawing_utils)
# ─────────────────────────────────────────────────────────────────────────────
def draw_pose(frame, landmarks):
    """Draw skeleton + keypoints on frame in-place."""
    h, w = frame.shape[:2]
    # connections
    for s_idx, e_idx in POSE_CONNECTIONS:
        s, e = landmarks[s_idx], landmarks[e_idx]
        if s.visibility > 0.3 and e.visibility > 0.3:
            cv2.line(frame,
                     (int(s.x * w), int(s.y * h)),
                     (int(e.x * w), int(e.y * h)),
                     (49, 125, 237), 2)
    # keypoints
    for lm in landmarks:
        if lm.visibility > 0.3:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 3, (255, 255, 255), -1)

# ─────────────────────────────────────────────────────────────────────────────
# Core pose functions  (use landmark list directly, no old solutions wrapper)
# ─────────────────────────────────────────────────────────────────────────────

def detectPose(image, draw=False):
    """
    Run pose detection on a BGR frame.
    Returns (output_image, landmarks) where landmarks is a list of 33
    NormalizedLandmark objects, or None if no person was detected.
    """
    output_image = image.copy()
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    ts_ms = int(time() * 1000) - _T0_MS

    result = pose_video.detect_for_video(mp_img, ts_ms)
    landmarks = result.pose_landmarks[0] if result.pose_landmarks else None

    if landmarks and draw:
        draw_pose(output_image, landmarks)

    return output_image, landmarks


def checkLeftRight(image, landmarks, draw=False):
    """Return (output_image, 'Left' | 'Right' | 'Center')."""
    height, width = image.shape[:2]
    output_image = image.copy()
    horizontal_position = None

    # LEFT/RIGHT intentionally swapped — camera is mirrored
    left_x  = int(landmarks[RIGHT_SHOULDER].x * width)
    right_x = int(landmarks[LEFT_SHOULDER].x * width)

    if right_x <= width // 2 and left_x <= width // 2:
        horizontal_position = 'Left'
    elif right_x >= width // 2 and left_x >= width // 2:
        horizontal_position = 'Right'
    elif right_x >= width // 2 and left_x <= width // 2:
        horizontal_position = 'Center'

    if draw and horizontal_position:
        cv2.putText(output_image, horizontal_position,
                    (5, height - 10), cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 3)
        cv2.line(output_image, (width // 2, 0), (width // 2, height), (255, 255, 255), 2)

    return output_image, horizontal_position


def checkLeftRight_EYE(image, landmarks, draw=False):
    """Return (output_image, 'Left_tilt' | 'Right_tilt' | 'Center')."""
    height, width = image.shape[:2]
    output_image = image.copy()
    horizontal_position_eye = None

    right_eye_x = int(landmarks[RIGHT_EYE].x * width)
    left_eye_x  = int(landmarks[LEFT_EYE].x * width)

    if right_eye_x <= width // 2 and left_eye_x <= width // 2:
        horizontal_position_eye = 'Left_tilt'
    elif right_eye_x >= width // 2 and left_eye_x >= width // 2:
        horizontal_position_eye = 'Right_tilt'
    elif right_eye_x >= width // 2 and left_eye_x <= width // 2:
        horizontal_position_eye = 'Center'

    if draw and horizontal_position_eye:
        cv2.putText(output_image, horizontal_position_eye,
                    (5, height - 70), cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 0), 3)
        cv2.line(output_image, (width // 2, 0), (width // 2, height), (255, 255, 255), 2)

    return output_image, horizontal_position_eye


def checkHandsJoined(image, landmarks, draw=False):
    """Return (output_image, 'Hands Joined' | 'Hands Not Joined')."""
    height, width = image.shape[:2]
    output_image = image.copy()

    left_wrist  = (landmarks[LEFT_WRIST].x * width,  landmarks[LEFT_WRIST].y * height)
    right_wrist = (landmarks[RIGHT_WRIST].x * width, landmarks[RIGHT_WRIST].y * height)
    distance = int(hypot(left_wrist[0] - right_wrist[0],
                         left_wrist[1] - right_wrist[1]))

    if distance < 130:
        hand_status, color = 'Hands Joined',     (0, 255, 0)
    else:
        hand_status, color = 'Hands Not Joined', (0, 0, 255)

    if draw:
        cv2.putText(output_image, hand_status,
                    (10, 30), cv2.FONT_HERSHEY_PLAIN, 2, color, 3)
        cv2.putText(output_image, f'Distance: {distance}',
                    (10, 70), cv2.FONT_HERSHEY_PLAIN, 2, color, 3)

    return output_image, hand_status


def checkJumpCrouch(image, landmarks, MID_Y=250, draw=False):
    """Return (output_image, 'Jumping' | 'Crouching' | 'Standing')."""
    height, width = image.shape[:2]
    output_image = image.copy()

    # Swapped intentionally (mirrored)
    left_y  = int(landmarks[RIGHT_SHOULDER].y * height)
    right_y = int(landmarks[LEFT_SHOULDER].y * height)
    actual_mid_y = abs(right_y + left_y) // 2

    lower_bound = MID_Y - 20
    upper_bound = MID_Y + 100

    if actual_mid_y < lower_bound:
        posture = 'Jumping'
    elif actual_mid_y > upper_bound:
        posture = 'Crouching'
    else:
        posture = 'Standing'

    if draw:
        cv2.putText(output_image, posture,
                    (5, height - 50), cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 3)
        cv2.line(output_image, (0, MID_Y), (width, MID_Y), (255, 255, 255), 2)

    return output_image, posture


# ─────────────────────────────────────────────────────────────────────────────
# Chatbot
# ─────────────────────────────────────────────────────────────────────────────
qa_pairs = [
    ['(open|search) game',             ['I will search games for you!']],
    ['name',                           ['I am an AI Game Controller']],
    ['where are you from',             ['In the digital world']],
    ['what do you do',                 ['I am here to chat and assist you!']],
    ['clap for me',                    ['*program applauds*']],
    ['give me a (high|virtual high)',  ['*virtual high-five*']],
    ['how are you',                    ['I am doing well, thanks!']],
    ["what's up",                      ['Not much, just here to assist you!']],
    ['tell me a joke',                 ['Why did the programmer go broke? Because he used up all his cache!']],
    ['favorite game',                  ["I don't play games, but I help you play yours!"]],
    ['give me a game tip',             ['Strategize your moves in advance for better scores.']],
    ['hello',                          ['Hello! Ready to play?']],
    ['thank you',                      ['You are welcome!']],
    ['sorry',                          ['No need to apologize! How can I help?']],
    ['please',                         ['Sure! What else can I do?']],
    ['my level',                       ['You are currently on a high level. Keep going!']],
    ['my points',                      ['You have accumulated many points!']],
    ['my achievements',                ['You have achieved great things!']],
    ['(.*)',                           ['Sorry, could you say that again?']],
]

cb  = Chat(qa_pairs)
tts = pyttsx3.init()
rec = sr.Recognizer()

# ─────────────────────────────────────────────────────────────────────────────
# Game state (shared across threads)
# ─────────────────────────────────────────────────────────────────────────────
time1_camera  = 0
game_started  = False
x_pos_index   = 1
y_pos_index   = 1
MID_Y         = None
counter       = 0
num_of_frames = 5

# ─────────────────────────────────────────────────────────────────────────────
# Camera thread
# ─────────────────────────────────────────────────────────────────────────────
def camera_task():
    global game_started, x_pos_index, y_pos_index, MID_Y, counter, num_of_frames, time1_camera

    vid = cv2.VideoCapture(0)
    if not vid.isOpened():
        print("ERROR: Cannot open camera.")
        return

    try:
        while True:
            ok, frame = vid.read()
            if not ok:
                print("Error reading frame from camera.")
                continue

            frame = cv2.flip(frame, 1)
            frame_height, frame_width = frame.shape[:2]

            frame, landmarks = detectPose(frame, draw=game_started)

            if landmarks:

                if game_started:
                    # ── Left / Right movement ──────────────────────────────
                    frame, horizontal_position = checkLeftRight(frame, landmarks, draw=True)

                    if (horizontal_position == 'Left' and x_pos_index != 0) or \
                       (horizontal_position == 'Center' and x_pos_index == 2):
                        pyautogui.press('left')
                        pyautogui.press('a')
                        x_pos_index -= 1

                    elif (horizontal_position == 'Right' and x_pos_index != 2) or \
                         (horizontal_position == 'Center' and x_pos_index == 0):
                        pyautogui.press('right')
                        pyautogui.press('d')
                        x_pos_index += 1

                    # ── Head tilt (eye position) ───────────────────────────
                    frame, horizontal_position_eye = checkLeftRight_EYE(frame, landmarks, draw=True)

                    if horizontal_position_eye == 'Left_tilt':
                        pyautogui.press('z')
                    if horizontal_position_eye == 'Right_tilt':
                        pyautogui.press('x')

                else:
                    cv2.putText(frame, 'JOIN BOTH HANDS TO START THE GAME.',
                                (5, frame_height - 10),
                                cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 3)

                # ── Hand-join detection (start / pause toggle) ─────────────
                _, hand_status = checkHandsJoined(frame, landmarks)

                if hand_status == 'Hands Joined':
                    counter += 1
                    if counter == num_of_frames:
                        if not game_started:
                            game_started = True
                            left_y  = int(landmarks[RIGHT_SHOULDER].y * frame_height)
                            right_y = int(landmarks[LEFT_SHOULDER].y * frame_height)
                            MID_Y   = abs(right_y + left_y) // 2
                            pyautogui.click(x=1300, y=800, button='left')
                        else:
                            pyautogui.press('space')
                        counter = 0
                else:
                    counter = 0

                # ── Jump / Crouch ──────────────────────────────────────────
                if MID_Y:
                    frame, posture = checkJumpCrouch(frame, landmarks, MID_Y, draw=True)

                    if posture == 'Jumping' and y_pos_index == 1:
                        pyautogui.press('up')
                        pyautogui.press('w')
                        y_pos_index += 1

                    elif posture == 'Crouching' and y_pos_index == 1:
                        pyautogui.press('down')
                        pyautogui.press('s')
                        y_pos_index -= 1

                    elif posture == 'Standing' and y_pos_index != 1:
                        y_pos_index = 1

            else:
                counter = 0

            # ── FPS overlay ────────────────────────────────────────────────
            time2 = time()
            if (time2 - time1_camera) > 0:
                fps = 1.0 / (time2 - time1_camera)
                cv2.putText(frame, f'FPS: {int(fps)}',
                            (10, 30), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 3)
            time1_camera = time2

            cv2.imshow('Pose Detection', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        vid.release()
        cv2.destroyAllWindows()


# ─────────────────────────────────────────────────────────────────────────────
# TTS thread
# ─────────────────────────────────────────────────────────────────────────────
mixer.init()
tts_queue = queue.Queue()


def respond_to_query(text):
    try:
        response = cb.respond(text)
        tts_queue.put(response)
    except Exception as e:
        print(f"Chatbot error: {e}")


def tts_task():
    import time as _time
    while True:
        try:
            response = tts_queue.get()
            tts_obj  = gTTS(response)
            fname    = f"temp_{int(_time.time())}.mp3"
            tts_obj.save(fname)
            mixer.music.load(fname)
            mixer.music.play()
            while mixer.music.get_busy():
                _time.sleep(0.1)
        except Exception as e:
            print(f"TTS error: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Microphone / speech-recognition thread
# ─────────────────────────────────────────────────────────────────────────────
def microphone_task():
    while True:
        with sr.Microphone() as mic:
            try:
                print("Listening …")
                audio = rec.listen(mic, phrase_time_limit=3, timeout=5)
                text  = rec.recognize_google(audio).lower()
                print(f"Heard: {text}")

                if 'open game' in text or 'search game' in text:
                    for url in [
                        'https://poki.com/en/runner',
                        'https://poki.com',
                        'https://poki.com/en/g/temple-run-2',
                        'https://www.crazygames.com/c/action',
                        'https://poki.com/en/g/skibidi-shooter',
                        'https://poki.com/en/g/crazy-cars',
                    ]:
                        web.open_new(url)

                elif 'reload'      in text: pyautogui.click(button='right')
                elif 'fire'        in text: pyautogui.click(button='left')
                elif 'left'        in text: pyautogui.press('left')
                elif 'right'       in text: pyautogui.press('right')
                elif 'forward'     in text:
                    pyautogui.keyUp('down')
                    pyautogui.keyDown('up')
                elif 'backward'    in text:
                    pyautogui.keyUp('up')
                    pyautogui.keyDown('down')
                elif 'key release' in text:
                    pyautogui.keyUp('up')
                    pyautogui.keyUp('down')
                elif 'break'       in text:
                    break
                else:
                    threading.Thread(target=respond_to_query, args=(text,), daemon=True).start()

            except sr.UnknownValueError:
                print("Could not understand audio.")
            except sr.WaitTimeoutError:
                print("Listening timed out — ready again.")
            except sr.RequestError as e:
                print(f"Speech recognition error: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Start button callback — spins up all three threads
# ─────────────────────────────────────────────────────────────────────────────
def start_function():
    cam_t = threading.Thread(target=camera_task,     daemon=True)
    mic_t = threading.Thread(target=microphone_task, daemon=True)
    tts_t = threading.Thread(target=tts_task,        daemon=True)

    cam_t.start()
    mic_t.start()
    tts_t.start()

    cam_t.join()
    mic_t.join()
    tts_t.join()

    print("All tasks completed.")


# ─────────────────────────────────────────────────────────────────────────────
# Tkinter UI
# ─────────────────────────────────────────────────────────────────────────────
root = Tk()
root.geometry('500x500')
root.title('AI GAME')
root.configure(background='aquamarine')

start_button = Button(
    root, text='Start', height=1, width=10,
    bg='Yellow', fg='red', relief=RAISED,
    font=('Times New Roman', 14, 'bold'),
    command=start_function,
)
start_button.pack(pady=40)

root.mainloop()