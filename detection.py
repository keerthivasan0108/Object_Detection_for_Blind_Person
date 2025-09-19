import cv2
import pyttsx3
import vosk
import pyaudio
import json
import time
import numpy as np

# Assume known reference values for calibration
KNOWN_DISTANCE = 50.0  # Distance from the camera in cm
KNOWN_WIDTH = 14.0  # Width of the object in cm
FOCAL_LENGTH = 700  # Example calibrated focal length

# Load COCO Labels from label map
LABEL_MAP_FILE = 'mscoco_label_map.pbtxt'


def load_coco_labels(filename=LABEL_MAP_FILE):
    """
    Load class labels from a TensorFlow label map file.
    """
    class_labels = {}
    with open(filename, 'r') as f:
        current_id = None
        for line in f:
            line = line.strip()
            if line.startswith("id:"):
                current_id = int(line.split()[-1])
            if line.startswith("display_name:") and current_id is not None:
                class_labels[current_id] = line.split('"')[1]
                current_id = None
    return class_labels


def initialize_object_detection_model():
    """Initialize the object detection model and load class labels."""
    config_file = 'ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt'
    frozen_model = 'frozen_inference_graph.pb'
    model = cv2.dnn_DetectionModel(frozen_model, config_file)
    model.setInputSize(320, 320)
    model.setInputScale(1.0 / 127.5)
    model.setInputMean((127.5, 127.5, 127.5))
    model.setInputSwapRB(True)

    class_labels = load_coco_labels()
    return model, class_labels


def initialize_speech_recognition_model():
    model_path = "vosk-model-small-en-us-0.15"
    speech_model = vosk.Model(model_path)
    recognizer = vosk.KaldiRecognizer(speech_model, 16000)
    return recognizer


def initialize_text_to_speech():
    engine = pyttsx3.init()
    return engine


def speak(engine, text):
    engine.say(text)
    engine.runAndWait()


def estimate_distance(known_width, focal_length, object_width_pixels):
    if object_width_pixels == 0:
        return None
    return (known_width * focal_length) / object_width_pixels


def object_detection_loop(cap, model, class_labels, tts_engine, duration=10):
    print("Object detection running...")
    start_time = time.time()
    detected_objects = []

    while time.time() - start_time < duration:
        ret, frame = cap.read()
        if not ret:
            print("Error: Unable to read frame.")
            break

        class_index, confidence, bbox = model.detect(frame, confThreshold=0.7)

        if len(class_index) != 0:
            for class_ind, boxes in zip(class_index.flatten(), bbox):
                label = class_labels.get(class_ind, "Unknown")
                object_width_pixels = boxes[2]
                distance = estimate_distance(KNOWN_WIDTH, FOCAL_LENGTH, object_width_pixels)

                if distance:
                    detected_objects.append((label, round(distance, 2)))
                    text = f"{label}: {round(distance, 2)} cm"

                    # Draw rectangle and label background
                    x, y, w, h = boxes
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

                    # Text background rectangle
                    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
                    text_x = x
                    text_y = y - 10
                    cv2.rectangle(frame, (text_x, text_y - text_size[1] - 5),
                                  (text_x + text_size[0] + 5, text_y), (0, 255, 0), -1)

                    # Draw text label
                    cv2.putText(frame, text, (text_x, text_y - 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

                    # Speak detected object label and distance
                    speak(tts_engine, f"{label} at {round(distance, 2)} centimeters")

        cv2.imshow('Object Detection', frame)

        # Exit on pressing 'Esc' key
        if cv2.waitKey(1) == 27:
            print("Exiting object detection.")
            break

    if detected_objects:
        print("Detected objects:", detected_objects)


def listen_for_stop_command(stream, recognizer, duration=3):
    print(f"Listening for 'stop' command for {duration} seconds...")
    start_time = time.time()
    while time.time() - start_time < duration:
        data = stream.read(4096, exception_on_overflow=False)
        if recognizer.AcceptWaveform(data):
            result = json.loads(recognizer.Result())
            recognized_text = result.get('text', '').lower()
            print(f"Recognized: {recognized_text}")
            if "stop" in recognized_text:
                print("Stop command detected.")
                return True
    return False


def main():
    model, class_labels = initialize_object_detection_model()
    recognizer = initialize_speech_recognition_model()
    tts_engine = initialize_text_to_speech()

    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=8192)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open webcam.")
        return

    print("Say 'hi' to start object detection.")

    try:
        while True:
            data = stream.read(4096, exception_on_overflow=False)
            if recognizer.AcceptWaveform(data):
                result = json.loads(recognizer.Result())
                recognized_text = result.get('text', '').lower()
                print(f"Recognized: {recognized_text}")
                if "hi" in recognized_text:
                    print("Starting object detection...")
                    while True:
                        object_detection_loop(cap, model, class_labels, tts_engine, duration=10)
                        if listen_for_stop_command(stream, recognizer, duration=5):
                            print("Terminating program.")
                            return
    except Exception as e:
        print(f"Error: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        stream.stop_stream()
        stream.close()
        p.terminate()


if __name__ == "__main__":
    main()
