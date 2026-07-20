from picamera2 import Picamera2
import onnxruntime as ort
import numpy as np
import cv2
import time

# ========== CONFIGURATION ==========
MODEL = "yolo11n.onnx"          # You can use yolo11s.onnx, yolo11m.onnx for better accuracy (slower)
CONF_THRESHOLD = 0.25           # Lower = more detections
NMS_THRESHOLD = 0.40            # Lower = more overlap allowed (less suppression)
INPUT_SIZE = 640                # 640 is fast; try 768 or 1024 for smaller objects (slower)

# COCO class names (80 classes)
CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe",
    "backpack", "umbrella", "handbag", "tie",
    "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass",
    "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table",
    "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
]

# ========== LOAD MODEL ==========
session = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

# ========== PREPROCESS ==========
def preprocess(frame):
    img = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE))
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))   # HWC -> CHW
    img = np.expand_dims(img, 0)         # Add batch dimension
    return img

# ========== DETECTION ==========
def detect(frame):
    h, w = frame.shape[:2]
    output = session.run(None, {input_name: preprocess(frame)})[0]
    # output shape: (1, 84, 8400) -> (8400, 84)
    output = output[0].transpose()

    boxes, scores, class_ids = [], [], []

    for det in output:
        # bbox: center_x, center_y, width, height (normalized to INPUT_SIZE)
        x, y, bw, bh = det[:4]
        class_scores = det[4:]
        class_id = np.argmax(class_scores)
        confidence = class_scores[class_id]

        if confidence < CONF_THRESHOLD:
            continue

        # Convert to absolute pixel coordinates (x1,y1,x2,y2)
        x1 = int((x - bw/2) * w / INPUT_SIZE)
        y1 = int((y - bh/2) * h / INPUT_SIZE)
        x2 = int((x + bw/2) * w / INPUT_SIZE)
        y2 = int((y + bh/2) * h / INPUT_SIZE)

        boxes.append([x1, y1, x2 - x1, y2 - y1])   # (x, y, width, height)
        scores.append(float(confidence))
        class_ids.append(class_id)

    # Apply Non-Maximum Suppression
    indexes = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRESHOLD, NMS_THRESHOLD)

    results = []
    for i in indexes:
        i = int(i)
        x, y, w_box, h_box = boxes[i]
        results.append({
            "box": (x, y, x + w_box, y + h_box),
            "label": CLASSES[class_ids[i]] if class_ids[i] < len(CLASSES) else str(class_ids[i]),
            "confidence": scores[i]
        })

    return results

# ========== CAMERA SETUP ==========
picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"}
)
picam2.configure(config)
picam2.start()
time.sleep(2)   # Warm‑up

print("YOLO detector running. Press ESC to exit.")

# ========== MAIN LOOP ==========
while True:
    frame = picam2.capture_array()
    detections = detect(frame)

    # Draw results
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label = f"{det['label']} {det['confidence']:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("YOLO Detection", frame)

    if cv2.waitKey(1) == 27:   # ESC key
        break

# ========== CLEANUP ==========
cv2.destroyAllWindows()
picam2.stop()