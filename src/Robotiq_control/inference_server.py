"""
AI inference server for closed-loop grasping control.

Manages camera resources (Intel RealSense + dual GelSight tactile sensors),
runs the Multimodal State Classifier, and serves predictions over TCP socket.

The server captures images on each PREDICT request, runs inference, applies
safety thresholds, and returns a JSON response with the decision and timestamps.
"""

import socket
import time
import os
import sys
import json
import atexit
import importlib.util
from datetime import datetime

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import pyrealsense2 as rs

# === Configuration ===
WORK_DIR = r'D:\Desktop\CNN-Grip'
MODEL_NAME = "ResNet50"
PREDICT_DIR = os.path.join(WORK_DIR, 'predict')
STATS_PATH = os.path.join(WORK_DIR, 'prior_stats.npz')

HOST = '127.0.0.1'
PORT = 60000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Camera indices
CAM_INDEX_LEFT = 3
CAM_INDEX_RIGHT = 2

# Model registry: folder name -> class name
MODEL_REGISTRY = {
    "ResNet50": {"folder": "ResNet50", "class_name": "AblationForceModel"},
}

# Safety thresholds for decision filtering
TIGHTEN_CONFIDENCE_THRESHOLD = 0.80
LOOSEN_CONFIDENCE_THRESHOLD = 0.40

# === Global resources ===
model = None
prior_stats = None
pipeline = None  # RealSense
cap_left = None  # GelSight left
cap_right = None  # GelSight right

inference_transform = T.Compose([
    T.Resize((256, 256)),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ---------------------------------------------------------------------------
# Resource management
# ---------------------------------------------------------------------------
def _cleanup():
    global pipeline, cap_left, cap_right
    if pipeline:
        try:
            pipeline.stop()
        except Exception:
            pass
    if cap_left:
        try:
            cap_left.release()
        except Exception:
            pass
    if cap_right:
        try:
            cap_right.release()
        except Exception:
            pass
    cv2.destroyAllWindows()


atexit.register(_cleanup)


def _init_cameras():
    global pipeline, cap_left, cap_right

    # Intel RealSense D435i (wrist camera)
    try:
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        pipeline.start(config)
        print("[OK] RealSense initialized")
    except Exception as e:
        print(f"[WARN] RealSense failed: {e}")
        pipeline = None

    # GelSight tactile cameras
    cap_left = cv2.VideoCapture(CAM_INDEX_LEFT, cv2.CAP_DSHOW)
    cap_right = cv2.VideoCapture(CAM_INDEX_RIGHT, cv2.CAP_DSHOW)

    if cap_left.isOpened():
        print(f"[OK] Left GelSight camera ({CAM_INDEX_LEFT}) ready")
    if cap_right.isOpened():
        print(f"[OK] Right GelSight camera ({CAM_INDEX_RIGHT}) ready")


def _load_model(model_name):
    """Dynamically load a model from the Model/ directory."""
    if model_name not in MODEL_REGISTRY:
        return None
    cfg = MODEL_REGISTRY[model_name]

    model_file = os.path.join(WORK_DIR, 'Model', cfg["folder"], 'model.py')
    weights_file = os.path.join(WORK_DIR, 'Model', cfg["folder"], 'best_model.pth')

    if not os.path.exists(model_file) or not os.path.exists(weights_file):
        print(f"[ERROR] Model files not found for {model_name}")
        return None

    spec = importlib.util.spec_from_file_location(f"{cfg['folder']}_mod", model_file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"{cfg['folder']}_mod"] = module
    spec.loader.exec_module(module)

    ModelClass = getattr(module, cfg["class_name"])
    try:
        instance = ModelClass(use_vision=True, use_tactile=True, use_prior=True)
    except TypeError:
        instance = ModelClass()

    instance.to(DEVICE)
    instance.load_state_dict(torch.load(weights_file, map_location=DEVICE))
    instance.eval()
    return instance


# ---------------------------------------------------------------------------
# Capture and inference
# ---------------------------------------------------------------------------
def _capture_images():
    """Capture current frames from all cameras and save to PREDICT_DIR."""
    if pipeline:
        try:
            frames = pipeline.wait_for_frames(timeout_ms=1000)
            color = frames.get_color_frame()
            if color:
                img = np.asanyarray(color.get_data())
                cv2.imwrite(os.path.join(PREDICT_DIR, "vision_state.png"), img)
        except Exception:
            pass

    if cap_left and cap_left.isOpened():
        ret, frame = cap_left.read()
        if ret:
            cv2.imwrite(os.path.join(PREDICT_DIR, "left_gel_post.png"), frame)

    if cap_right and cap_right.isOpened():
        ret, frame = cap_right.read()
        if ret:
            cv2.imwrite(os.path.join(PREDICT_DIR, "right_gel_post.png"), frame)


def _run_inference():
    """Load images, run the model, and return the decision index (0/1/2)."""
    required = ["vision_state.png", "left_gel_pre.png", "left_gel_post.png",
                "right_gel_pre.png", "right_gel_post.png"]
    tensors = []

    for name in required:
        path = os.path.join(PREDICT_DIR, name)
        if not os.path.exists(path):
            print(f"  [MISSING] {name}")
            return -1
        img = Image.open(path).convert('RGB')
        tensors.append(inference_transform(img).unsqueeze(0).to(DEVICE))

    prior_path = os.path.join(PREDICT_DIR, "prior_info.txt")
    if not os.path.exists(prior_path):
        print("  [MISSING] prior_info.txt")
        return -1

    raw = np.loadtxt(prior_path, ndmin=1)
    norm = (raw - prior_stats['mean']) / prior_stats['std']
    prior_tensor = torch.tensor(norm, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(*tensors, prior_tensor)
        probs = F.softmax(logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        conf = probs[0, pred].item()

    # Safety threshold: reject low-confidence Tighten decisions
    if pred == 2 and conf < TIGHTEN_CONFIDENCE_THRESHOLD:
        pred = 1  # Fall back to Hold

    # Safety threshold: reject low-confidence Loosen decisions
    if pred == 0 and conf < LOOSEN_CONFIDENCE_THRESHOLD:
        pred = 1  # Fall back to Hold

    labels = {0: 'Loosen', 1: 'Hold', 2: 'Tighten'}
    print(f"  -> {labels[pred]} (conf={conf:.2f})")
    return pred


# ---------------------------------------------------------------------------
# Main server loop
# ---------------------------------------------------------------------------
def main():
    global model, prior_stats

    # Load resources
    if os.path.exists(STATS_PATH):
        prior_stats = np.load(STATS_PATH)
    else:
        print(f"[ERROR] Stats file not found: {STATS_PATH}")
        return

    model = _load_model(MODEL_NAME)
    if model is None:
        return

    _init_cameras()
    os.makedirs(PREDICT_DIR, exist_ok=True)

    # Start TCP server
    print(f"\nInference server ready | {HOST}:{PORT}")
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.settimeout(0.5)

    try:
        server.bind((HOST, PORT))
        server.listen(1)

        while True:
            try:
                conn, addr = server.accept()
                print(f"\nClient connected: {addr}")
                with conn:
                    while True:
                        try:
                            data = conn.recv(1024).decode()
                            if not data:
                                break
                            if "PREDICT" in data:
                                t_in = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                                _capture_images()
                                decision = _run_inference()
                                t_out = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                                resp = {"decision": decision, "t_input": t_in, "t_output": t_out}
                                conn.sendall(json.dumps(resp).encode())
                        except ConnectionResetError:
                            break
                        except Exception as e:
                            print(f"  Error: {e}")
                            break
            except socket.timeout:
                continue

    except KeyboardInterrupt:
        pass
    finally:
        server.close()
        _cleanup()


if __name__ == "__main__":
    main()
