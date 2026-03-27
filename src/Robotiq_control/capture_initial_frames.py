"""
Capture initial tactile sensor background frames (pre-contact).

Opens live previews of the GelSight cameras. Press 's' to save the current
frames as left_gel_pre.png and right_gel_pre.png. These serve as the reference
background for computing tactile difference images during inference.

Must be run once before each grasping session with the gripper empty.
"""

import os
import time
import cv2
import numpy as np
import pyrealsense2 as rs

# === Configuration ===
TARGET_DIR = "predict"
CAM_INDEX_LEFT = 3
CAM_INDEX_RIGHT = 2


def main():
    os.makedirs(TARGET_DIR, exist_ok=True)

    # Initialize RealSense (for visual alignment reference only)
    pipeline = None
    try:
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        pipeline.start(config)
        print("[OK] RealSense started")
    except Exception as e:
        print(f"[WARN] RealSense unavailable: {e}")

    # Initialize GelSight cameras
    cap_left = cv2.VideoCapture(CAM_INDEX_LEFT, cv2.CAP_DSHOW)
    cap_right = cv2.VideoCapture(CAM_INDEX_RIGHT, cv2.CAP_DSHOW)

    print("\n" + "=" * 50)
    print("Initial Frame Capture Mode")
    print("  Ensure the gripper is EMPTY (no object).")
    print("  Press 's' to save background frames.")
    print("  Press 'q' to quit.")
    print("=" * 50 + "\n")

    try:
        while True:
            # RealSense preview
            if pipeline:
                frames = pipeline.wait_for_frames()
                color = frames.get_color_frame()
                if color:
                    cv2.imshow('RealSense (Reference)',
                               np.asanyarray(color.get_data()))

            # GelSight previews
            ret_l, img_l = cap_left.read()
            ret_r, img_r = cap_right.read()
            if not ret_l:
                img_l = np.zeros((480, 640, 3), dtype=np.uint8)
            if not ret_r:
                img_r = np.zeros((480, 640, 3), dtype=np.uint8)

            cv2.imshow(f'GelSight Left ({CAM_INDEX_LEFT})', img_l)
            cv2.imshow(f'GelSight Right ({CAM_INDEX_RIGHT})', img_r)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                cv2.imwrite(os.path.join(TARGET_DIR, "left_gel_pre.png"), img_l)
                cv2.imwrite(os.path.join(TARGET_DIR, "right_gel_pre.png"), img_r)
                print("  Background frames saved.")
                time.sleep(0.5)

    finally:
        if pipeline:
            pipeline.stop()
        cap_left.release()
        cap_right.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
