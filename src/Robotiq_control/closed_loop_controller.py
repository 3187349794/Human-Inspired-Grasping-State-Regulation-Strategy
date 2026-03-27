"""
Closed-loop grasping controller.

Connects to the AI inference server and the Robotiq gripper. At each control
cycle (~8 Hz), it requests a prediction from the server and maps the discrete
action {Loosen=0, Hold=1, Tighten=2} to incremental gripper position commands.

Each action is logged with millisecond timestamps for post-hoc analysis.
"""

import socket
import time
import sys
import json
import csv
import os
from datetime import datetime

from gripper_driver import RobotiqGripper

# === Configuration ===
HOST = '127.0.0.1'
PORT = 60000
STEP_SIZE = 1       # Position increment per action (0-255 units)
LOOP_INTERVAL = 0.2  # Control cycle period (seconds), ~5 Hz
LOG_FILE = r"D:\Desktop\CNN-Grip\grasp_test\action_log.csv"


def _timestamp():
    return datetime.now().strftime('%H:%M:%S.%f')[:-3]


def main():
    # Initialize log file
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, 'w', newline='') as f:
            csv.writer(f).writerow(
                ["Time_Input_Model", "Time_Output_Model", "Time_Gripper_React", "Action"])

    # Connect gripper
    print("Initializing gripper...")
    try:
        gripper = RobotiqGripper(port="COM4", slave_id=9)
        if not gripper.activate():
            print("Gripper activation failed.")
            return
    except Exception as e:
        print(f"Gripper connection failed: {e}")
        return

    # Connect AI server
    print("Connecting to inference server...")
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        client.connect((HOST, PORT))
        print("Connected.")
    except ConnectionRefusedError:
        print("Connection refused. Start inference_server.py first.")
        gripper.disconnect()
        return

    # Wait for object placement
    time.sleep(8)

    # Move to initial position
    current_pos = 35
    gripper.move(position=current_pos, speed=255, force=50)
    time.sleep(2)

    print("\n--- Closed-loop control started (Ctrl+C to stop) ---")

    with open(LOG_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        try:
            while True:
                # Request prediction
                client.sendall(b"PREDICT")
                data = client.recv(1024).decode()
                if not data:
                    break

                try:
                    resp = json.loads(data)
                    decision = resp['decision']
                    t_input = resp['t_input']
                    t_output = resp['t_output']
                except (json.JSONDecodeError, KeyError):
                    continue

                t_react = _timestamp()
                action_str = "Hold"

                if decision == 2:  # Tighten
                    new_pos = min(255, current_pos + STEP_SIZE)
                    if new_pos != current_pos:
                        current_pos = new_pos
                        gripper.move(position=current_pos, speed=255, force=50)
                        action_str = "Tighten"
                        print(f"[{t_react}] Tighten -> pos={current_pos}")

                elif decision == 0:  # Loosen
                    new_pos = max(0, current_pos - STEP_SIZE)
                    if new_pos != current_pos:
                        current_pos = new_pos
                        gripper.move(position=current_pos, speed=255, force=50)
                        action_str = "Loosen"
                        print(f"[{t_react}] Loosen -> pos={current_pos}")

                # Log every cycle (including Hold)
                writer.writerow([t_input, t_output, t_react, action_str])
                f.flush()

                time.sleep(LOOP_INTERVAL)

        except KeyboardInterrupt:
            print("\nStopping.")
        finally:
            client.close()
            gripper.disconnect()


if __name__ == "__main__":
    main()
