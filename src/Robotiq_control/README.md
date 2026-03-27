# Gripper Control

This module contains the hardware control code for closed-loop grasping
experiments.


### Gripper Control

| File | Description |
|------|-------------|
| `gripper_driver.py` | Robotiq 2F-85 gripper driver via Modbus RTU. Provides activation, position control, status readback, and feedback-based grasping with early braking. |
| `inference_server.py` | AI inference server. Manages RealSense and GelSight cameras, runs the Multimodal State Classifier, applies safety thresholds, and serves predictions over TCP socket. |
| `closed_loop_controller.py` | Closed-loop control client. Receives discrete actions from the inference server and maps them to incremental gripper position commands. Logs all actions with millisecond timestamps. |
| `capture_initial_frames.py` | Captures tactile sensor background frames (pre-contact) for computing difference images during inference. Run once before each grasping session. |



## Usage


## Environment Setup
 
```bash
conda create -n gripper_control python=3.10 -y
conda activate gripper_control
pip install -r requirements.txt
```


### Closed-Loop Grasping Experiment

```bash
# Step 1: Start the AI inference server (on the GPU machine)
python inference_server.py

# Step 2: Capture background frames (gripper must be empty)
python capture_initial_frames.py
# Press 's' to save, then 'q' to quit

# Step 3: Start the closed-loop controller
python closed_loop_controller.py

```

