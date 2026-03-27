"""
Robotiq 2F-85 gripper driver via Modbus RTU.

Provides activation, position control, status readback, and a feedback-based
grasping routine with early braking to prevent overshoot.
"""

import time
import threading
import minimalmodbus


class RobotiqGripper:
    def __init__(self, port="COM4", slave_id=9, baudrate=115200):
        self.instrument = minimalmodbus.Instrument(port, slave_id)
        self.instrument.serial.baudrate = baudrate
        self.instrument.serial.timeout = 0.5
        self.instrument.mode = minimalmodbus.MODE_RTU
        self.instrument.clear_buffers_before_each_transaction = True

        self.lock = threading.Lock()
        self._thread = None
        self._stop_event = threading.Event()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def activate(self):
        """Activate the gripper and start a heartbeat thread."""
        with self.lock:
            self.instrument.write_registers(1000, [0x0000, 0x0000, 0x0000])
            time.sleep(0.1)
            self.instrument.write_registers(1000, [0x0100, 0x0000, 0x0000])

        t0 = time.time()
        while time.time() - t0 < 5:
            try:
                with self.lock:
                    status = self.instrument.read_register(2000)
                if (status >> 8) & 0x31 == 0x31:
                    self._stop_event.clear()
                    self._thread = threading.Thread(target=self._heartbeat, daemon=True)
                    self._thread.start()
                    return True
            except Exception:
                pass
            time.sleep(0.2)
        return False

    def disconnect(self):
        """Stop heartbeat and close serial connection."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self.stop()
            self._thread.join()
        try:
            self.instrument.serial.close()
        except Exception:
            pass

    def _heartbeat(self):
        """Periodic register read to keep the connection alive."""
        while not self._stop_event.is_set():
            try:
                with self.lock:
                    self.instrument.read_registers(2000, 3)
            except Exception:
                break
            time.sleep(0.7)

    # ------------------------------------------------------------------
    # Motion commands
    # ------------------------------------------------------------------
    def move(self, position, speed, force):
        """Send a GoTo command. position/speed/force: 0-255."""
        action_reg = 0x0900
        pos_reg = position
        sp_fo_reg = (speed << 8) | force
        with self.lock:
            self.instrument.write_registers(1000, [action_reg, pos_reg, sp_fo_reg])

    def stop(self):
        """Halt the gripper at its current position."""
        with self.lock:
            self.instrument.write_registers(1000, [0x0100, 0x0000, 0x0000])

    def read_status(self):
        """Read gripper object detection status and current position."""
        with self.lock:
            regs = self.instrument.read_registers(2000, 3)
        if regs:
            return {
                'gOBJ': (regs[0] >> 14) & 0x03,
                'gPO': regs[2] >> 8,
            }
        return None

    # ------------------------------------------------------------------
    # Feedback-based grasping
    # ------------------------------------------------------------------
    def grasp_with_feedback(self, speed, force, final_pos_threshold,
                            early_stop_offset=8):
        """
        Close the gripper with real-time position feedback.

        Args:
            speed: Closing speed (0-255).
            force: Closing force (0-255).
            final_pos_threshold: Maximum allowed final position.
            early_stop_offset: Brake margin to compensate inertia.
        Returns:
            True if final position <= threshold, False otherwise.
        """
        brake_pos = final_pos_threshold - early_stop_offset
        self.move(position=255, speed=speed, force=force)

        while True:
            status = self.read_status()
            if not status:
                time.sleep(0.01)
                continue

            pos = status['gPO']
            obj = status['gOBJ']

            if pos > brake_pos or obj == 0b10:
                self.stop()
                time.sleep(0.05)
                final = self.read_status()
                final_pos = final['gPO'] if final else pos
                return final_pos <= final_pos_threshold

            if obj == 0b11:  # Fully closed, no object detected
                return False

            time.sleep(0.01)

    # ------------------------------------------------------------------
    # Calibration utility
    # ------------------------------------------------------------------
    @staticmethod
    def width_to_position(width_mm, calibration_data):
        """Convert target width (mm) to gripper position using calibration LUT."""
        for i in range(len(calibration_data) - 1):
            pos1, w1 = calibration_data[i]
            pos2, w2 = calibration_data[i + 1]
            if w1 >= width_mm >= w2:
                if width_mm == w1:
                    return pos1
                if width_mm == w2:
                    return pos2
                return int(round(pos1 + (width_mm - w1) * (pos2 - pos1) / (w2 - w1)))
        if width_mm > calibration_data[0][1]:
            return calibration_data[0][0]
        return calibration_data[-1][0]
