import numpy as np
import time
import os
import cv2
import csv
import pyrealsense2 as rs
from pathlib import Path
from pynput import keyboard
from ur_analytic_ik import ur3e  # Add this import at the top
from urtde_controller2 import URTDEController, URTDEControllerConfig
from scipy.spatial.transform import Rotation as R
import math
import datetime


prev_ee_pos = None
prev_ee_quat = None
prev_time = None
prev_joint_pos = None
prev_joint_time = None
prev_gripper_pos = None
prev_gripper_time = None
init_poses = None  # To store the initial joint positions

out_dir = "teleop_recordings"
os.makedirs(out_dir, exist_ok=True)
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

STEP_SIZE = 0.005
current_position = [0, 0, 0, 0, 0, 0, 0]

URTDEControllerConfig
def ensure_quaternion(rot):
    rot = np.array(rot)
    if rot.size == 4:
        # Already a quaternion
        return rot
    elif rot.size == 3:
        # Convert rotation vector (axis-angle) to quaternion
        r = R.from_rotvec(rot)
        return r.as_quat()
    else:
        # Fallback: identity quaternion
        return np.array([0, 0, 0, 1])


def safe_first_element(val):
    if isinstance(val, (list, tuple)) and len(val) > 0:
        return float(val[0])
    else:
        return float(val)

def compute_joint_velocities(current_joint_pos):
    global prev_joint_pos, prev_joint_time
    current_time = time.time()

    if prev_joint_pos is None:
        prev_joint_pos = current_joint_pos
        prev_joint_time = current_time
        return np.zeros_like(current_joint_pos)

    dt = current_time - prev_joint_time
    if dt <= 0:
        return np.zeros_like(current_joint_pos)

    joint_vel = (np.array(current_joint_pos) - np.array(prev_joint_pos)) / dt

    prev_joint_pos = current_joint_pos
    prev_joint_time = current_time

    return joint_vel

def compute_ur3e_joint_action(ee_pos, ee_quat, cartesian_delta, current_joints):
    from scipy.spatial.transform import Rotation as R
    import numpy as np
    from ur_analytic_ik import ur3e

    ee_quat = np.asarray(ee_quat)
    if ee_quat.shape == (3,):
        quat = R.from_rotvec(ee_quat).as_quat()
    elif ee_quat.shape == (4,):
        quat = ee_quat
    else:
        raise ValueError("ee_quat must be length 3 (rotvec) or 4 (quat)")

    target_pos = np.array(ee_pos) + np.array(cartesian_delta[:3])
    target_rot = R.from_quat(quat) * R.from_rotvec(cartesian_delta[3:6])
    target_pose = np.eye(4)
    target_pose[:3, :3] = target_rot.as_matrix()
    target_pose[:3, 3] = target_pos

    try:
        joint_action = ur3e.inverse_kinematics_closest(target_pose, *np.asarray(current_joints[:6]))
        if isinstance(joint_action, list) and len(joint_action) > 0:
            joint_action = np.asarray(joint_action[0])
        elif isinstance(joint_action, np.ndarray) and joint_action.ndim == 2:
            joint_action = joint_action[0]
        joint_action = np.asarray(joint_action).flatten()
        return joint_action
    except Exception as e:
        print(f"IK failed: {e}")
        return np.asarray(current_joints[:6])

def compute_ee_velocity(current_pos, current_quat):
    global prev_ee_pos, prev_ee_quat, prev_time
    current_time = time.time()

    print(f"\ncompute_ee_velocity called at {current_time}")
    print(f"Current position: {current_pos}")
    print(f"Current quat input: {current_quat} (length {len(current_quat)})")

    current_quat = ensure_quaternion(current_quat)

    if prev_ee_pos is None or prev_ee_quat is None or prev_time is None:
        print("First call or reset detected, initializing previous states.")
        prev_ee_pos = current_pos
        prev_ee_quat = current_quat
        prev_time = current_time
        return np.zeros(6)

    dt = current_time - prev_time
    print(f"Time since last call dt = {dt:.6f} seconds")

    if dt <= 0:
        print("Non-positive dt, returning zero velocity.")
        return np.zeros(6)

    print(f"prev_ee_pos: {prev_ee_pos}")
    print(f"current_pos: {current_pos}")
    print(f"dt: {dt}")
    lin_vel = (np.array(current_pos, dtype=float) - np.array(prev_ee_pos, dtype=float)) / dt
    print(f"lin_vel: {lin_vel}")


    r_now = R.from_quat(current_quat)
    r_prev = R.from_quat(prev_ee_quat)
    r_delta = r_now * r_prev.inv()
    ang_vel = r_delta.as_rotvec() / dt
    print(f"Angular velocity (rotvec/dt): {ang_vel}")

    prev_ee_pos = current_pos
    prev_ee_quat = current_quat
    prev_time = current_time

    return np.concatenate([lin_vel, ang_vel])

def compute_gripper_velocity(current_gripper_pos):
    global prev_gripper_pos, prev_gripper_time
    current_time = time.time()
    # Convert to float if it's a list or array
    current_val = float(current_gripper_pos[0]) if isinstance(current_gripper_pos, (list, tuple, np.ndarray)) else float(current_gripper_pos)
    if prev_gripper_pos is None or prev_gripper_time is None:
        prev_gripper_pos = current_val
        prev_gripper_time = current_time
        return 0.0
    dt = current_time - prev_gripper_time
    if dt <= 0:
        return 0.0
    vel = (current_val - prev_gripper_pos) / dt
    prev_gripper_pos = current_val
    prev_gripper_time = current_time
    return vel


def circular_motion():
    global current_position
    radius = STEP_SIZE * 2  # Adjust radius as needed
    center_x = current_position[0]
    center_y = current_position[1]
    cycles = 1
    # Number of steps to complete a full circle
    steps = 36  # 10 degrees per step
    angle_step = 2 * math.pi / steps
    for _ in range(cycles):
        for i in range(steps + 1):
            angle = i * angle_step
            current_position[0] = center_x + radius * math.cos(angle)
            current_position[1] = center_y + radius * math.sin(angle)
            time.sleep(0.1)  # Adjust sleep time as needed
    
    # Return to starting position
    current_position[0] = center_x
    current_position[1] = center_y

def saw_motion(axis=1, steps=10, distance=STEP_SIZE * 5, cycles=3):
    """Performs a saw-like (back-and-forth) motion along a specified axis.
    
    Args:
        axis (int): Index of the position array to move (0 for X, 1 for Y, etc.)
        steps (int): Number of steps in each direction (controls smoothness)
        distance (float): Total distance to travel in each direction
    """
    global current_position
    start_pos = current_position[axis]

    for _ in range(cycles):
        # Move forward (first half of the motion)
        for i in range(steps + 1):
            current_position[axis] = start_pos + distance * (1-i / steps)
            time.sleep(0.05)  # Adjust speed as needed
        
        # Move backward (second half of the motion)
        for i in range(steps + 1):
            current_position[axis] = start_pos - distance * (i / steps)
            time.sleep(0.05)
    
    # Return to exact start position (optional)
    current_position[axis] = start_pos

def brush_motion(axis=0, steps=10, distance=STEP_SIZE * 5, cycles=3):
    """Performs a saw-like (back-and-forth) motion along a specified axis.
    
    Args:
        axis (int): Index of the position array to move (0 for X, 1 for Y, etc.)
        steps (int): Number of steps in each direction (controls smoothness)
        distance (float): Total distance to travel in each direction
    """
    global current_position
    start_pos = current_position[axis]

    for _ in range(cycles):
        # Move forward (first half of the motion)
        for i in range(steps + 1):
            current_position[axis] = start_pos + distance * (1-i / steps)
            time.sleep(0.05)  # Adjust speed as needed
        
        # Move backward (second half of the motion)
        for i in range(steps + 1):
            current_position[axis] = start_pos - distance * (i / steps)
            time.sleep(0.05)
    
    # Return to exact start position (optional)
    current_position[axis] = start_pos

def kick(axis=0, distance=STEP_SIZE + 0.08):
    global current_position
    start_pos = current_position[axis]

        
    current_position[axis] = start_pos - distance 
    time.sleep(0.3)  # Adjust speed as needed
        
   
    
    # Return to exact start position (optional)
    current_position[axis] = start_pos
    

video_out = cv2.VideoWriter(
    os.path.join(out_dir, f'teleop_{timestamp}.mp4'),
    cv2.VideoWriter_fourcc(*'mp4v'),  # MP4 codec that works on Ubuntu
    10,  # fps
    (1280, 720)  # frame size matches RealSense stream
)



def on_press(key):
    global current_position
    try:
        if key.char == 'w':
            current_position[0] -= STEP_SIZE 
        elif key.char == 'k':
            kick()
        elif key.char == 's':
            current_position[0] += STEP_SIZE
        elif key.char == 'a':
            current_position[1] -= STEP_SIZE
        elif key.char == 'd':
            current_position[1] += STEP_SIZE
        elif key.char == 'r':
            current_position[-1] = 0.8
        elif key.char == 'h':
            current_position[-1] = 0.4
        elif key.char == 'e':
            current_position[-1] = 0.0
        elif key.char == 'f':
            current_position[5] += 0.02
        elif key.char == 'g':
            current_position[5] -= 0.02
        elif key.char == 'z':
            current_position[3] += 0.02
        elif key.char == 'x':
            current_position[3] -= 0.02
        elif key.char == 'c':
            circular_motion()
        elif key.char == 'l':
            saw_motion()
        elif key.char == 'b':
            brush_motion()
        elif key.char == 'q':
            current_position = [0, 0, 0, 0, 0, 0, current_position[-1]]
    except AttributeError:
        if key == keyboard.Key.up:
            current_position[2] += STEP_SIZE
        elif key == keyboard.Key.down:
            current_position[2] -= STEP_SIZE
        elif key == keyboard.Key.left:
            current_position[4] -= 0.05
        elif key == keyboard.Key.right:
            current_position[4] += 0.05
        elif key == keyboard.Key.esc:
            print("Exiting teleoperation...")
            return False

def teleoperation():
    global prev_joint_pos  # so prev_joint_pos gets updated globally
    global init_poses  # To store the initial joint positions

    cfg = URTDEControllerConfig(
        task="hang", # Modified hang home position, set gripper angle to 75 degrees
        controller_type="CARTESIAN_DELTA",
        max_delta=0.1,
        mock=0,
        hostname="192.168.77.203",
        robot_port=30004,
        robot_ip="192.168.77.22",
        hz=100
    )

    controller = URTDEController(cfg, task=cfg.task)
    time.sleep(1)

    listener = keyboard.Listener(on_press=on_press)   # Start the keyboard listener
    listener.start()
    print("Keyboard listener started.")

    pipeline = rs.pipeline()    #realsense pipeline
    config = rs.config()
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    #config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    # config.set_white_balance()
    
    profile = pipeline.start(config)
    time.sleep(1.0)

    for _ in range(30):
        pipeline.wait_for_frames()

    

    print("Teleoperation started. Press 'esc' to stop.")

    frame_id = 1
    frame_counter = 0
    

    while listener.running:
            try:
                controller.update(np.array(current_position))
                frames = pipeline.wait_for_frames()
                color = frames.get_color_frame()

                # Get the color sensor
                color_sensor = profile.get_device().query_sensors()[1]  # usually 1 is the RGB sensor

               
                wb_temp = 3800
                color_sensor.set_option(rs.option.white_balance, wb_temp)           # set manual WB
                color_sensor.set_option(rs.option.exposure, 125)        # set manual exposure
                color_sensor.set_option(rs.option.gain, 1)        # set manual gain
                print(f"Manual White balance set to {wb_temp}K")


               

                if color:
                    color_image = np.asanyarray(color.get_data())
                    cv2.imshow("RealSense Camera", color_image)
                    video_out.write(color_image)
                    

                    
                else:
                    print(f" Skipped frame {frame_counter} — missing color data")
                # time.sleep(0.2)  # For ~10 Hz
                cv2.waitKey(1)

            except KeyboardInterrupt:
                print("KeyboardInterrupt detected. Exiting teleoperation...")
                print("\nExiting...")
                break

    cv2.destroyAllWindows()
    pipeline.stop()
    video_out.release()
    print("Stopped RealSense pipeline")

if __name__ == "__main__":
    teleoperation()
