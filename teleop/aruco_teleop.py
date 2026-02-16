import cv2
import numpy as np
import pyrealsense2 as rs
import time
import datetime
import math
import os
import csv
from pathlib import Path
from pynput import keyboard
from ur_analytic_ik import ur3e
from urtde_controller2 import URTDEController, URTDEControllerConfig
from scipy.spatial.transform import Rotation as R

# Global variables for tracking
tracking_points = None
confirmed_points = None
tracking_initialized = False
prev_gray = None
prev_frame = None
tracker = None  # CSRT tracker instance
init_poses = None  # Initialize init_poses here
ee_coords_csv_path = None
ee_coords_writer = None

# Global variables for robot control
prev_ee_pos = None
prev_ee_quat = None
prev_time = None
prev_joint_pos = None
prev_joint_time = None
prev_gripper_pos = None
prev_gripper_time = None
current_position = [0, 0, 0, 0, 0, 0, 0]
STEP_SIZE = 0.005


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
    radius = STEP_SIZE * 1.5  # Adjust radius as needed
    center_x = current_position[0]
    center_y = current_position[1]
    
    # Number of steps to complete a full circle
    steps = 36  # 10 degrees per step
    angle_step = 2 * math.pi / steps
    
    for i in range(steps + 1):
        angle = i * angle_step
        current_position[0] = center_x + radius * math.cos(angle)
        current_position[1] = center_y + radius * math.sin(angle)
        time.sleep(0.1)  # Adjust sleep time as needed
    
    # Return to starting position
    current_position[0] = center_x
    current_position[1] = center_y

def linear_motion(axis=1, steps=10, distance=STEP_SIZE * 5, cycles=3):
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
    

def on_press(key):
    global current_position
    try:
        if key.char == 'w':
            current_position[0] -= STEP_SIZE
        elif key.char == 's':
            current_position[0] += STEP_SIZE
        elif key.char == 'a':
            current_position[1] -= STEP_SIZE
        elif key.char == 'd':
            current_position[1] += STEP_SIZE
        elif key.char == 'k':
            kick()
        elif key.char == 'r':
            current_position[-1] = 1.0
        elif key.char == 'e':
            current_position[-1] = 0.0
        elif key.char == 'f':
            current_position[5] += STEP_SIZE
        elif key.char == 'g':
            current_position[5] -= STEP_SIZE
        elif key.char == 'z':
            current_position[3] += STEP_SIZE
        elif key.char == 'x':
            current_position[3] -= STEP_SIZE
        elif key.char == 'c':
            circular_motion()
        elif key.char == 'l':
            linear_motion()
        elif key.char == 'q':
            current_position = [0, 0, 0, 0, 0, 0, current_position[-1]]
    except AttributeError:
        if key == keyboard.Key.up:
            current_position[2] += STEP_SIZE
        elif key == keyboard.Key.down:
            current_position[2] -= STEP_SIZE
        elif key == keyboard.Key.left:
            current_position[4] -= STEP_SIZE + 0.03
        elif key == keyboard.Key.right:
            current_position[4] += STEP_SIZE + 0.03
        elif key == keyboard.Key.esc:
            print("Exiting teleoperation...")
            return False

# ArUco dictionary and parameters
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
aruco_params = cv2.aruco.DetectorParameters()

def detect_aruco_marker(frame):
    """Detect ArUco marker and return its bounding box and corners"""
    # Detect markers (no cropping)
    corners, ids, rejected = cv2.aruco.detectMarkers(frame, aruco_dict, parameters=aruco_params)
    
    if ids is not None and len(ids) > 0:
        # Get the first detected marker
        marker_corners = corners[0].reshape(4, 2)
        
        # Calculate bounding box
        x_min = int(np.min(marker_corners[:, 0]))
        y_min = int(np.min(marker_corners[:, 1]))
        x_max = int(np.max(marker_corners[:, 0]))
        y_max = int(np.max(marker_corners[:, 1]))
        bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
        
        return True, frame, bbox, marker_corners
    else:
        return False, frame, None, None

def initialize_csrt_tracker(frame, bbox):
    """Initialize CSRT tracker with given bounding box"""
    tracker = cv2.TrackerCSRT_create()
    tracker.init(frame, bbox)
    return tracker

def track_with_csrt(tracker, frame):
    """Update CSRT tracker with new frame"""
    success, bbox = tracker.update(frame)
    if success:
        # Convert bbox to corners
        x, y, w, h = [int(v) for v in bbox]
        corners = np.array([
            [x, y],          # Top-left
            [x + w, y],      # Top-right
            [x + w, y + h],  # Bottom-right
            [x, y + h]       # Bottom-left
        ])
        return True, corners
    return False, None

def teleoperation():
    global tracking_points, confirmed_points, tracking_initialized, prev_gray, tracker
    global prev_joint_pos, init_poses, current_position

    # Initialize tracking variables
    prev_gray = None
    tracking_initialized = False
    confirmed_points = None
    tracker = None
    init_poses = None  # Initialize this variable
    
    # Initialize robot controller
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
    time.sleep(5)
    
    # Initialize RealSense pipeline (color only)
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    profile = pipeline.start(config)
    
    # Get the color sensor for manual settings
    color_sensor = profile.get_device().query_sensors()[1]
    wb_temp = 3800
    color_sensor.set_option(rs.option.white_balance, wb_temp)
    color_sensor.set_option(rs.option.exposure, 125)
    color_sensor.set_option(rs.option.gain, 1)
    print(f"Manual White balance set to {wb_temp}K")
    
    # Warmup camera
    for _ in range(30):
        pipeline.wait_for_frames()
    
    # Create output directory
    base_dir = "/media/amisha/PortableSSD/capture_outputs/processing_demos/brush"
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(base_dir, f"hold_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    # Create ee_coords.csv file
    ee_coords_csv_path = os.path.join(output_dir, "ee_coords.csv")
    with open(ee_coords_csv_path, "w", newline="") as ee_coords_file:
        ee_coords_writer = csv.writer(ee_coords_file)
        # Write header 
        ee_coords_writer.writerow([
            "frame", 
            "ee_x1", "ee_y1",
            "ee_x2", "ee_y2",
            "ee_x3", "ee_y3",
            "ee_x4", "ee_y4",
            "gz"
        ])
    
    csv_path = os.path.join(output_dir, "robot_states.csv")
    
    # Initialize tracking with first frame
    frames = pipeline.wait_for_frames()
    color_frame = frames.get_color_frame()
    if not color_frame:
        print("Failed to get initial frame for tracking initialization")
        return
    
    frame = np.asanyarray(color_frame.get_data())
    success, _, bbox, points = detect_aruco_marker(frame)
    
    if not success:
        print("Failed to detect ArUco marker")
        return
    
    # Show initial points and get confirmation
    display_frame = frame.copy()
    for i, (x, y) in enumerate(points):
        cv2.circle(display_frame, (int(x), int(y)), 4, (0, 255, 0), -1)
        cv2.putText(display_frame, str(i+1), (int(x)+5, int(y)-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    cv2.putText(display_frame, "Press 'y' to confirm or 'n' to retry", 
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imshow("Tracking Initialization", display_frame)
    
    key = cv2.waitKey(0)
    if key == ord('n'):
        print("Tracking initialization canceled")
        cv2.destroyAllWindows()
        pipeline.stop()
        return
    elif key == ord('y'):
        confirmed_points = points
        tracker = initialize_csrt_tracker(frame, bbox)
        tracking_initialized = True
        cv2.destroyWindow("Tracking Initialization")
    
    # Start keyboard listener
    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    print("Keyboard listener started")
    
    # Main loop
    frame_id = 1
    frame_counter = 0
    save_frequency = 1
    
    with open(csv_path, "w", newline="") as csvfile:
        writer = None
        
        while listener.running:
            try:
                # Get current frame
                frames = pipeline.wait_for_frames()
                color_frame = frames.get_color_frame()
                if not color_frame:
                    continue
                
                frame = np.asanyarray(color_frame.get_data())
                timestamp = datetime.datetime.now().isoformat()
                
                
                # Update robot control
                controller.update(np.array(current_position))
                obs, _ = controller.get_state()
                joint_states = obs["joint_positions"]
                
                if init_poses is None:
                    init_poses = joint_states.copy()
                
                # Get robot state data
                ee_pos = obs["robot0_eef_pos"]
                ee_quat = obs["robot0_eef_quat"]
                gripper_pos = obs.get("robot0_gripper_qpos", [0.0])[0]  # Get first element if it's a list
                gripper_vel = compute_gripper_velocity([gripper_pos])  # Pass as list to maintain compatibility
                ee_vel = compute_ee_velocity(ee_pos, ee_quat)
                joint_vel = compute_joint_velocities(joint_states)
                joint_action = compute_ur3e_joint_action(ee_pos, ee_quat, current_position, joint_states)

                # Track using CSRT if initialized
                if tracking_initialized and tracker is not None:
                    success, tracked_points = track_with_csrt(tracker, frame)
                    if success:
                        confirmed_points = tracked_points
                        print(f"Tracking successful - points at: {confirmed_points}")
                        
                       
                        
                        # Determine gripper state (0 if < 0.5, 1 if >= 0.5)
                        gz_state = 1 if gripper_pos >= 0.5 else 0
                        
                        
                        
                        # Save corner coordinates and centroid if available
                        with open(ee_coords_csv_path, "a", newline="") as ee_coords_file:
                            ee_coords_writer = csv.writer(ee_coords_file)
                            row = [frame_id] + confirmed_points.flatten().tolist() + [
                                gz_state
                            ]
                            ee_coords_writer.writerow(row)
                
                # Prepare data for CSV
                ee_pos_full = np.concatenate([
                    np.asarray(ee_pos).flatten(),
                    np.asarray(ee_quat).flatten(),
                    [float(np.asarray(gripper_pos).squeeze())]
                ])
                
                ee_vel_full = np.concatenate([np.asarray(ee_vel).flatten(), [float(gripper_vel)]])
                
                # Flatten state for CSV
                flat_state = {
                    "timestamp": timestamp,
                    "cartesian_action": list(map(float, current_position)),
                    "info": {
                        "init_poses": list(map(float, init_poses)) if init_poses is not None else []
                    },
                    "joint_action": list(map(float, joint_action)),
                    "observations": {
                        "ee_pos": list(map(float, ee_pos_full)),
                        "ee_vel": list(map(float, ee_vel_full)),
                        "full_joint_pos": list(map(float, joint_states)),
                        "joint_pos": list(map(float, joint_states)),
                        "joint_vel": list(map(float, joint_vel)),
                        "robot_base_pose_in_world": list(map(float, joint_vel))
                    }
                }
                
                if writer is None:
                    writer = csv.DictWriter(csvfile, fieldnames=flat_state.keys())
                    writer.writeheader()
                
                writer.writerow(flat_state)
                
                # Save frames
                frame_counter += 1
                should_save = (frame_counter % save_frequency == 0)
                
                if should_save:
                    # Save color frame
                    color_path = os.path.join(output_dir, f"{frame_id}.png")
                    cv2.imwrite(color_path, frame)
                
                # Create output frame with tracking visualization
                output_frame = frame.copy()
                if confirmed_points is not None:
                    for i, (x, y) in enumerate(confirmed_points):
                        cv2.circle(output_frame, (int(x), int(y)), 4, (0, 255, 0), -1)
                        cv2.putText(output_frame, str(i+1), (int(x)+5, int(y)-5), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                    
                    pts = confirmed_points.reshape(-1, 1, 2).astype(np.int32)
                    cv2.polylines(output_frame, [pts], isClosed=True, color=(0, 255, 255), thickness=2)
                
                cv2.imshow("Tracking", output_frame)
                frame_id += 1
                
                if cv2.waitKey(1) & 0xFF == ord('0'):
                    break
                
            except KeyboardInterrupt:
                break
        
        # Cleanup
        cv2.destroyAllWindows()
        pipeline.stop()
        print("Teleoperation and tracking stopped")

if __name__ == "__main__":
    teleoperation()