import numpy as np
import time
import datetime
import os
import cv2
import csv
import pyrealsense2 as rs
from pathlib import Path
from pynput import keyboard
from ur_analytic_ik import ur3e  # Add this import at the top
from urtde_controller2 import URTDEController, URTDEControllerConfig
from scipy.spatial.transform import Rotation as R

prev_ee_pos = None
prev_ee_quat = None
prev_time = None
prev_joint_pos = None
prev_joint_time = None
prev_gripper_pos = None
prev_gripper_time = None
init_poses = None  # To store the initial joint positions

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


def save_start_status(status, filename="/home/amisha/Assistive_Feeding_Gello/start_status.txt"):
    with open(filename, "w") as f:
        f.write(status)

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
        elif key.char == 'r':
            current_position[-1] = 0.8
        elif key.char == 'e':
            current_position[-1] = 0.0
        elif key.char == 'q':
            current_position = [0, 0, 0, 0, 0, 0, current_position[-1]]
    except AttributeError:
        if key == keyboard.Key.up:
            current_position[2] += STEP_SIZE
        elif key == keyboard.Key.down:
            current_position[2] -= STEP_SIZE
        elif key == keyboard.Key.left:
            current_position[4] -= STEP_SIZE
        elif key == keyboard.Key.right:
            current_position[4] += STEP_SIZE
        elif key == keyboard.Key.esc:
            save_start_status("Stopped")
            return False

def teleoperation():
    global prev_joint_pos  # so prev_joint_pos gets updated globally
    global init_poses  # To store the initial joint positions

    cfg = URTDEControllerConfig(
        task="lift", # Modified hang home position, set gripper angle to 75 degrees
        controller_type="CARTESIAN_DELTA",
        max_delta=0.06,
        mock=0,
        hostname="192.168.77.203",
        robot_port=30004,
        robot_ip="192.168.77.22",
        hz=100
    )

    controller = URTDEController(cfg, task=cfg.task)
    time.sleep(5)

    listener = keyboard.Listener(on_press=on_press)   # Start the keyboard listener
    listener.start()
    print("Keyboard listener started.")

    pipeline = rs.pipeline()    #realsense pipeline
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    # config.set_white_balance()
    
    profile = pipeline.start(config)
    time.sleep(1.0)

    for _ in range(30):
        pipeline.wait_for_frames()

    base_dir = "/home/amisha/gendp/gendp/gendp/real_world/capture_outputs/aug_19_2_mug"    #absolute path
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(os.path.join(base_dir, f"mug_{timestamp}", "camera_0", "color"), exist_ok=True)

    print("Teleoperation started. Press 'esc' to stop.")

    frame_id = 1
    frame_counter = 0
    save_frequency = 1
    csv_path = os.path.join(base_dir, f"mug_{timestamp}", "robot_states.csv")
    write_header = not os.path.exists(csv_path)

    with open(csv_path, "w", newline="") as csvfile:  # <-- "w" = overwrite
        writer = None

        while listener.running:
            try:
                controller.update(np.array(current_position))
                obs, _ = controller.get_state()
                joint_states = obs["joint_positions"]
                if init_poses is None:
                    init_poses = joint_states.copy()  # freeze the initial position
                ee_pos = obs["robot0_eef_pos"]           # [x, y, z]
                ee_quat = obs["robot0_eef_quat"]         # [qx, qy, qz, qw]
                gripper_pos = obs.get("robot0_gripper_qpos", 0.0)
                gripper_vel = compute_gripper_velocity(gripper_pos)
                ee_vel = compute_ee_velocity(ee_pos, ee_quat)  # [vx, vy, vz, wx, wy, wz]
                joint_vel = compute_joint_velocities(joint_states)
                # Compose full vectors
                ee_pos_full = np.concatenate([
                np.asarray(ee_pos).flatten(),
                np.asarray(ee_quat).flatten(),
                [float(np.asarray(gripper_pos).squeeze())]
            ])
                joint_action = compute_ur3e_joint_action(ee_pos, ee_quat, current_position, joint_states)
                ee_vel_full = np.concatenate([np.asarray(ee_vel).flatten(), [float(gripper_vel)]])

                # Prepare flat dict for CSV
                flat_state = {
                    "timestamp": datetime.datetime.now().isoformat(),
                    "cartesian_action": list(map(float, current_position)),
                    "info": {
                        "init_poses": init_poses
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
                    if write_header:
                        writer.writeheader()

                writer.writerow(flat_state)

                frame_counter += 1
                should_save = (frame_counter % save_frequency == 0)

                frames = pipeline.wait_for_frames()
                color = frames.get_color_frame()

                # Get the color sensor
                color_sensor = profile.get_device().query_sensors()[1]  # usually 1 is the RGB sensor

               # Set white balance if supported
                # if color_sensor.supports(rs.option.white_balance):
                #     color_sensor.set_option(rs.option.enable_auto_white_balance, 1.0)  # disable auto
                #     # color_sensor.set_option(rs.option.white_balance, 5500)           # set manual WB
                #     color_sensor.set_option(rs.option.exposure, 60)        # set manual exposure
                #     color_sensor.set_option(rs.option.gain, 64)        # set manual gain
                #     print("White balance set to 4600K")
                # else:
                #     print("White balance not supported on this device")
                wb_temp = 3800
                color_sensor.set_option(rs.option.white_balance, wb_temp)           # set manual WB
                color_sensor.set_option(rs.option.exposure, 125)        # set manual exposure
                color_sensor.set_option(rs.option.gain, 1)        # set manual gain
                print(f"Manual White balance set to {wb_temp}K")


                color_intr = color.profile.as_video_stream_profile().get_intrinsics()
                intr_dict = {
                    "width": color_intr.width,
                    "height": color_intr.height,
                    "ppx": color_intr.ppx,
                    "ppy": color_intr.ppy,
                    "fx": color_intr.fx,
                    "fy": color_intr.fy,
                    "model": str(color_intr.model),
                    "coeffs": list(color_intr.coeffs)
                }
                extr = color.profile.get_extrinsics_to(frames.get_depth_frame().profile)
                extr_dict = {
                    "rotation": list(extr.rotation),
                    "translation": list(extr.translation)
                }
                np.save(os.path.join(base_dir, f"mug_{timestamp}", "camera_0", "intrinsics.npy"), intr_dict)
                np.save(os.path.join(base_dir, f"mug_{timestamp}", "camera_0", "extrinsics.npy"), extr_dict)
                # print(f"Saved intrinsics and extrinsics for frame {frame_id}")

                if color:
                    color_image = np.asanyarray(color.get_data())
                    cv2.imshow("RealSense Camera", color_image)

                    if should_save:
                        color_path = os.path.join(base_dir,f"mug_{timestamp}", "camera_0", "color", f"{frame_id}.png")
                        #cv2.imwrite(color_path, color_image)
#store depth data
                        # depth_path = os.path.join(base_dir, "camera_0", "depth", f"{frame_id}.png")
                        # depth_frame = frames.get_depth_frame()
                        # if depth_frame:
                        #     depth_image = np.asanyarray(depth_frame.get_data())
                        #     cv2.imwrite(depth_path, depth_image)

                        # Save intrinsics and extrinsics as .npy
                        frame_id += 1
                    else:
                        print(f"🎥 Frame {frame_counter} displayed (not saved)")
                else:
                    print(f" Skipped frame {frame_counter} — missing color data")
                time.sleep(0.2)  # For ~10 Hz

                cv2.waitKey(1)

            except KeyboardInterrupt:
                save_start_status("Stopped")
                print("\nExiting...")
                break

    cv2.destroyAllWindows()
    pipeline.stop()
    print("Stopped RealSense pipeline")

if __name__ == "__main__":
    teleoperation()
