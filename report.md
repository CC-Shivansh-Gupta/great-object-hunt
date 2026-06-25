# Assignment 4 — The Great Object Hunt: Short Report

## 1. How Distance Was Estimated

Distance is read from the RGBD depth camera (`/camera/depth_image`), which publishes a `32FC1` image where each pixel value is the distance to that point in metres.

When the YOLO detector finds a target, it computes the bounding-box centre `(cx, cy)`. Instead of reading a single pixel (which can be noisy or invalid), a **5×5 patch** around that centre is sampled. All non-finite and near-zero values (sensor noise / missing data) are discarded, and the **median** of the remaining valid pixels is used as the distance estimate. Median filtering makes the reading robust to depth holes and outliers that are common in simulated RGBD cameras.

```
distance = median(valid pixels in depth[cy-5:cy+5, cx-5:cx+5])
```

## 2. How Search Behaviour Works

When the user enters a target and the object is not yet visible in the camera frame, the robot enters **SEARCHING** state. It publishes a constant angular velocity (`0.3 rad/s`) with zero linear velocity, causing it to **spin in place** and sweep the camera through a full 360° arc of its surroundings. Each camera frame is run through YOLOv8 during the spin. As soon as the target class appears in any detection result, the robot immediately transitions to **TRACKING** state and stops spinning.

```
Searching...   ← target not in frame, robot spinning
Searching...
Target Found!  ← target detected, transition to TRACKING
```

## 3. How the Robot Decides When to Move and Stop

The robot uses a simple **visual servoing** control loop:

**Move decision:**  
- If the target is detected and `distance > 0.8 m`, drive forward.
- Linear speed is proportional to remaining distance: `min(0.2, (distance − 0.8) × 0.4)` m/s, so the robot naturally slows as it approaches.
- A simultaneous angular correction keeps the target centred: `angular = −0.3 × (cx − image_centre) / image_centre`. This steers the robot to face the target while approaching.

**Stop decision:**  
- When `distance ≤ 0.8 m`, zero velocity is published immediately and the state transitions to **COMPLETE**.
- The 0.8 m threshold gives a safe buffer so the robot does not collide with the object.

```
Target Locked
Distance: 2.4 m  ← approaching
Distance: 1.8 m
Distance: 1.1 m
Distance: 0.7 m  ← below threshold → STOP
Mission Completed
Target Reached Successfully
```

After completion the system automatically resets and prompts for the next target (Bonus 3 — Continuous Assistant Mode).
