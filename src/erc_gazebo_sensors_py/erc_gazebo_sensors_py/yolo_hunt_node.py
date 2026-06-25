import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge

import cv2
import numpy as np
import threading
import time

from ultralytics import YOLO

# States
WAITING   = 'WAITING'
SEARCHING = 'SEARCHING'
TRACKING  = 'TRACKING'
COMPLETE  = 'COMPLETE'

STOP_DISTANCE  = 0.8   # metres — stop this close to target
LINEAR_SPEED   = 0.2   # m/s forward
ANGULAR_SPEED  = 0.3   # rad/s — search spin and centering gain
DEPTH_REGION   = 5     # pixel radius for median depth sample


class YoloHuntNode(Node):

    def __init__(self):
        super().__init__('yolo_hunt_node')

        self.model = YOLO('yolov8s.pt')
        self.get_logger().info('YOLO model loaded')

        self.bridge = CvBridge()

        self.image_sub = self.create_subscription(
            Image, 'camera/image', self.image_callback, 1)
        self.depth_sub = self.create_subscription(
            Image, 'camera/depth_image', self.depth_callback, 1)

        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)

        self.latest_frame = None
        self.latest_depth = None
        self.frame_lock   = threading.Lock()
        self.depth_lock   = threading.Lock()

        self.target = None
        self.state  = WAITING

        self.running = True
        self.prev_time = time.time()

        # Thread for spinning ROS callbacks
        self.spin_thread = threading.Thread(
            target=self._spin_loop, daemon=True)
        self.spin_thread.start()

        # Thread for reading user target input
        self.input_thread = threading.Thread(
            target=self._input_loop, daemon=True)
        self.input_thread.start()

    # ------------------------------------------------------------------ #
    #  Background threads                                                  #
    # ------------------------------------------------------------------ #

    def _spin_loop(self):
        while rclpy.ok() and self.running:
            rclpy.spin_once(self, timeout_sec=0.05)

    def _input_loop(self):
        """Stage 1 — let user type a target at any time."""
        while self.running:
            try:
                target = input('Enter target object: ').strip().lower()
            except EOFError:
                # non-interactive mode — just wait
                time.sleep(1.0)
                continue
            if not target:
                continue
            self.target = target
            self.state  = SEARCHING
            print(f'Searching for: {self.target}')

    # ------------------------------------------------------------------ #
    #  Sensor callbacks                                                    #
    # ------------------------------------------------------------------ #

    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        with self.frame_lock:
            self.latest_frame = frame

    def depth_callback(self, msg):
        depth = self.bridge.imgmsg_to_cv2(msg, '32FC1')
        with self.depth_lock:
            self.latest_depth = depth

    # ------------------------------------------------------------------ #
    #  Depth estimation (Stage 2) — median over small patch               #
    # ------------------------------------------------------------------ #

    def _get_distance(self, cx, cy):
        with self.depth_lock:
            if self.latest_depth is None:
                return None
            depth = self.latest_depth.copy()

        h, w = depth.shape
        r = DEPTH_REGION
        y1, y2 = max(0, cy - r), min(h, cy + r + 1)
        x1, x2 = max(0, cx - r), min(w, cx + r + 1)
        patch = depth[y1:y2, x1:x2]

        valid = patch[np.isfinite(patch) & (patch > 0.01)]
        if valid.size == 0:
            return None
        return float(np.median(valid))

    # ------------------------------------------------------------------ #
    #  Robot motion helpers                                                #
    # ------------------------------------------------------------------ #

    def _publish_vel(self, linear=0.0, angular=0.0):
        msg = Twist()
        msg.linear.x  = float(linear)
        msg.angular.z = float(angular)
        self.cmd_pub.publish(msg)

    def _stop(self):
        self._publish_vel(0.0, 0.0)

    # ------------------------------------------------------------------ #
    #  YOLO detection                                                      #
    # ------------------------------------------------------------------ #

    def _run_yolo(self, frame):
        results = self.model(frame, conf=0.35, imgsz=320, verbose=False)
        detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                class_id   = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = self.model.names[class_id]
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                detections.append({
                    'name': class_name,
                    'conf': confidence,
                    'box':  (x1, y1, x2, y2),
                    'cx':   cx,
                    'cy':   cy,
                })
        return detections

    # ------------------------------------------------------------------ #
    #  Draw frame with dashboard                                           #
    # ------------------------------------------------------------------ #

    def _draw(self, frame, detections, distance, status):
        for d in detections:
            x1, y1, x2, y2 = d['box']
            color = (0, 200, 255) if d['name'] == self.target else (100, 100, 100)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{d['name']} {d['conf']:.2f}"
            cv2.putText(frame, label, (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            cv2.circle(frame, (d['cx'], d['cy']), 4, color, -1)

        current_time = time.time()
        fps = 1.0 / max(current_time - self.prev_time, 1e-6)
        self.prev_time = current_time

        dw = 280
        dash = np.zeros((frame.shape[0], dw, 3), dtype=np.uint8)

        def put(text, y, color=(255, 255, 255)):
            cv2.putText(dash, text, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

        put('Mission Control', 28, (0, 255, 255))
        put(f"TARGET  : {self.target or 'none'}", 65)
        put(f"STATUS  : {status}", 100,
            (0, 255, 0) if status == 'TRACKING' else
            (0, 165, 255) if status == 'SEARCHING' else (200, 200, 200))
        dist_str = f"{distance:.2f} m" if distance else "---"
        put(f"DISTANCE: {dist_str}", 135)
        put(f"MODE    : {self.state}", 170)
        put(f"FPS     : {fps:.1f}", 210, (0, 255, 0))

        return np.hstack((frame, dash))

    # ------------------------------------------------------------------ #
    #  Main display / control loop                                         #
    # ------------------------------------------------------------------ #

    def display_image(self):
        cv2.namedWindow('Object Hunt', cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow('Object Hunt', 1200, 600)

        while rclpy.ok() and self.running:
            with self.frame_lock:
                frame = None if self.latest_frame is None else self.latest_frame.copy()

            if frame is None:
                if cv2.waitKey(30) & 0xFF in (ord('q'), 27):
                    break
                continue

            distance   = None
            status     = self.state
            detections = []

            if self.state == WAITING:
                combined = self._draw(frame, [], None, 'WAITING')

            elif self.state == SEARCHING:
                # Stage 3 — spin to scan
                detections = self._run_yolo(frame)
                target_det = next(
                    (d for d in detections if d['name'] == self.target), None)

                if target_det:
                    self.state = TRACKING
                    print('Target Found!')
                else:
                    print('Searching...')
                    self._publish_vel(angular=ANGULAR_SPEED)

                combined = self._draw(frame, detections, None, 'SEARCHING')

            elif self.state == TRACKING:
                # Stage 5 — approach target  /  Stage 6 — stop
                detections = self._run_yolo(frame)
                target_det = next(
                    (d for d in detections if d['name'] == self.target), None)

                if target_det is None:
                    # Lost target — go back to searching
                    self._publish_vel(angular=ANGULAR_SPEED)
                    self.state = SEARCHING
                    combined = self._draw(frame, detections, None, 'SEARCHING')
                else:
                    cx = target_det['cx']
                    cy = target_det['cy']
                    distance = self._get_distance(cx, cy)

                    if distance is not None:
                        print(f'Distance to {self.target}: {distance:.2f} m')

                    img_center_x = frame.shape[1] // 2
                    # Angular error: positive = target is to the right
                    error_x = (cx - img_center_x) / img_center_x

                    if distance is not None and distance < STOP_DISTANCE:
                        # Stage 6 — mission complete
                        self._stop()
                        self.state = COMPLETE
                        print('\nMission Completed')
                        print('Target Reached Successfully')
                        combined = self._draw(frame, detections, distance, 'COMPLETE')
                    else:
                        # Stage 5 — drive toward target, keep it centred
                        print('Target Locked')
                        linear  = LINEAR_SPEED if distance is None else min(
                            LINEAR_SPEED, (distance - STOP_DISTANCE) * 0.4)
                        angular = -ANGULAR_SPEED * error_x
                        self._publish_vel(linear, angular)
                        combined = self._draw(frame, detections, distance, 'TRACKING')

            elif self.state == COMPLETE:
                self._stop()
                combined = self._draw(frame, [], None, 'COMPLETE')
                # Bonus 3 — reset so input thread can accept next target
                self.target = None
                self.state  = WAITING

            cv2.imshow('Object Hunt', combined)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                self.running = False
                break

        self._stop()
        cv2.destroyAllWindows()

    def stop(self):
        self.running = False
        self._stop()
        if self.spin_thread.is_alive():
            self.spin_thread.join(timeout=1.0)


def main(args=None):
    import sys
    print('OpenCV Version:', cv2.__version__)
    rclpy.init(args=args)
    node = YoloHuntNode()

    # Allow: ros2 run ... yolo_hunt_node -- --target fire_hydrant
    target_arg = None
    raw = sys.argv[1:]
    if '--target' in raw:
        idx = raw.index('--target')
        if idx + 1 < len(raw):
            target_arg = raw[idx + 1]

    if target_arg:
        node.target = target_arg.lower()
        node.state  = SEARCHING
        print(f'Searching for: {node.target}')

    try:
        node.display_image()
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
