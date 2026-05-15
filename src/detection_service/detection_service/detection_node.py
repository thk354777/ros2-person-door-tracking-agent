import os
import io
import cv2
import time
import math
import queue
import threading
import numpy as np

import rclpy

from pathlib import Path

from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup

from sensor_msgs.msg import Image, CameraInfo

from cv_bridge import CvBridge

from message_filters import Subscriber
from message_filters import ApproximateTimeSynchronizer

from robot_interfaces.srv import DetectScene

from PIL import Image as PILImage

# =========================================================
# GEMINI
# =========================================================

from google import genai
from google.genai import types

from dotenv import load_dotenv
import os

load_dotenv()


# =========================================================
# NODE
# =========================================================

class DetectionServiceNode(Node):

    def __init__(self):

        super().__init__('detection_service_node')

        self.get_logger().info("Starting Detection Node...")

        self.callback_group = ReentrantCallbackGroup()

        self.bridge = CvBridge()

        # =====================================================
        # CACHE
        # =====================================================

        self.latest_rgb = None
        self.latest_depth = None

        self.latest_persons = []
        self.latest_doors = []

        self._data_lock = threading.Lock()

        # =====================================================
        # CAMERA INTRINSICS
        # =====================================================

        self.latest_fx = None
        self.latest_fy = None
        self.latest_cx = None
        self.latest_cy = None

        # =====================================================
        # GEMINI
        # =====================================================

        api_key = os.getenv("GEMINI_API_KEY")

        if api_key is None:

            self.get_logger().warn(
                "GEMINI_API_KEY not found -> behavior = unknown"
            )

            self.use_gemini = False

        else:

            self.gemini_client = genai.Client(
                api_key=api_key
            )

            self.use_gemini = True

            self.get_logger().info("Gemini client ready")

        # =====================================================
        # BEHAVIOR CACHE
        # =====================================================

        self.last_behavior = "unknown"

        self.last_agent_time = 0.0

        self.agent_interval = 5.0

        self.is_agent_running = False

        self._behavior_lock = threading.Lock()

        # =====================================================
        # LOAD YOLO
        # =====================================================

        self._load_model()

        # =====================================================
        # IMAGE SYNC
        # =====================================================

        self.rgb_sub = Subscriber(
            self,
            Image,
            '/camera/color/image_raw'
        )

        self.depth_sub = Subscriber(
            self,
            Image,
            '/camera/depth/image_rect_raw'
        )

        self.ts = ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub],
            queue_size=10,
            slop=0.1
        )

        self.ts.registerCallback(
            self.sync_callback
        )

        # =====================================================
        # CAMERA INFO
        # =====================================================

        self.info_sub = self.create_subscription(
            CameraInfo,
            '/camera/depth/camera_info',
            self.info_callback,
            10,
            callback_group=self.callback_group
        )

        # =====================================================
        # SERVICE
        # =====================================================

        self.srv = self.create_service(
            DetectScene,
            'detect_scene',
            self.handle_detect,
            callback_group=self.callback_group
        )

        # =====================================================
        # RESULT IMAGE
        # =====================================================

        self.image_pub = self.create_publisher(
            Image,
            '/detection/image_result',
            10
        )

        self.get_logger().info(
            "Detection Node Started"
        )

    # =========================================================
    # LOAD MODELS
    # =========================================================

    def _load_model(self):

        try:

            from ultralytics import YOLO

            ROOT_DIR = Path.home() / "ros2-person-door-tracking-agent"

            yolo_path = str(ROOT_DIR / "yolov8n.pt")

            door_path = str(ROOT_DIR / "doors.pt")

            self.get_logger().info(
                f"YOLO PATH: {yolo_path}"
            )

            self.get_logger().info(
                f"DOOR PATH: {door_path}"
            )

            self.general_model = YOLO(yolo_path)

            self.get_logger().info(
                "Loaded yolov8n.pt"
            )

            self.door_model = YOLO(door_path)

            self.get_logger().info(
                "Loaded doors.pt"
            )

            self.use_ultralytics = True

            self.get_logger().info(
                "YOLO READY"
            )

        except Exception as e:

            self.use_ultralytics = False

            self.get_logger().error(
                f"Model Load Error: {repr(e)}"
            )

    # =========================================================
    # SYNC CALLBACK
    # =========================================================

    def sync_callback(self, rgb_msg, depth_msg):

        try:

            rgb_image = self.bridge.imgmsg_to_cv2(
                rgb_msg,
                desired_encoding='bgr8'
            )

            depth_image = self.bridge.imgmsg_to_cv2(
                depth_msg,
                desired_encoding='passthrough'
            )

            with self._data_lock:

                self.latest_rgb = rgb_image.copy()

                self.latest_depth = depth_image.copy()

            if self.use_ultralytics:

                persons, doors = self.detect_with_yolo(
                    rgb_image
                )

                with self._data_lock:

                    self.latest_persons = persons

                    self.latest_doors = doors

            # =================================================
            # DRAW
            # =================================================

            draw_img = rgb_image.copy()

            with self._data_lock:

                persons_draw = list(self.latest_persons)

                doors_draw = list(self.latest_doors)

            # =================================================
            # PERSONS
            # =================================================

            for p in persons_draw:

                x1, y1, x2, y2 = p['box']

                cv2.rectangle(
                    draw_img,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                label = f"{p['behavior']}"

                cv2.putText(
                    draw_img,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            # =================================================
            # DOORS
            # =================================================

            for d in doors_draw:

                x1, y1, x2, y2 = d['box']

                cv2.rectangle(
                    draw_img,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 0),
                    2
                )

                cv2.putText(
                    draw_img,
                    "door",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 0, 0),
                    2
                )

            self.image_pub.publish(
                self.bridge.cv2_to_imgmsg(
                    draw_img,
                    encoding='bgr8'
                )
            )

        except Exception as e:

            self.get_logger().error(
                f"sync_callback error: {repr(e)}"
            )

    # =========================================================
    # GEMINI
    # =========================================================

    def run_pose_classifier(self, crop_bgr):

        if not self.use_gemini:
            return "unknown"

        now = time.time()

        with self._behavior_lock:

            if (now - self.last_agent_time) < self.agent_interval:
                return self.last_behavior

            if self.is_agent_running:
                return self.last_behavior

            self.is_agent_running = True

        thread = threading.Thread(
            target=self._pose_worker,
            args=(crop_bgr.copy(), now),
            daemon=True
        )

        thread.start()

        return self.last_behavior

    # =========================================================
    # GEMINI WORKER
    # =========================================================

    def _pose_worker(self, crop_bgr, invoke_time):

        try:

            if crop_bgr is None:
                return

            if crop_bgr.size == 0:
                return

            crop_rgb = cv2.cvtColor(
                crop_bgr,
                cv2.COLOR_BGR2RGB
            )

            crop_rgb = cv2.resize(
                crop_rgb,
                (224, 224)
            )

            img_byte_arr = io.BytesIO()

            PILImage.fromarray(crop_rgb).save(
                img_byte_arr,
                format='PNG'
            )

            image_bytes = img_byte_arr.getvalue()

            image_part = types.Part.from_bytes(
                data=image_bytes,
                mime_type='image/png'
            )

            response = self.gemini_client.models.generate_content(
                model='gemini-3.1-flash-lite',
                contents=[
                    (
                        "Analyze the person pose carefully.\n"
                        "Answer ONLY one word:\n"
                        "standing\n"
                        "or\n"
                        "sitting"
                    ),
                    image_part
                ]
            )

            text = response.text.strip().lower()

            behavior = "unknown"

            if "standing" in text:
                behavior = "standing"

            elif "sitting" in text:
                behavior = "sitting"

            with self._behavior_lock:

                self.last_behavior = behavior

                self.last_agent_time = invoke_time

            self.get_logger().info(
                f"[PoseClassifier] {behavior}"
            )

        except Exception as e:

            self.get_logger().error(
                f"Pose worker error: {repr(e)}"
            )

        finally:

            with self._behavior_lock:

                self.is_agent_running = False

    # =========================================================
    # YOLO DETECTION
    # =========================================================

    def detect_with_yolo(self, rgb_image):

        persons = []

        doors = []

        try:

            # =================================================
            # PERSON
            # =================================================

            results = self.general_model(
                rgb_image,
                conf=0.2,
                verbose=False
            )[0]

            for box in results.boxes:

                cls_id = int(box.cls[0])

                class_name = self.general_model.names[
                    cls_id
                ]

                if class_name != 'person':
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                crop = rgb_image[
                    y1:y2,
                    x1:x2
                ]

                behavior = self.run_pose_classifier(
                    crop
                )

                persons.append({
                    'cx': (x1 + x2) // 2,
                    'cy': (y1 + y2) // 2,
                    'box': (x1, y1, x2, y2),
                    'behavior': behavior,
                    'area': (
                        (x2 - x1)
                        * (y2 - y1)
                    )
                })

            # =================================================
            # DOOR
            # =================================================

            door_results = self.door_model(
                rgb_image,
                conf=0.4,
                verbose=False
            )[0]

            for box in door_results.boxes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                doors.append({
                    'cx': (x1 + x2) // 2,
                    'cy': (y1 + y2) // 2,
                    'box': (x1, y1, x2, y2),
                    'area': (
                        (x2 - x1)
                        * (y2 - y1)
                    )
                })

            self.get_logger().info(
                f"Persons={len(persons)} | Doors={len(doors)}"
            )

        except Exception as e:

            self.get_logger().error(
                f"YOLO error: {repr(e)}"
            )

        persons = sorted(
            persons,
            key=lambda x: x['area'],
            reverse=True
        )

        doors = sorted(
            doors,
            key=lambda x: x['area'],
            reverse=True
        )

        return persons, doors

    # =========================================================
    # SERVICE HANDLER
    # =========================================================

    def handle_detect(self, request, response):

        with self._data_lock:

            persons = list(self.latest_persons)

            doors = list(self.latest_doors)

            depth = (
                self.latest_depth.copy()
                if self.latest_depth is not None
                else None
            )

        # =====================================================
        # PERSON
        # =====================================================

        if persons:

            p = persons[0]

            response.person_detected = True

            response.person_behavior = p['behavior']

            X, Y, Z = self.pixel_to_3d(
                p['cx'],
                p['cy'],
                depth
            )

            if X is not None:

                response.person_x = float(X)
                response.person_y = float(Y)
                response.person_z = float(Z)

            else:

                response.person_x = 0.0
                response.person_y = 0.0
                response.person_z = 0.0

        else:

            response.person_detected = False

            response.person_behavior = ""

            response.person_x = 0.0
            response.person_y = 0.0
            response.person_z = 0.0

        # =====================================================
        # DOOR
        # =====================================================

        if doors:

            d = doors[0]

            response.door_detected = True

            X, Y, Z = self.pixel_to_3d(
                d['cx'],
                d['cy'],
                depth
            )

            if X is not None:

                response.door_x = float(X)
                response.door_y = float(Y)
                response.door_z = float(Z)

            else:

                response.door_x = 0.0
                response.door_y = 0.0
                response.door_z = 0.0

        else:

            response.door_detected = False

            response.door_x = 0.0
            response.door_y = 0.0
            response.door_z = 0.0

        # =====================================================
        # STATUS
        # =====================================================

        response.status_message = (
            f"persons={len(persons)}, "
            f"doors={len(doors)}"
        )

        return response

    # =========================================================
    # CAMERA INFO
    # =========================================================

    def info_callback(self, msg):

        self.latest_fx = msg.k[0]
        self.latest_fy = msg.k[4]
        self.latest_cx = msg.k[2]
        self.latest_cy = msg.k[5]

    # =========================================================
    # PIXEL -> 3D
    # =========================================================

    def pixel_to_3d(self, u, v, depth_image):

        if self.latest_fx is None:
            return None, None, None

        if depth_image is None:
            return None, None, None

        h, w = depth_image.shape

        u = int(np.clip(u, 0, w - 1))
        v = int(np.clip(v, 0, h - 1))

        depth = float(depth_image[v, u])

        if depth <= 0:
            return None, None, None

        Z = depth / 1000.0

        X = (
            (u - self.latest_cx)
            * Z
            / self.latest_fx
        )

        Y = (
            (v - self.latest_cy)
            * Z
            / self.latest_fy
        )

        return X, Y, Z


# =========================================================
# MAIN
# =========================================================

def main(args=None):

    rclpy.init(args=args)

    node = DetectionServiceNode()

    executor = MultiThreadedExecutor()

    executor.add_node(node)

    try:

        executor.spin()

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        rclpy.shutdown()


if __name__ == '__main__':

    main()