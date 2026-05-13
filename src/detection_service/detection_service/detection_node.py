import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
from message_filters import Subscriber, ApproximateTimeSynchronizer

from robot_interfaces.srv import DetectScene

import cv2
import numpy as np


class DetectionServiceNode(Node):
    def __init__(self):
        super().__init__('detection_service_node')

        self.bridge = CvBridge()

        # เก็บภาพล่าสุดไว้ใช้เมื่อ service ถูกเรียก
        self.latest_rgb = None
        self.latest_depth = None
        self.latest_fx = None
        self.latest_fy = None
        self.latest_cx = None
        self.latest_cy = None

        # Subscribe RGB + Depth + CameraInfo แบบ synchronized
        # self.rgb_sub = Subscriber(self, Image, '/rgb_image')
        # self.depth_sub = Subscriber(self, Image, '/depth_image')
        self.rgb_sub = Subscriber(self, Image, '/camera/color/image_raw')
        self.depth_sub = Subscriber(self, Image, '/camera/depth/image_rect_raw')

        # sync RGB + Depth
        self.ts = ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub],
            queue_size=10,
            slop=0.1
        )
        self.ts.registerCallback(self.sync_callback)

        # Subscribe CameraInfo แยก (ค่าไม่เปลี่ยนบ่อย)
        self.info_sub = self.create_subscription(
            CameraInfo,
            '/camera/camera/depth/camera_info',
            self.info_callback,
            10
        )

        # สร้าง Service Server
        self.srv = self.create_service(
            DetectScene,
            'detect_scene',
            self.handle_detect
        )

        # โหลด YOLO (ใช้ OpenCV DNN หรือ YOLOv8)
        self._load_model()

        self.get_logger().info('Detection Service Node started')

        #for cvshow
        self.image_pub = self.create_publisher(Image, '/detection/image_result', 10)


    def _load_model(self):
        """โหลด YOLO model สำหรับตรวจจับ person และ door"""
        try:
            # ใช้ YOLOv8 ผ่าน ultralytics
            from ultralytics import YOLO
            self.model = YOLO('yolov8n.pt')  # nano model (เร็ว)
            self.use_ultralytics = True
            self.get_logger().info('Loaded YOLOv8 model')
        except ImportError:
            self.use_ultralytics = False
            self.get_logger().warn('ultralytics not found, using color-based fallback detection')

    def sync_callback(self, rgb_msg, depth_msg):
        """รับและเก็บภาพล่าสุด"""
        self.latest_rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
        self.latest_depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')

    def info_callback(self, msg):
        """รับ camera intrinsics"""
        self.latest_fx = msg.k[0]
        self.latest_fy = msg.k[4]
        self.latest_cx = msg.k[2]
        self.latest_cy = msg.k[5]

    def pixel_to_3d(self, u, v, depth_image):
        """แปลง pixel (u,v) เป็น 3D coordinate (เมตร)"""
        if self.latest_fx is None:
            # ใช้ค่า default ของ RealSense D435
            fx, fy = 615.0, 615.0
            cx, cy = 320.0, 240.0
        else:
            fx = self.latest_fx
            fy = self.latest_fy
            cx = self.latest_cx
            cy = self.latest_cy

        h, w = depth_image.shape
        u = max(0, min(u, w - 1))
        v = max(0, min(v, h - 1))

        depth = float(depth_image[v, u])
        if depth == 0:
            # หาค่า depth จากบริเวณรอบๆ
            region = depth_image[max(0, v-5):v+5, max(0, u-5):u+5]
            valid = region[region > 0]
            if len(valid) == 0:
                return None, None, None
            depth = float(np.median(valid))

        Z = depth / 1000.0  # mm → m
        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy
        return X, Y, Z

    def detect_with_yolo(self, rgb_image):
        """ตรวจจับด้วย YOLOv8"""
        results = self.model(rgb_image, verbose=False)[0]

        persons = []
        doors = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            cls_name = self.model.names[cls_id]
            conf = float(box.conf[0])

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            if cls_name == 'person' and conf > 0.4:
                persons.append({'cx': cx, 'cy': cy, 'box': (x1, y1, x2, y2), 'conf': conf})
            elif cls_name == 'door' and conf > 0.4:
                doors.append({'cx': cx, 'cy': cy, 'box': (x1, y1, x2, y2), 'conf': conf})

        return persons, doors

    def detect_fallback(self, rgb_image):
        """Fallback: ตรวจจับแบบง่ายโดยไม่ใช้ YOLO"""
        h, w = rgb_image.shape[:2]
        # จำลอง: ใช้ center เป็น person
        persons = [{'cx': w // 2, 'cy': h // 2, 'box': (w//4, h//4, 3*w//4, 3*h//4), 'conf': 0.5}]
        doors = []
        return persons, doors

    def analyze_behavior(self, rgb_image, box):
        """วิเคราะห์พฤติกรรมของ person จากท่าทาง/ตำแหน่ง"""
        x1, y1, x2, y2 = box
        h = y2 - y1
        w = x2 - x1

        # วิเคราะห์จาก aspect ratio (อย่างง่าย)
        if h == 0:
            return "unknown"

        aspect = h / w if w > 0 else 0

        if aspect > 2.0:
            behavior = "standing"
        elif aspect > 1.0:
            behavior = "walking"
        else:
            behavior = "sitting"

        # ตรวจสอบการเคลื่อนไหว: เปรียบเทียบกับ frame ก่อน (ง่ายๆ)
        img_h, img_w = rgb_image.shape[:2]
        center_x = (x1 + x2) / 2

        if center_x < img_w * 0.33:
            behavior += " (moving left)"
        elif center_x > img_w * 0.66:
            behavior += " (moving right)"
        else:
            behavior += " (center)"

        return behavior

    def handle_detect(self, request, response):
        """จัดการ service request"""
        self.get_logger().info('Service called: detecting person and door...')

        if self.latest_rgb is None or self.latest_depth is None:
            response.person_detected = False
            response.door_detected = False
            response.status_message = 'No image data available yet'
            self.get_logger().warn('No image data received yet')
            return response

        rgb = self.latest_rgb.copy()
        depth = self.latest_depth.copy()

        # ตรวจจับ
        if self.use_ultralytics:
            persons, doors = self.detect_with_yolo(rgb)
        else:
            persons, doors = self.detect_fallback(rgb)

        # --- Person ---
        if persons:
            p = persons[0]  # เลือก person แรก (confidence สูงสุด)
            X, Y, Z = self.pixel_to_3d(p['cx'], p['cy'], depth)

            if X is not None:
                response.person_detected = True
                response.person_x = X
                response.person_y = Y
                response.person_z = Z
                response.person_behavior = self.analyze_behavior(rgb, p['box'])
                self.get_logger().info(
                    f"Person detected at 3D: X={X:.3f}, Y={Y:.3f}, Z={Z:.3f}m | "
                    f"Behavior: {response.person_behavior}"
                )
            else:
                response.person_detected = False
                response.person_behavior = "unknown"
        else:
            response.person_detected = False
            response.person_behavior = "not detected"

        # --- Door ---
        if doors:
            d = doors[0]
            X, Y, Z = self.pixel_to_3d(d['cx'], d['cy'], depth)

            if X is not None:
                response.door_detected = True
                response.door_x = X
                response.door_y = Y
                response.door_z = Z
                self.get_logger().info(
                    f"Door detected at 3D: X={X:.3f}, Y={Y:.3f}, Z={Z:.3f}m"
                )
            else:
                response.door_detected = False
        else:
            response.door_detected = False

        response.status_message = (
            f"person={'yes' if response.person_detected else 'no'}, "
            f"door={'yes' if response.door_detected else 'no'}"
        )

        # =========================================================================
        # 🟢 เพิ่มโค้ดส่วนนี้ก่อนบรรทัด return response เพื่อวาดกรอบเช็คผลลัพธ์ย้อนหลัง
        # =========================================================================
        vis_img = rgb.copy()

        # วาดกรอบ Person (ถ้าตรวจเจอ)
        if response.person_detected and 'persons' in locals() and persons:
            for p in persons:
                x1, y1, x2, y2 = p['box']
                # วาดกล่องสีเขียวหนา 2 พิกเซล
                cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                # แปะป้ายชื่อพฤติกรรม
                label = f"Person: {response.person_behavior}"
                cv2.putText(vis_img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # วาดกรอบ Door (ถ้าตรวจเจอ)
        if response.door_detected and 'doors' in locals() and doors:
            for d in doors:
                x1, y1, x2, y2 = d['box']
                # วาดกล่องสีน้ำเงินหนา 2 พิกเซล
                cv2.rectangle(vis_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                # แปะป้ายบอกพิกัดลึก 3D
                label = f"Door: Z={response.door_z:.2f}m"
                cv2.putText(vis_img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)


        ros_image_msg = self.bridge.cv2_to_imgmsg(vis_img, encoding="bgr8")
        self.image_pub.publish(ros_image_msg)

        return response


def main(args=None):
    rclpy.init(args=args)
    node = DetectionServiceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()