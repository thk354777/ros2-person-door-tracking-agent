# ROS2 Person-Door Tracking Agent

A ROS2-based robotic system that detects and tracks persons and doors using computer vision, with AI-powered behavior analysis.

## 📋 Project Overview

This repository implements an autonomous robot system that:
- Detects persons and doors in real-time using YOLOv8
- Classifies person behavior (standing/sitting) using Google Gemini AI
- Converts 2D image coordinates to 3D world coordinates using camera calibration
- Communicates detection results via ROS2 services
- Tracks robot odometry and triggers detection based on movement

**Language Composition:** Python (97.5%), CMake (2.5%)

---

## 📁 Repository Structure

```
ros2-person-door-tracking-agent/
├── src/
│   ├── detection_service/           # Core vision detection service
│   │   ├── detection_service/
│   │   │   ├── __init__.py
│   │   │   └── detection_node.py    # Main detection logic (YOLO + Gemini)
│   │   ├── package.xml              # ROS2 package manifest
│   │   ├── setup.py                 # Python package setup
│   │   ├── setup.cfg                # Setup configuration
│   │   ├── resource/
│   │   └── test/
│   │
│   ├── robot_client/                # Robot client node
│   │   ├── robot_client/
│   │   │   ├── __init__.py
│   │   │   └── client_node.py       # Odometry monitoring & service calls
│   │   ├── package.xml
│   │   ├── setup.py
│   │   ├── setup.cfg
│   │   ├── resource/
│   │   └── test/
│   │
│   ├── robot_bringup/               # Launch configuration
│   │   ├── robot_bringup/
│   │   │   └── __init__.py
│   │   ├── launch/
│   │   │   └── launch.py            # Main launch file
│   │   ├── package.xml
│   │   ├── setup.py
│   │   ├── setup.cfg
│   │   ├── resource/
│   │   └── test/
│   │
│   └── robot_interfaces/            # ROS2 service definitions
│       ├── srv/
│       │   └── DetectScene.srv      # Service interface
│       ├── CMakeLists.txt
│       └── package.xml
│
├── .gitignore
└── README.md (original)
```

---

## 🔧 Core Packages

### 1. **detection_service** - Vision Detection Engine

**Main File:** `src/detection_service/detection_service/detection_node.py`

**Functionality:**
- Subscribes to RGB and depth camera streams
- Runs YOLOv8 models for person and door detection
- Uses Google Gemini API to classify person pose (standing/sitting)
- Converts 2D pixel coordinates to 3D world coordinates using camera intrinsics
- Publishes annotated detection results
- Provides ROS2 service for on-demand scene analysis

**Key Dependencies:**
- `rclpy` - ROS2 Python client library
- `sensor_msgs` - Camera image messages
- `cv_bridge` - OpenCV/ROS message conversion
- `ultralytics` - YOLOv8 models
- `google.genai` - Gemini AI for behavior classification

**Features:**
- Dual YOLO models: `yolov8n.pt` (general), `doors.pt` (door-specific)
- Threaded Gemini API calls for non-blocking behavior classification
- Cached detection results with thread-safe locks
- Approximate time synchronization for RGB+depth frames
- Image visualization with bounding boxes and behavior labels

---

### 2. **robot_client** - Odometry & Service Client

**Main File:** `src/robot_client/robot_client/client_node.py`

**Functionality:**
- Monitors robot odometry from `/odom` topic
- Tracks robot movement and detects when it stops
- Calls detection service every 0.3 meters of movement
- Logs detection results (person/door locations, behavior)
- Stores latest door position for distance calculations

**Key Features:**
- Movement-based service triggering (0.3m threshold)
- Stop detection (requires 5 consecutive 0.01m movements)
- Distance calculation between robot and detected door
- Asynchronous service calls for non-blocking operation

---

### 3. **robot_bringup** - Launch Configuration

**Main File:** `src/robot_bringup/launch/launch.py`

**Functionality:**
- Orchestrates system startup with timed delays
- Plays ROS2 bag files (recorded sensor data)
- Starts detection service node (2s delay after bag playback)
- Starts client node (4s delay for service readiness)

**Launch Sequence:**
```
Bag Playback Start → Wait 2s → Detection Node → Wait 2s → Client Node
```

---

### 4. **robot_interfaces** - ROS2 Service Definition

**Service Definition:** `src/robot_interfaces/srv/DetectScene.srv`

Defines the communication interface between client and detection service:
- **Request:** (empty)
- **Response:**
  - `person_detected` (bool)
  - `person_x, person_y, person_z` (float, meters)
  - `person_behavior` (string: "standing"/"sitting"/"unknown")
  - `door_detected` (bool)
  - `door_x, door_y, door_z` (float, meters)
  - `status_message` (string)

---

## 🚀 Quick Start

### Prerequisites
```bash
cd ~/ros2_final
sudo rosdep init
rosdep update
rosdep install --from-paths src --ignore-src -r -y
```

### Build
```bash
colcon build --symlink-install
```

### Run
```bash
source install/setup.bash
ros2 launch robot_bringup launch.py
```

---

## 📊 Data Flow

```
Camera (RGB + Depth)
        ↓
Detection Service:
  • YOLO: Person & Door detection
  • Gemini: Behavior classification
  • Camera Calibration: Pixel → 3D conversion
        ↓
Detection Service (ROS2 Service)
        ↓
Robot Client:
  • Monitor Odometry
  • Trigger Service (~0.3m)
  • Log Results
  • Calculate Distance to Door
```

---

## 🔐 Configuration

**Environment Variables:**
- `GEMINI_API_KEY` - Google Gemini API key (optional, disables AI if not set)

**Model Paths:**
- `~/ros2-person-door-tracking-agent/yolov8n.pt` - General object detection
- `~/ros2-person-door-tracking-agent/doors.pt` - Door-specific detection

**Topics:**
- Subscribe: `/camera/color/image_raw`, `/camera/depth/image_rect_raw`, `/camera/depth/camera_info`, `/odom`
- Publish: `/detection/image_result`

---

## 📝 Notes

- YOLOv8 confidence thresholds: Person (0.2), Door (0.4)
- Gemini behavior classification runs every 5 seconds per person
- Service response includes 3D coordinates in camera frame
- Original README contained basic setup instructions in Thai
