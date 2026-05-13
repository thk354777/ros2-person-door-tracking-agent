cd ~/ros2_final

# Install dependencies
sudo rosdep init
rosdep update
rosdep install --from-paths src --ignore-src -r -y

# Build ทุก package
colcon build --symlink-install

# Source
source install/setup.bash

# รันทั้งระบบด้วย launch file เดียว
ros2 launch robot_bringup launch.py