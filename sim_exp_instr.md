   IN THE BASE ENV:
sudo ln -sfn /usr/local/cuda-12.8 /usr/local/cuda


export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export CPATH=$CUDA_HOME/include:$CPATH
export CPLUS_INCLUDE_PATH=$CUDA_HOME/include:$CPLUS_INCLUDE_PATH
export C_INCLUDE_PATH=$CUDA_HOME/include:$C_INCLUDE_PATH
export TORCH_CUDA_ARCH_LIST="9.0"


sudo apt update
sudo apt install -y \
python3.10-dev python3-pip \
build-essential git ninja-build \
libboost-all-dev libeigen3-dev libspdlog-dev \
ros-humble-desktop
 

pip list | grep -E "torch|torchvision|torchaudio|ultralytics|sam|catkin_pkg|empy|rosdistro|rospkg|colcon"

sudo apt install python3-pip -y
sudo python3 -m pip install --upgrade setuptools pip wheel colcon-common-extensions

python3 -m pip install --upgrade pip setuptools wheel
python3 -m pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio

python3 -m pip install ultralytics 
sudo pip install -e sam2
sudo pip install -e "sam2[notebooks]"
python3 -m pip install \
    catkin_pkg empy rosdistro rospkg colcon-common-extensions \
    lark-parser "empy==3.3.4"


colcon build --symlink-install
source install/setup.bash


sudo ln -sfn /usr/local/cuda-13.0 /usr/local/cuda
export CUDA_HOME=/usr/local/cuda-13.0

export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export CPATH=$CUDA_HOME/include:$CPATH
export CPLUS_INCLUDE_PATH=$CUDA_HOME/include:$CPLUS_INCLUDE_PATH
export C_INCLUDE_PATH=$CUDA_HOME/include:$C_INCLUDE_PATH
export TORCH_CUDA_ARCH_LIST="12.0"

pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu130
pip install -U transforms3d
pip install "setuptools<75"


export UNCERTAINTY_GRASPING_ROOT=/path/to/Uncertainty_aware_grasping_ros
export PYTHONPATH="$(dirname "$UNCERTAINTY_GRASPING_ROOT"):$UNCERTAINTY_GRASPING_ROOT/PointAttN_Modified_uncertainty:$UNCERTAINTY_GRASPING_ROOT/contact_graspnet_pytorch/contact_graspnet_pytorch:${PYTHONPATH:-}"
bash run_detection.sh

source install/setup.bash
ros2 service call /strawberry_detection custom_srvs/srv/Detection3dArray "{}"


To see the transformations between frames (world, links, cameras):
    ros2 run tf2_tools view_frames












    IN A CONDA ENV:

conda deactivate 

pip install ultralytics 
sudo pip install -e sam2 
sudo pip install -e "sam2[notebooks]" 



if it is not already 1.24
    pip install --user "numpy<1.25.0,>=1.21.0"
sudo pip install ros2-numpy
pip install open3d


cd /path/to/UNCLE-Grasp
pip install catkin_pkg empy rosdistro rospkg colcon-common-extensions 
sudo apt-get update 
sudo apt-get install -y libboost-all-dev 

sudo apt install ros-humble-moveit

colcon build 
source install/setup.bash 


in conda base:
    cd isaacsim 5.0
    ./isaacsim.sh

    open latest_works.usda
    press play in sim

in conda deactivate:
    bash run_movegroup.sh
    bash run_control.sh





    bash run_detection.sh

    ros2 service type /strawberry_detection || true

    ros2 interface show custom_srvs/srv/Detection3dArray || true

    ros2 service call /strawberry_detection custom_srvs/srv/Detection3dArray "{}" 



bash run_ac_gom_dataset.sh --with-sim --headless --with-move-group --output-dir results/ac_gom_dataset_1 --output-prefix smoke --run-delay-sec 5 --enable-neighbor-monitor --scene-runs 5 --max-strawberries 3 --max-grasps-per-strawberry 2

The simulation launch uses Isaac's live `/joint_states` and the `arm_control`
trajectory action servers. Do not start a separate mock `ros2_control_node` or
controller spawners alongside it; they create competing joint-state sources
and duplicate trajectory action servers.