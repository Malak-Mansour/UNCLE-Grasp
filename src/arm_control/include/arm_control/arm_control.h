#ifndef _ARM_CONTROL_H_
#define _ARM_CONTROL_H_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <iostream>
#include <vector>
#include <map>
#include <mutex>
#include <limits>
#include <sstream>
#include <deque>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <rclcpp/wait_for_message.hpp>
#include <Eigen/Eigen>
#include <sensor_msgs/msg/joint_state.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <nav_msgs/msg/path.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <trajectory_msgs/msg/joint_trajectory_point.hpp>
#include <control_msgs/action/follow_joint_trajectory.hpp>
#ifdef ARM_CONTROL_HAVE_NAV2_MSGS
#include <nav2_msgs/nav2_msgs/action/dummy_behavior.hpp>
#endif
#include <custom_srvs/srv/detection3d_array.hpp>
#include <custom_srvs/srv/execute_ac_gom_trial.hpp>

#include <vision_msgs/msg/detection3_d_array.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>
#include <geometry_msgs/msg/transform_stamped.hpp>


#include <arm_control/utils.h>

#include <kdl/tree.hpp>
#include <kdl/chain.hpp>
#include <kdl/frames.hpp>
#include <kdl/jntarray.hpp>
#include <kdl/chainiksolverpos_lma.hpp>
#include <kdl/chainfksolverpos_recursive.hpp>
#include <kdl_parser/kdl_parser.hpp>

#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <moveit/planning_scene/planning_scene.h>
#include <moveit/robot_model_loader/robot_model_loader.h>
#include <moveit/robot_model/robot_model.h>
#include <moveit/robot_state/robot_state.h>
#include <moveit/planning_scene_monitor/planning_scene_monitor.h>

const int NUM_JOINTS = 7;
const std::map<std::string, int> JOINT_NAME_TO_INDEX = {
    {"joint1", 0},
    {"joint2", 1},
    {"joint3", 2},
    {"joint4", 3},
    {"joint5", 4},
    {"joint6", 5},
    {"jointGripper", 6}};

const std::vector<std::string> JOINT_NAMES = {
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "jointGripper"};

const std::pair<double, double> JOINT_LIMITS[NUM_JOINTS] = {
    std::pair<double, double>(-90.0 / 180.0 * M_PI, 90.0 / 180.0 * M_PI),
    std::pair<double, double>(0.0 / 180.0 * M_PI, 180.0 / 180.0 * M_PI),
    std::pair<double, double>(-165.0 / 180.0 * M_PI, 0.0 / 180.0 * M_PI),
    std::pair<double, double>(-80.0 / 180.0 * M_PI, 80.0 / 180.0 * M_PI),
    std::pair<double, double>(-85.0 / 180.0 * M_PI, 85.0 / 180.0 * M_PI),
    std::pair<double, double>(-160.0 / 180.0 * M_PI, 160.0 / 180.0 * M_PI),
    std::pair<double, double>(-M_PI, M_PI),
};

// const std::vector<double> READY_ANGLE {
//   1.5706, 2.0957, -1.8991, 1.3747, -0.0007, 1.5706, -0.5
// };

// const std::vector<double> READY_ANGLE{
//     0.5221, 2.0178, -2.3042, 1.3054, 0.4342, 0.7043, -0.5};

// const std::vector<double> READY_ANGLE{
//     0.0, 0.5, -0.3, -0.54, 0.0, 0.0, -0.5};

const std::vector<double> READY_ANGLE{
    0.0, 1.5, -1.0, -0.54, 0.0, 0.0, -0.5};

const std::vector<double> REST_ANGLE{
    0.0,  0.0, -0.01, -0.08,  0.0,  0.0};


const float z_offset = -0.03;

const Eigen::Vector3d READY_POS(-0.05, 0.0, 0.5);
const Eigen::Quaterniond READY_Q(1.0, 0.0, 0.0, 0.0);
const Eigen::Vector3d PRE_GRASP_POS_OFFSET(-0.18, 0.0, z_offset);
const Eigen::Vector3d GRASP_POS_OFFSET(-0.11, 0.0, z_offset);
const Eigen::Vector3d POST_GRASP_POS_OFFSET(-0.18, 0.0, z_offset);
// const Eigen::Vector3d PRE_GRASP_POS_OFFSET(0.0, 0.0, z_offset);
// const Eigen::Vector3d GRASP_POS_OFFSET(0.0, 0.0, z_offset);
// const Eigen::Vector3d POST_GRASP_POS_OFFSET(0.0, 0.0, z_offset);
const Eigen::Vector3d DROP_POS(0.169731, -0.000488873, 0.344692);
const Eigen::Quaterniond DROP_Q(0.935899, 0.0019444, 0.352263, -3.9261e-05);

const int CONTACT_SENSOR_ROW = 6;
const int CONTACT_SENSOR_COL = 5;


class ArmControl : public rclcpp::Node
{
private:
    struct AcGomControllerPreset
    {
        int id = 0;
        std::string name;
        double approach_time_scale = 1.0;
        double lift_time_scale = 1.0;
        double gripper_open_position = -0.9;
        double gripper_closed_position = -0.2;
        double grip_close_start_ratio = 0.7;
        double wrist_rotation_deg = 0.0;
    };

    struct AcGomTrialMonitor
    {
        bool active = false;
        bool collision_detected = false;
        std::string current_phase = "idle";
        std::string collision_phase;
        double peak_contact_stator = 0.0;
        double peak_contact_mover = 0.0;
        double grasp_contact_stator = 0.0;
        double grasp_contact_mover = 0.0;
        double lift_contact_stator = 0.0;
        double lift_contact_mover = 0.0;
        double grasp_joint_position = std::numeric_limits<double>::quiet_NaN();
        double lift_joint_position = std::numeric_limits<double>::quiet_NaN();
        double final_joint_position = std::numeric_limits<double>::quiet_NaN();
        double pose_position_error = std::numeric_limits<double>::quiet_NaN();
        double pose_rotation_error_deg = std::numeric_limits<double>::quiet_NaN();
        bool contact_after_grasp = false;
        bool contact_after_lift = false;
    };

    
    enum FSM_STATE
    {
        RESTED,
        INIT,
        PERCEPT,
        GRASP,
        RETURN,
        ERROR
    };

    enum GraspResult
    {
        IDLE,
        IN_PROGRESS,
        IN_PROGRESS_RETRY,
        NO_PATH,
        SUCCESS,
        MISS
    };

    enum ControlMode
    { 
        MOVEIT,
        DIFFUSION_POLICY
    };

    class Sleeper {
        double start_time_ = 0;
        double duration_ = 0;
        rclcpp::Clock::SharedPtr clock_;
    public:
        void setClock(rclcpp::Clock::SharedPtr clock) {
            clock_ = clock;
        }
        void start(double duration) {
            // duration in seconds
            duration_ = duration;
            start_time_ = clock_->now().seconds();
        };
        bool done() {
            double now = clock_->now().seconds();
            return now - start_time_ > duration_;
        };
    };

    // flags
    FSM_STATE fsm_state_ = RESTED;
    bool initialized_ = false;
    bool returned_ = false;
    bool joint_state_received_ = false;
    bool enable_fsm_ = true;
    bool enable_dataset_service_ = false;
    int grasp_state_ = IDLE;
    ControlMode control_mode_ = MOVEIT;
    bool simulation_;
    bool use_diffusion_grasp_ = false;
    bool init_traj_published_ = false;
    bool return_traj_published_ = false;
    bool robot_ready_ = false;
    bool waiting_for_perception_ = false;
    std::shared_ptr<Eigen::Isometry3d> selected_obj_ = nullptr;
    std::shared_ptr<Eigen::Isometry3d> obj_being_grasped_ = nullptr;
    std::deque<Eigen::Isometry3d> pending_grasps_;

    // kdl solver
    KDL::Tree kdl_tree_;
    KDL::Chain kdl_chain_;
    std::unique_ptr<KDL::ChainIkSolverPos_LMA> kdl_ik_solver_;
    std::unique_ptr<KDL::ChainFkSolverPos_recursive> kdl_fk_solver_;

    // joint information
    mutable std::mutex joint_state_mutex_;
    std::atomic<std::uint64_t> joint_state_update_count_{0};
    std::vector<double> joint_angles_, joint_vel_, joint_effort_;
    Eigen::Isometry3d cur_pose_, last_pose_;
    std::chrono::high_resolution_clock::time_point cur_pose_time_, last_pose_time_;

    // topic names
    std::string joint_angle_topic_;
    std::string object_topic_;
    std::string joint_command_topic_;
    std::string object_pose_topic_;
    std::string contact_sensor_topic_;
    std::string contact_sensor_image_topic_;
    std::string contact_sensor_mover_topic_;
    std::string contact_sensor_mover_image_topic_;
    std::string scene_reset_topic_;
    std::string scene_ready_topic_;
    std::string task_finish_topic_;
    std::string action_sequence_topic_;
    std::string joint_trajectory_topic_;
    std::string end_effector_path_topic_;
    std::string planned_joint_traj_topic_;

    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
    std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
    rclcpp::TimerBase::SharedPtr transform_timer_;
    Eigen::Vector3d base_translation_;
    Eigen::Quaterniond base_rotation_;
    int object_num;

    // timers
    rclcpp::TimerBase::SharedPtr command_timer_;
    rclcpp::TimerBase::SharedPtr fsm_timer_;

    // subscriptions
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_angle_sub_;
    rclcpp::Subscription<vision_msgs::msg::Detection3DArray>::SharedPtr object_sub_;
    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr contact_sensor_sub_;
    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr contact_sensor_mover_sub_;
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr action_sequence_sub_;
    rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr joint_trajectory_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr robot_description_sub_;
    rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr robot_ready_sub_;

    // publishers
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_command_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr object_pose_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr contact_sensor_image_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr contact_sensor_mover_image_pub_;
    rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr scene_reset_pub_;
    rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr scene_ready_pub_;
    rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr task_finish_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr end_effector_path_pub_;
    rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr planned_joint_traj_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pick_done_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr emergency_stop_pub_;
    rclcpp::Service<custom_srvs::srv::ExecuteAcGomTrial>::SharedPtr ac_gom_trial_service_;

    // moveit
    std::shared_ptr<moveit::planning_interface::MoveGroupInterface> manipulator_move_group_;
    std::shared_ptr<moveit::planning_interface::MoveGroupInterface> gripper_move_group_;
    std::shared_ptr<moveit::planning_interface::MoveGroupInterface> manipulator_gripper_move_group_;
    std::shared_ptr<moveit::planning_interface::PlanningSceneInterface> planning_scene_interface_;
    moveit::core::RobotModelConstPtr robot_model_;
    robot_model_loader::RobotModelLoaderPtr robot_model_loader_;
    moveit::core::RobotStatePtr robot_state_;
    planning_scene_monitor::PlanningSceneMonitorPtr planning_scene_monitor_;

    // action sequence from diffusion policy
    nav_msgs::msg::Path::SharedPtr action_sequence_;
    trajectory_msgs::msg::JointTrajectory::SharedPtr joint_trajectories_;

    // sleeper
    Sleeper sleeper;

    // callbacks
    void queryTFTransform();
    void jointAngleCallback(const sensor_msgs::msg::JointState::SharedPtr msg);
    void objectCallback(const vision_msgs::msg::Detection3DArray::SharedPtr msg);
    void contactSensorCallback(const std_msgs::msg::Float32MultiArray::SharedPtr msg);
    void contactSensorMoverCallback(const std_msgs::msg::Float32MultiArray::SharedPtr msg);
    void actionSequenceCallback(const nav_msgs::msg::Path::SharedPtr msg);
    void jointTrajectoryCallback(const trajectory_msgs::msg::JointTrajectory::SharedPtr msg);
    void robotDescriptionCallback(const std_msgs::msg::String::SharedPtr msg);
    void realExecResultCallback(const std_msgs::msg::String::SharedPtr msg);
    void robotReadyCallback(const std_msgs::msg::Empty::SharedPtr msg);
    void publishJointCommand();
    void fsmCallback();

    // grasp callback
    void executeGrasp(const Eigen::Quaterniond object_q, const Eigen::Vector3d object_pos);

    // helper functions
    void addGripperToPlan(
        moveit::planning_interface::MoveGroupInterface::Plan &manipulation_plan,
        std::string gripper_joint_name,
        double gripper_start,
        double gripper_end,
        double gripper_init = 0.0);
    void addManipulatorToPlan(
        moveit::planning_interface::MoveGroupInterface::Plan &gripper_plan,
        const std::vector<std::string> manipulator_joint_names,
        const std::vector<double> manipulator_joint_angles);

    // z1 related
    rclcpp_action::Client<control_msgs::action::FollowJointTrajectory>::SharedPtr z1_traj_client_;
    std::shared_ptr<control_msgs::action::FollowJointTrajectory::Goal> z1_traj_request_;
    bool z1ControllerDoneCallback(
        const rclcpp_action::ClientGoalHandle<control_msgs::action::FollowJointTrajectory>::WrappedResult& wrapped_result
    );

    // execute planned trajectory
    bool executePlan(
        const moveit::planning_interface::MoveGroupInterface::Plan& plan,
        FSM_STATE type);
    bool publishInitTraj();
    bool publishReturnTraj(); 

    // diffusion policy 
#ifdef ARM_CONTROL_HAVE_NAV2_MSGS
    using DiffusionPolicyAction = nav2_msgs::action::DummyBehavior;

    rclcpp_action::Client<DiffusionPolicyAction>::SharedPtr diffusion_policy_client_;
    std::shared_ptr<DiffusionPolicyAction::Goal> diffusion_policy_request_;
    bool diffusionPolicyDoneCallback(
        const rclcpp_action::ClientGoalHandle<DiffusionPolicyAction>::WrappedResult& wrapped_result
    );
#endif
    bool requestDiffusionPolicy();

    // object detection
    rclcpp::Client<custom_srvs::srv::Detection3dArray>::SharedPtr detection_client_;
    void requestDetection();

    // AC-GOM dataset execution
    std::map<int, AcGomControllerPreset> ac_gom_controller_presets_;
    std::mutex ac_gom_trial_mutex_;
    AcGomTrialMonitor ac_gom_trial_monitor_;
    std::vector<float> latest_contact_sensor_;
    std::vector<float> latest_contact_sensor_mover_;
    double ac_gom_contact_threshold_ = 1.0;
    double ac_gom_success_gripper_threshold_ = -0.25;
    std::string ac_gom_neighbor_contact_state_path_;

    void loadAcGomControllerPresets();
    void handleAcGomTrialRequest(
        const std::shared_ptr<custom_srvs::srv::ExecuteAcGomTrial::Request> request,
        std::shared_ptr<custom_srvs::srv::ExecuteAcGomTrial::Response> response);
    bool executeAcGomTrial(
        const geometry_msgs::msg::Pose &grasp_pose,
        const AcGomControllerPreset &preset,
        custom_srvs::srv::ExecuteAcGomTrial::Response &response);
    bool planAndExecutePose(
        const Eigen::Vector3d &target_pos,
        const Eigen::Quaterniond &target_q,
        double time_scale,
        double gripper_target,
        double gripper_init_ratio,
        const std::string &phase_name,
        bool update_pose_error_metrics,
        const Eigen::Vector3d *commanded_grasp_pos = nullptr,
        const Eigen::Quaterniond *commanded_grasp_q = nullptr);
    bool moveToReadyPose(double gripper_target);
    void scalePlanTiming(
        moveit::planning_interface::MoveGroupInterface::Plan &plan,
        double time_scale);
    Eigen::Quaterniond applyWristRotation(
        const Eigen::Quaterniond &base_q,
        double wrist_rotation_deg) const;
    bool populateMoveGroupStartStateFromTrackedJoints(
        moveit::planning_interface::MoveGroupInterface &move_group,
        const std::string &phase_name) const;
    std::vector<double> getPlanningSceneJointAnglesSnapshot() const;
    std::vector<double> getTrackedJointAnglesSnapshot() const;
    std::uint64_t getTrackedJointStateUpdateCount() const;
    void waitForTrackedJointStateAdvance(
        std::uint64_t baseline_update_count,
        double timeout_sec) const;
    void resetAcGomTrialMonitor();
    void beginAcGomTrialPhase(const std::string &phase_name);
    void endAcGomTrial();
    double currentContactSum(const std::vector<float> &values) const;
    std::int64_t readAcGomNeighborContactEventCount() const;
    bool detectAcGomNeighborContactSince(std::int64_t start_event_count) const;
    void fillAcGomResponsePreset(
        const AcGomControllerPreset &preset,
        custom_srvs::srv::ExecuteAcGomTrial::Response &response) const;
    void fillAcGomFailure(
        custom_srvs::srv::ExecuteAcGomTrial::Response &response,
        const std::string &failure_reason) const;

public:
    ArmControl(
        bool sim,
        bool use_diffusion_grasp = false,
        bool enable_fsm = true,
        bool enable_dataset_service = false);

    bool init();
    bool inverseKinematics(
        const Eigen::Vector3d &end_pos,
        const Eigen::Matrix3d &end_rot,
        Eigen::VectorXd &joint_angles,
        const Eigen::VectorXd init_joint_angles = Eigen::VectorXd::Zero(6));

    void forwardKinematics(
        const Eigen::VectorXd &joint_angles,
        Eigen::Vector3d &end_pos,
        Eigen::Matrix3d &end_rot);

    double toSecond(builtin_interfaces::msg::Time stamp) {
        return stamp.sec + stamp.nanosec * 1.0e-9;
    }

    double toSecond(builtin_interfaces::msg::Duration duration) {
        return duration.sec + duration.nanosec * 1.0e-9;
    }

    bool updateObstacles();

    void printFSMState() {
        std::string state_str[6] = {        
            "RESTED",
            "INIT",
            "PERCEPT",
            "GRASP",
            "RETURN",
            "ERROR"
        };
        std::stringstream stream;
        stream << "[FSM]: state: " + state_str[int(fsm_state_)];
        RCLCPP_INFO(get_logger(), stream.str().data());
    }

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};
#endif
