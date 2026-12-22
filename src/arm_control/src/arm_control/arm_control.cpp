#include <arm_control/arm_control.h>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <chrono>
#include <cmath>
#include <fstream>
#include <thread>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

ArmControl::ArmControl(bool sim, bool use_diffusion_grasp, bool enable_fsm, bool enable_dataset_service)
    : Node("arm_control")
{
    // define QoS
    rclcpp::QoS qos(10);
    qos.reliability(RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT);
    qos.durability(RMW_QOS_POLICY_DURABILITY_VOLATILE);

    // get parameters
    this->declare_parameter("joint_angle_topic", "joint_states");
    joint_angle_topic_ = this->get_parameter("joint_angle_topic").as_string();
    this->declare_parameter("object_topic", "grasp_poses");
    object_topic_ = this->get_parameter("object_topic").as_string();
    this->declare_parameter("joint_command_topic", "joint_command");
    joint_command_topic_ = this->get_parameter("joint_command_topic").as_string();
    this->declare_parameter("object_pose_topic", "object_pose");
    object_pose_topic_ = this->get_parameter("object_pose_topic").as_string();
    this->declare_parameter("contact_sensor_topic", "contact_sensor");
    contact_sensor_topic_ = this->get_parameter("contact_sensor_topic").as_string();
    this->declare_parameter("contact_sensor_image_topic", "contact_sensor_image");
    contact_sensor_image_topic_ = this->get_parameter("contact_sensor_image_topic").as_string();
    this->declare_parameter("contact_sensor_mover_topic", "contact_sensor_mover");
    contact_sensor_mover_topic_ = this->get_parameter("contact_sensor_mover_topic").as_string();
    this->declare_parameter("contact_sensor_mover_image_topic", "contact_sensor_mover_image");
    contact_sensor_mover_image_topic_ = this->get_parameter("contact_sensor_mover_image_topic").as_string();
    this->declare_parameter("scene_reset_topic", "reset");
    scene_reset_topic_ = this->get_parameter("scene_reset_topic").as_string();
    this->declare_parameter("scene_ready_topic", "ready");
    scene_ready_topic_ = this->get_parameter("scene_ready_topic").as_string();
    this->declare_parameter("task_finish_topic", "finish");
    task_finish_topic_ = this->get_parameter("task_finish_topic").as_string();
    this->declare_parameter("action_sequence_topic", "diffusion_actions");
    action_sequence_topic_ = this->get_parameter("action_sequence_topic").as_string();
    this->declare_parameter("joint_trajectory_topic", "diffusion_joint_trajectories");
    joint_trajectory_topic_ = this->get_parameter("joint_trajectory_topic").as_string();
    this->declare_parameter("end_effector_path_topic", "end_effector_path");
    end_effector_path_topic_ = this->get_parameter("end_effector_path_topic").as_string();
    this->declare_parameter("planned_joint_traj_topic", "planned_joint_traj");
    planned_joint_traj_topic_ = this->get_parameter("planned_joint_traj_topic").as_string();
    this->declare_parameter("ac_gom_contact_threshold", 1.0);
    this->declare_parameter("ac_gom_success_gripper_threshold", -0.25);
    this->declare_parameter(
        "ac_gom_neighbor_contact_state_path",
        "/tmp/ac_gom_neighbor_contact_state.txt");

    this->declare_parameter("control_mode", "moveit");
    std::string mode = this->get_parameter("control_mode").as_string();
    if (mode == "moveit") {
        control_mode_ = MOVEIT;
        RCLCPP_WARN(
            this->get_logger(), "[ArmControl] using moveit"
        );
    } else if (mode == "diffusion_policy") {
        control_mode_ = DIFFUSION_POLICY;
        RCLCPP_WARN(
            this->get_logger(), "[ArmControl] using diffusion policy"
        );
    }

    // tf publisher
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

    rclcpp::QoS joint_state_qos(50);
    joint_state_qos.reliability(RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT);
    joint_state_qos.durability(RMW_QOS_POLICY_DURABILITY_VOLATILE);

    // subscriptions
    joint_angle_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
        joint_angle_topic_, joint_state_qos, std::bind(&ArmControl::jointAngleCallback, this, std::placeholders::_1));
    contact_sensor_sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
        contact_sensor_topic_, qos, std::bind(&ArmControl::contactSensorCallback, this, std::placeholders::_1));
    contact_sensor_mover_sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
        contact_sensor_mover_topic_, qos, std::bind(&ArmControl::contactSensorMoverCallback, this, std::placeholders::_1));
    action_sequence_sub_ = this->create_subscription<nav_msgs::msg::Path>(
        action_sequence_topic_, qos, std::bind(&ArmControl::actionSequenceCallback, this, std::placeholders::_1));
    joint_trajectory_sub_ = this->create_subscription<trajectory_msgs::msg::JointTrajectory>(
        joint_trajectory_topic_, qos, std::bind(&ArmControl::jointTrajectoryCallback, this, std::placeholders::_1));
    robot_ready_sub_ = this->create_subscription<std_msgs::msg::Empty>(
        "robot_ready", qos, std::bind(&ArmControl::robotReadyCallback, this, std::placeholders::_1));

    
     // Create the tf buffer
    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
    // Create the tf listener and attach it to the buffer
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    object_num = 0;

    transform_timer_ = this->create_wall_timer(
        std::chrono::milliseconds(100), 
        std::bind(&ArmControl::queryTFTransform, this));

    // publisher
    qos.reliability(RMW_QOS_POLICY_RELIABILITY_RELIABLE);
    joint_command_pub_ = this->create_publisher<sensor_msgs::msg::JointState>(
        joint_command_topic_, qos);
    object_pose_pub_ = this->create_publisher<geometry_msgs::msg::PoseArray>(
        object_pose_topic_, qos);
    contact_sensor_image_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
        contact_sensor_image_topic_, qos);
    contact_sensor_mover_image_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
        contact_sensor_mover_image_topic_, qos);
    scene_reset_pub_ = this->create_publisher<std_msgs::msg::Empty>(
        scene_reset_topic_, qos);
    scene_ready_pub_ = this->create_publisher<std_msgs::msg::Empty>(
        scene_ready_topic_, qos);
    task_finish_pub_ = this->create_publisher<std_msgs::msg::Empty>(
        task_finish_topic_, qos);
    end_effector_path_pub_ = this->create_publisher<nav_msgs::msg::Path>(
        end_effector_path_topic_, qos);
    planned_joint_traj_pub_ = this->create_publisher<trajectory_msgs::msg::JointTrajectory>(
        planned_joint_traj_topic_, qos);
    pick_done_pub_ = this->create_publisher<std_msgs::msg::String>(
        "task_cmd", qos);
    emergency_stop_pub_ = this->create_publisher<std_msgs::msg::Bool>(
        "emergency_stop", qos);

    // robot description
    qos.reliable();
    qos.transient_local();
    robot_description_sub_ = this->create_subscription<std_msgs::msg::String>(
        "/robot_description", qos, std::bind(&ArmControl::robotDescriptionCallback, this, std::placeholders::_1));

    qos.keep_last(1);
    qos.best_effort();
    qos.durability_volatile();
    // object_sub_ = this->create_subscription<vision_msgs::msg::Detection3DArray>(
    //     object_topic_, qos, std::bind(&ArmControl::objectCallback, this, std::placeholders::_1));

    // timer
    command_timer_ = this->create_wall_timer(
      std::chrono::milliseconds(10), std::bind(&ArmControl::publishJointCommand, this));
    enable_fsm_ = enable_fsm;
    if (enable_fsm_) {
        fsm_timer_ = this->create_wall_timer(
          std::chrono::milliseconds(10), std::bind(&ArmControl::fsmCallback, this));
    }

    // joint states
    joint_angles_.resize(NUM_JOINTS, 0);
    joint_vel_.resize(NUM_JOINTS, 0);
    joint_effort_.resize(NUM_JOINTS, 0);

    // flags
    simulation_ = sim;
    use_diffusion_grasp_ = use_diffusion_grasp;
    enable_dataset_service_ = enable_dataset_service;
    initialized_ = false;
    returned_ = true;
    grasp_state_ = IDLE;
    robot_ready_ = false;
    if (simulation_) {
        robot_ready_ = true;
    }

#ifndef ARM_CONTROL_HAVE_NAV2_MSGS
    if (control_mode_ == DIFFUSION_POLICY || use_diffusion_grasp_) {
        RCLCPP_WARN(
            this->get_logger(),
            "[ArmControl] nav2_msgs is unavailable. Diffusion policy action support is disabled for this build."
        );
    }
#endif

    // sleeper
    sleeper.setClock(this->get_clock());
    ac_gom_contact_threshold_ = this->get_parameter("ac_gom_contact_threshold").as_double();
    ac_gom_success_gripper_threshold_ = this->get_parameter("ac_gom_success_gripper_threshold").as_double();
    ac_gom_neighbor_contact_state_path_ =
        this->get_parameter("ac_gom_neighbor_contact_state_path").as_string();
    latest_contact_sensor_.assign(CONTACT_SENSOR_ROW * CONTACT_SENSOR_COL, 0.0f);
    latest_contact_sensor_mover_.assign(CONTACT_SENSOR_ROW * CONTACT_SENSOR_COL, 0.0f);

    if (enable_dataset_service_) {
        loadAcGomControllerPresets();
        ac_gom_trial_service_ = this->create_service<custom_srvs::srv::ExecuteAcGomTrial>(
            "execute_ac_gom_trial",
            std::bind(&ArmControl::handleAcGomTrialRequest, this, std::placeholders::_1, std::placeholders::_2));
    }
}

bool ArmControl::init() {
    manipulator_move_group_ = std::make_shared<moveit::planning_interface::MoveGroupInterface>(
        moveit::planning_interface::MoveGroupInterface(shared_from_this(), "manipulator"));
    gripper_move_group_ = std::make_shared<moveit::planning_interface::MoveGroupInterface>(
        moveit::planning_interface::MoveGroupInterface(shared_from_this(), "gripper"));
    manipulator_gripper_move_group_ = std::make_shared<moveit::planning_interface::MoveGroupInterface>(
        moveit::planning_interface::MoveGroupInterface(shared_from_this(), "manipulator_gripper"));
    planning_scene_interface_ = std::make_shared<moveit::planning_interface::PlanningSceneInterface>();

    // start scene monitor
    robot_model_loader_ = std::shared_ptr<robot_model_loader::RobotModelLoader>(
        new robot_model_loader::RobotModelLoader(this->shared_from_this(), "robot_description"));
    robot_model_ = robot_model_loader_->getModel();
    robot_state_ = std::make_shared<moveit::core::RobotState>(robot_model_);
    planning_scene_monitor_ = std::shared_ptr<planning_scene_monitor::PlanningSceneMonitor>(
        new planning_scene_monitor::PlanningSceneMonitor(this->shared_from_this(), robot_model_loader_, "obstacle_monitor"));
    planning_scene_monitor_->startSceneMonitor("/monitored_planning_scene");
    planning_scene_monitor_->startWorldGeometryMonitor();
    planning_scene_monitor_->startStateMonitor();
    updateObstacles();

    // set up z1 client
    if (!simulation_) {
        z1_traj_client_ = rclcpp_action::create_client<control_msgs::action::FollowJointTrajectory>(
            shared_from_this(),
            "z1_execute_trajectory");
        z1_traj_request_ = std::make_shared<control_msgs::action::FollowJointTrajectory::Goal>();
    }

#ifdef ARM_CONTROL_HAVE_NAV2_MSGS
    // diffusion policy action
    diffusion_policy_client_ = rclcpp_action::create_client<DiffusionPolicyAction>(
        shared_from_this(),
        "diffusion_policy_execution");
    diffusion_policy_request_ = std::make_shared<DiffusionPolicyAction::Goal>();
#endif

    // detection service
     detection_client_ = this->create_client<custom_srvs::srv::Detection3dArray>("strawberry_detection");

    return true;
}

void ArmControl::loadAcGomControllerPresets() {
    std::string default_config_path = "ac_gom_controllers.yaml";
    try {
        default_config_path =
            ament_index_cpp::get_package_share_directory("arm_control") + "/config/ac_gom_controllers.yaml";
    } catch (const std::exception &ex) {
        RCLCPP_WARN(
            this->get_logger(),
            "[AC-GOM] Failed to resolve installed controller config path: %s",
            ex.what());
    }

    this->declare_parameter("ac_gom_controller_config", default_config_path);
    const std::string config_path = this->get_parameter("ac_gom_controller_config").as_string();

    YAML::Node root = YAML::LoadFile(config_path);
    const YAML::Node controllers = root["controllers"];
    if (!controllers || !controllers.IsSequence()) {
        throw std::runtime_error("[AC-GOM] controllers list missing from config: " + config_path);
    }
    if (controllers.size() != 5) {
        throw std::runtime_error("[AC-GOM] controller config must define exactly five presets.");
    }

    ac_gom_controller_presets_.clear();
    for (const auto &controller : controllers) {
        AcGomControllerPreset preset;
        preset.id = controller["id"].as<int>();
        preset.name = controller["name"].as<std::string>();
        preset.approach_time_scale = controller["approach_time_scale"].as<double>();
        preset.lift_time_scale = controller["lift_time_scale"].as<double>();
        preset.gripper_open_position = controller["gripper_open_position"].as<double>();
        preset.gripper_closed_position = controller["gripper_closed_position"].as<double>();
        preset.grip_close_start_ratio = controller["grip_close_start_ratio"].as<double>();
        preset.wrist_rotation_deg = controller["wrist_rotation_deg"].as<double>();
        ac_gom_controller_presets_[preset.id] = preset;
    }

    RCLCPP_INFO(
        this->get_logger(),
        "[AC-GOM] Loaded %zu controller presets from %s",
        ac_gom_controller_presets_.size(),
        config_path.c_str());
}

void ArmControl::resetAcGomTrialMonitor() {
    ac_gom_trial_monitor_ = AcGomTrialMonitor{};
    ac_gom_trial_monitor_.active = true;
}

void ArmControl::beginAcGomTrialPhase(const std::string &phase_name) {
    ac_gom_trial_monitor_.current_phase = phase_name;
}

void ArmControl::endAcGomTrial() {
    ac_gom_trial_monitor_.active = false;
    ac_gom_trial_monitor_.current_phase = "idle";
}

double ArmControl::currentContactSum(const std::vector<float> &values) const {
    double sum = 0.0;
    for (const float value : values) {
        sum += static_cast<double>(value);
    }
    return sum;
}

std::int64_t ArmControl::readAcGomNeighborContactEventCount() const {
    std::ifstream input(ac_gom_neighbor_contact_state_path_);
    if (!input.is_open()) {
        return -1;
    }

    std::string line;
    while (std::getline(input, line)) {
        constexpr char prefix[] = "event_count=";
        if (line.rfind(prefix, 0) != 0) {
            continue;
        }

        try {
            return std::stoll(line.substr(sizeof(prefix) - 1));
        } catch (const std::exception &) {
            return -1;
        }
    }

    return -1;
}

bool ArmControl::detectAcGomNeighborContactSince(std::int64_t start_event_count) const {
    if (start_event_count < 0) {
        return false;
    }
    const std::int64_t current_event_count = readAcGomNeighborContactEventCount();
    return current_event_count >= 0 && current_event_count > start_event_count;
}

void ArmControl::fillAcGomResponsePreset(
    const AcGomControllerPreset &preset,
    custom_srvs::srv::ExecuteAcGomTrial::Response &response) const {
    response.controller_name = preset.name;
    response.approach_time_scale = preset.approach_time_scale;
    response.lift_time_scale = preset.lift_time_scale;
    response.gripper_open_position = preset.gripper_open_position;
    response.gripper_closed_position = preset.gripper_closed_position;
    response.grip_close_start_ratio = preset.grip_close_start_ratio;
    response.wrist_rotation_deg = preset.wrist_rotation_deg;
}

void ArmControl::fillAcGomFailure(
    custom_srvs::srv::ExecuteAcGomTrial::Response &response,
    const std::string &failure_reason) const {
    response.planning_success = false;
    response.success = false;
    response.failure_reason = failure_reason;
}

Eigen::Quaterniond ArmControl::applyWristRotation(
    const Eigen::Quaterniond &base_q,
    double wrist_rotation_deg) const {
    const double angle_rad = wrist_rotation_deg * M_PI / 180.0;
    Eigen::Matrix3d rotated =
        base_q.toRotationMatrix() *
        Eigen::AngleAxisd(angle_rad, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    Eigen::Quaterniond q(rotated);
    q.normalize();
    return q;
}

void ArmControl::scalePlanTiming(
    moveit::planning_interface::MoveGroupInterface::Plan &plan,
    double time_scale) {
    const double scale = std::max(0.05, time_scale);
    for (auto &point : plan.trajectory_.joint_trajectory.points) {
        const double scaled_seconds = toSecond(point.time_from_start) * scale;
        builtin_interfaces::msg::Duration scaled_duration;
        scaled_duration.sec = static_cast<int32_t>(std::floor(scaled_seconds));
        scaled_duration.nanosec = static_cast<uint32_t>(
            (scaled_seconds - static_cast<double>(scaled_duration.sec)) * 1.0e9);
        point.time_from_start = scaled_duration;
        for (double &velocity : point.velocities) {
            velocity /= scale;
        }
        for (double &acceleration : point.accelerations) {
            acceleration /= (scale * scale);
        }
    }
}

bool ArmControl::populateMoveGroupStartStateFromTrackedJoints(
    moveit::planning_interface::MoveGroupInterface &move_group,
    const std::string &phase_name) const {
    std::vector<double> joint_angles_snapshot = getTrackedJointAnglesSnapshot();
    if (joint_angles_snapshot.empty()) {
        joint_angles_snapshot = getPlanningSceneJointAnglesSnapshot();
    }
    if (joint_angles_snapshot.empty()) {
        RCLCPP_ERROR(
            this->get_logger(),
            "[AC-GOM] Cannot plan %s: no joint state has been received yet",
            phase_name.c_str());
        return false;
    }

    moveit::core::RobotState start_state(robot_model_);
    start_state.setToDefaultValues();
    for (std::size_t i = 0; i < JOINT_NAMES.size(); ++i) {
        start_state.setJointPositions(JOINT_NAMES[i], &joint_angles_snapshot[i]);
    }
    start_state.update();
    move_group.setStartState(start_state);
    return true;
}

std::vector<double> ArmControl::getPlanningSceneJointAnglesSnapshot() const {
    if (planning_scene_monitor_ == nullptr) {
        return {};
    }

    const auto state_monitor = planning_scene_monitor_->getStateMonitor();
    if (state_monitor == nullptr) {
        return {};
    }

    const moveit::core::RobotStatePtr current_state = state_monitor->getCurrentState();
    if (current_state == nullptr) {
        return {};
    }

    std::vector<double> joint_angles_snapshot(NUM_JOINTS, 0.0);
    for (std::size_t i = 0; i < JOINT_NAMES.size(); ++i) {
        joint_angles_snapshot[i] = current_state->getVariablePosition(JOINT_NAMES[i]);
    }
    return joint_angles_snapshot;
}

bool ArmControl::planAndExecutePose(
    const Eigen::Vector3d &target_pos,
    const Eigen::Quaterniond &target_q,
    double time_scale,
    double gripper_target,
    double gripper_init_ratio,
    const std::string &phase_name,
    bool update_pose_error_metrics,
    const Eigen::Vector3d *commanded_grasp_pos,
    const Eigen::Quaterniond *commanded_grasp_q) {
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    geometry_msgs::msg::Pose moveit_target;
    moveit_target.position.x = target_pos.x();
    moveit_target.position.y = target_pos.y();
    moveit_target.position.z = target_pos.z();
    moveit_target.orientation.x = target_q.x();
    moveit_target.orientation.y = target_q.y();
    moveit_target.orientation.z = target_q.z();
    moveit_target.orientation.w = target_q.w();

    beginAcGomTrialPhase(phase_name);
    manipulator_move_group_->setStartStateToCurrentState();
    manipulator_move_group_->clearPoseTargets();
    manipulator_move_group_->setPoseTarget(moveit_target);
    bool success = static_cast<bool>(manipulator_move_group_->plan(plan));
    if (!success) {
        RCLCPP_ERROR(
            this->get_logger(),
            "[AC-GOM] Planning failed during phase %s",
            phase_name.c_str());
        return false;
    }

    scalePlanTiming(plan, time_scale);
    double gripper_start = 0.0;
    bool have_gripper_start = false;

    const std::vector<double> planning_scene_joint_values = getPlanningSceneJointAnglesSnapshot();
    if (!planning_scene_joint_values.empty()) {
        gripper_start = planning_scene_joint_values.back();
        have_gripper_start = true;
    }

    if (!have_gripper_start) {
        const std::vector<double> tracked_joint_values = getTrackedJointAnglesSnapshot();
        if (!tracked_joint_values.empty()) {
            gripper_start = tracked_joint_values.back();
            have_gripper_start = true;
        }
    }

    if (!have_gripper_start) {
        const std::vector<double> gripper_joint_values = gripper_move_group_->getCurrentJointValues();
        if (!gripper_joint_values.empty()) {
            gripper_start = gripper_joint_values[0];
            have_gripper_start = true;
        }
    }

    if (!have_gripper_start) {
        RCLCPP_ERROR(
            this->get_logger(),
            "[AC-GOM] Cannot execute %s: gripper joint state is unavailable",
            phase_name.c_str());
        return false;
    }

    const std::uint64_t joint_state_baseline = getTrackedJointStateUpdateCount();
    addGripperToPlan(
        plan,
        gripper_move_group_->getJointNames()[0],
        gripper_start,
        gripper_target,
        gripper_init_ratio);

    success = executePlan(plan, GRASP);
    if (!success) {
        RCLCPP_ERROR(
            this->get_logger(),
            "[AC-GOM] Execution failed during phase %s",
            phase_name.c_str());
        return false;
    }

    waitForTrackedJointStateAdvance(joint_state_baseline, 1.0);

    this->get_clock()->sleep_for(rclcpp::Duration::from_seconds(0.5));

    if (update_pose_error_metrics && commanded_grasp_pos != nullptr && commanded_grasp_q != nullptr) {
        Eigen::Isometry3d measured_pose = cur_pose_;
        const Eigen::Vector3d measured_pos = measured_pose.translation();
        Eigen::Quaterniond measured_q(measured_pose.linear());
        Eigen::Quaterniond q_error = measured_q * commanded_grasp_q->conjugate();
        q_error.normalize();
        const double w = std::min(1.0, std::max(-1.0, q_error.w()));
        ac_gom_trial_monitor_.pose_position_error = (measured_pos - *commanded_grasp_pos).norm();
        ac_gom_trial_monitor_.pose_rotation_error_deg = std::abs(2.0 * std::acos(w)) * 180.0 / M_PI;
    }

    return true;
}

std::vector<double> ArmControl::getTrackedJointAnglesSnapshot() const {
    std::lock_guard<std::mutex> guard(joint_state_mutex_);
    if (!joint_state_received_) {
        return {};
    }
    return joint_angles_;
}

std::uint64_t ArmControl::getTrackedJointStateUpdateCount() const {
    return joint_state_update_count_.load(std::memory_order_acquire);
}

void ArmControl::waitForTrackedJointStateAdvance(
    std::uint64_t baseline_update_count,
    double timeout_sec) const {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_sec);
    while (std::chrono::steady_clock::now() < deadline) {
        if (joint_state_update_count_.load(std::memory_order_acquire) > baseline_update_count) {
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

bool ArmControl::moveToReadyPose(double gripper_target) {
    return planAndExecutePose(
        READY_POS,
        READY_Q,
        1.0,
        gripper_target,
        0.0,
        "ready",
        false);
}

void ArmControl::handleAcGomTrialRequest(
    const std::shared_ptr<custom_srvs::srv::ExecuteAcGomTrial::Request> request,
    std::shared_ptr<custom_srvs::srv::ExecuteAcGomTrial::Response> response) {
    std::lock_guard<std::mutex> guard(ac_gom_trial_mutex_);

    auto preset_it = ac_gom_controller_presets_.find(request->controller_id);
    if (preset_it == ac_gom_controller_presets_.end()) {
        fillAcGomFailure(*response, "unknown_controller_id");
        response->failure_reason = "unknown_controller_id";
        return;
    }

    fillAcGomResponsePreset(preset_it->second, *response);
    executeAcGomTrial(request->grasp_pose, preset_it->second, *response);
}

bool ArmControl::executeAcGomTrial(
    const geometry_msgs::msg::Pose &grasp_pose,
    const AcGomControllerPreset &preset,
    custom_srvs::srv::ExecuteAcGomTrial::Response &response) {
    response.executed = false;
    response.planning_success = false;
    response.success = false;
    response.collision = false;
    response.slip = false;
    response.neighbor_collision = false;
    response.failure_reason = "";
    response.collision_phase = "";

    Eigen::Vector3d object_pos(
        grasp_pose.position.x,
        grasp_pose.position.y,
        grasp_pose.position.z);
    Eigen::Quaterniond object_q(
        grasp_pose.orientation.w,
        grasp_pose.orientation.x,
        grasp_pose.orientation.y,
        grasp_pose.orientation.z);
    object_q.normalize();
    object_q = applyWristRotation(object_q, preset.wrist_rotation_deg);

    if (!moveToReadyPose(preset.gripper_open_position)) {
        fillAcGomFailure(response, "failed_to_reach_ready_pose");
        return false;
    }

    resetAcGomTrialMonitor();
    const std::int64_t neighbor_contact_start_count = readAcGomNeighborContactEventCount();

    const Eigen::Matrix3d object_rot = object_q.toRotationMatrix();
    const Eigen::Vector3d pre_grasp_pos = object_pos + object_rot * PRE_GRASP_POS_OFFSET;
    if (!planAndExecutePose(
            pre_grasp_pos,
            object_q,
            preset.approach_time_scale,
            preset.gripper_open_position,
            0.0,
            "pre_grasp",
            false)) {
        response.collision = ac_gom_trial_monitor_.collision_detected;
        response.collision_phase = ac_gom_trial_monitor_.collision_phase;
        response.neighbor_collision = detectAcGomNeighborContactSince(neighbor_contact_start_count);
        fillAcGomFailure(response, "pre_grasp_failed");
        moveToReadyPose(preset.gripper_open_position);
        endAcGomTrial();
        return false;
    }

    const Eigen::Vector3d commanded_grasp_pos = object_pos + object_rot * GRASP_POS_OFFSET;
    const bool grasp_ok = planAndExecutePose(
        commanded_grasp_pos,
        object_q,
        preset.approach_time_scale,
        preset.gripper_closed_position,
        preset.grip_close_start_ratio,
        "approach",
        true,
        &commanded_grasp_pos,
        &object_q);
    response.executed = true;
    if (!grasp_ok) {
        response.collision = ac_gom_trial_monitor_.collision_detected;
        response.collision_phase = ac_gom_trial_monitor_.collision_phase;
        response.neighbor_collision = detectAcGomNeighborContactSince(neighbor_contact_start_count);
        fillAcGomFailure(response, "grasp_execution_failed");
        moveToReadyPose(preset.gripper_open_position);
        endAcGomTrial();
        return false;
    }

    this->get_clock()->sleep_for(rclcpp::Duration::from_seconds(1.0));
    ac_gom_trial_monitor_.grasp_joint_position = joint_angles_.back();
    ac_gom_trial_monitor_.grasp_contact_stator =
        std::max(ac_gom_trial_monitor_.grasp_contact_stator, currentContactSum(latest_contact_sensor_));
    ac_gom_trial_monitor_.grasp_contact_mover =
        std::max(ac_gom_trial_monitor_.grasp_contact_mover, currentContactSum(latest_contact_sensor_mover_));
    ac_gom_trial_monitor_.contact_after_grasp =
        (ac_gom_trial_monitor_.grasp_joint_position < ac_gom_success_gripper_threshold_) ||
        (std::max(ac_gom_trial_monitor_.grasp_contact_stator, ac_gom_trial_monitor_.grasp_contact_mover) >
         ac_gom_contact_threshold_);

    const double lift_gripper_target = std::min(joint_angles_.back() + 0.1, preset.gripper_closed_position);
    const Eigen::Vector3d lift_pos = object_pos + READY_Q.toRotationMatrix() * POST_GRASP_POS_OFFSET;
    const bool lift_ok = planAndExecutePose(
        lift_pos,
        READY_Q,
        preset.lift_time_scale,
        lift_gripper_target,
        0.0,
        "lift",
        false);
    ac_gom_trial_monitor_.lift_joint_position = joint_angles_.back();
    ac_gom_trial_monitor_.lift_contact_stator =
        std::max(ac_gom_trial_monitor_.lift_contact_stator, currentContactSum(latest_contact_sensor_));
    ac_gom_trial_monitor_.lift_contact_mover =
        std::max(ac_gom_trial_monitor_.lift_contact_mover, currentContactSum(latest_contact_sensor_mover_));
    ac_gom_trial_monitor_.contact_after_lift =
        (ac_gom_trial_monitor_.lift_joint_position < ac_gom_success_gripper_threshold_) ||
        (std::max(ac_gom_trial_monitor_.lift_contact_stator, ac_gom_trial_monitor_.lift_contact_mover) >
         ac_gom_contact_threshold_);

    response.planning_success = grasp_ok && lift_ok;
    response.collision = ac_gom_trial_monitor_.collision_detected;
    response.collision_phase = ac_gom_trial_monitor_.collision_phase;
    response.success =
        response.planning_success &&
        !response.collision &&
        ac_gom_trial_monitor_.contact_after_lift;
    response.slip =
        response.planning_success &&
        ac_gom_trial_monitor_.contact_after_grasp &&
        !ac_gom_trial_monitor_.contact_after_lift;
    response.neighbor_collision = detectAcGomNeighborContactSince(neighbor_contact_start_count);

    response.grasp_joint_position = ac_gom_trial_monitor_.grasp_joint_position;
    response.lift_joint_position = ac_gom_trial_monitor_.lift_joint_position;
    response.peak_contact_stator = ac_gom_trial_monitor_.peak_contact_stator;
    response.peak_contact_mover = ac_gom_trial_monitor_.peak_contact_mover;
    response.grasp_contact_stator = ac_gom_trial_monitor_.grasp_contact_stator;
    response.grasp_contact_mover = ac_gom_trial_monitor_.grasp_contact_mover;
    response.lift_contact_stator = ac_gom_trial_monitor_.lift_contact_stator;
    response.lift_contact_mover = ac_gom_trial_monitor_.lift_contact_mover;
    response.pose_position_error = ac_gom_trial_monitor_.pose_position_error;
    response.pose_rotation_error_deg = ac_gom_trial_monitor_.pose_rotation_error_deg;

    if (!response.planning_success && response.failure_reason.empty()) {
        response.failure_reason = "lift_execution_failed";
    }

    if (response.success) {
        planAndExecutePose(
            DROP_POS,
            DROP_Q,
            1.0,
            preset.gripper_open_position,
            0.9,
            "drop",
            false);
    }
    moveToReadyPose(preset.gripper_open_position);
    ac_gom_trial_monitor_.final_joint_position = joint_angles_.back();
    response.final_joint_position = ac_gom_trial_monitor_.final_joint_position;
    endAcGomTrial();
    return response.planning_success;
}



bool ArmControl::inverseKinematics(
    const Eigen::Vector3d &end_pos,
    const Eigen::Matrix3d &end_rot,
    Eigen::VectorXd &joint_angles,
    const Eigen::VectorXd init_joint_angles) {
    // use kdl to solve inverse kinematics
    KDL::Rotation kdl_rot(
        end_rot(0, 0), end_rot(0, 1), end_rot(0, 2),
        end_rot(1, 0), end_rot(1, 1), end_rot(1, 2),
        end_rot(2, 0), end_rot(2, 1), end_rot(2, 2)
    );
    KDL::Vector kdl_pos(end_pos.x(), end_pos.y(), end_pos.z());
    KDL::JntArray q_init(kdl_chain_.getNrOfJoints());
    q_init.data = init_joint_angles;
    KDL::Frame pose_in(kdl_rot, kdl_pos);
    KDL::JntArray q_out(kdl_chain_.getNrOfJoints());
    int result = kdl_ik_solver_->CartToJnt(q_init, pose_in, q_out);
    if (result < 0) {
        RCLCPP_WARN(
            this->get_logger(),
            "[ArmControl][inverseKinematics] something wrong solving inverse kinematics; code %d", result
        );
        return false;
    }
    joint_angles.resize(NUM_JOINTS);
    joint_angles.setZero();
    for (int i = 0; i < 6; ++i) {
        joint_angles[i] = q_out.data[i];
    }
    return true;
}

void ArmControl::forwardKinematics(
    const Eigen::VectorXd &joint_angles,
    Eigen::Vector3d &end_pos,
    Eigen::Matrix3d &end_rot) {   
    for (int i = 0; i < NUM_JOINTS; ++i) {
        robot_state_->setJointPositions(JOINT_NAMES[i], &joint_angles[i]);
    }
    Eigen::Isometry3d transform = robot_state_->getGlobalLinkTransform("gripperStator");
    end_rot = transform.linear();
    end_pos = transform.translation();

    // KDL forward kinematics
    // KDL::JntArray q_in(kdl_chain_.getNrOfJoints());  // leave out the gripper joint
    // for (int i = 0; i < kdl_chain_.getNrOfJoints(); ++i) {
    //     q_in(i) = joint_angles[i];
    // }
    // if (kdl_fk_solver_ != nullptr) {
    //     KDL::Frame p_out;
    //     kdl_fk_solver_->JntToCart(q_in, p_out);
    //     std::cout << "----------------------------------" << std::endl;
    //     Eigen::Quaterniond kdl_result_q;
    //     p_out.M.GetQuaternion(
    //         kdl_result_q.x(),
    //         kdl_result_q.y(),
    //         kdl_result_q.z(),
    //         kdl_result_q.w());
    //     Eigen::Vector3d kdl_result_p(p_out.p.x(), p_out.p.y(), p_out.p.z());
    //     Eigen::Matrix3d kdl_result_rot = kdl_result_q.toRotationMatrix();
    // }
}


void ArmControl::robotDescriptionCallback(const std_msgs::msg::String::SharedPtr msg) {
    // Construct KDL tree from URDF
    std::string urdf_string = msg->data;
    RCLCPP_INFO(this->get_logger(),
        "[robotDescriptionCallback] got urdf");
    kdl_parser::treeFromString(urdf_string, kdl_tree_);
    // print information
    std::cout << "kdl joints:           " << kdl_tree_.getNrOfJoints() << std::endl;
    std::cout << "kdl segments:         " << kdl_tree_.getNrOfSegments() << std::endl;
    const auto segments = kdl_tree_.getSegments();
    for (auto it = segments.begin(); it != segments.end(); ++it) {
        std::cout << it->first << ' ';
    }
    std::cout << std::endl;
    std::cout << "kdl root segment:     " << kdl_tree_.getRootSegment()->first << std::endl;
    // Get kinematic chain of the leg
    kdl_tree_.getChain("link00", "gripperStator", kdl_chain_);
    std::cout << "kdl chain joints number from link00 to gripperStator:  " << kdl_chain_.getNrOfJoints() << std::endl;
    std::cout << "kdl chain segment number:  " << kdl_chain_.getNrOfSegments() << std::endl;
    // Create IK solver
    Eigen::Matrix<double,6,1> weight;
    weight << 1.0, 1.0, 1.0, 0.1, 0.1, 0.1; 
    kdl_ik_solver_ = std::make_unique<KDL::ChainIkSolverPos_LMA>(
        kdl_chain_,
        weight,
        1.0e-2,
    	256,
    	1.0e-9);
    kdl_fk_solver_ = std::unique_ptr<KDL::ChainFkSolverPos_recursive>(
        new KDL::ChainFkSolverPos_recursive(kdl_chain_));
}

void ArmControl::jointAngleCallback(const sensor_msgs::msg::JointState::SharedPtr msg)
{   
    // if (msg->name.size() != NUM_JOINTS) {
    //     RCLCPP_ERROR(this->get_logger(),
    //                  "[ArmControl][jointAngleCallback] wrong number of joints: %d; expecting %d",
    //                  msg->name.size(),
    //                  NUM_JOINTS);
    //     return;
    // }

    
    {
        std::lock_guard<std::mutex> guard(joint_state_mutex_);
        for (int i = 0; i < msg->name.size(); ++i) {
            auto name_idx = JOINT_NAME_TO_INDEX.find(msg->name[i]);
            if (name_idx != JOINT_NAME_TO_INDEX.end()) {
                int idx = name_idx->second;
                joint_angles_[idx] = msg->position[i];
                joint_vel_[idx] = msg->velocity[i];
                joint_effort_[idx] = msg->effort[i];
            }
        }

        Eigen::Vector3d end_pos;
        Eigen::Matrix3d end_rot;
        Eigen::VectorXd angles(NUM_JOINTS);
        for (int i = 0; i < NUM_JOINTS; ++i)
        {
            angles[i] = joint_angles_[i];
        }

        forwardKinematics(angles, end_pos, end_rot);

        // record the current end effector pose
        last_pose_ = cur_pose_;
        last_pose_time_ = cur_pose_time_;
        cur_pose_.translation() = end_pos;
        cur_pose_.linear() = end_rot;
        cur_pose_time_ = std::chrono::high_resolution_clock::now();
        joint_state_received_ = true;
    }

    // std::cout << "end_pos" << end_pos.transpose() << std::endl;
    // Eigen::Quaterniond q(end_rot);
    // std::cout << "end_q" << q.w() << ' ' << q.x() << ' ' << q.y() << ' ' << q.z() << std::endl;

    // check collision
    if (planning_scene_monitor_ != nullptr) {
        collision_detection::CollisionRequest collision_req;
        collision_detection::CollisionResult collision_res;
        collision_req.contacts = false;
        collision_req.verbose = false;
        robot_state_ = planning_scene_monitor_->getStateMonitor()->getCurrentState();
        planning_scene_monitor_->getPlanningScene()->checkCollision(collision_req, collision_res, *robot_state_);
        std_msgs::msg::Bool msg;
        if (collision_res.collision) {
            RCLCPP_WARN(this->get_logger(), 
                "collision detected");
            msg.data = true;
            if (ac_gom_trial_monitor_.active) {
                ac_gom_trial_monitor_.collision_detected = true;
                if (ac_gom_trial_monitor_.collision_phase.empty()) {
                    ac_gom_trial_monitor_.collision_phase = ac_gom_trial_monitor_.current_phase;
                }
            }
            emergency_stop_pub_->publish(msg);
        } else {
            msg.data = false;
            emergency_stop_pub_->publish(msg);  
        }
        

    }
    joint_state_update_count_.fetch_add(1, std::memory_order_release);
}


void ArmControl::queryTFTransform() {
    // Example: Try to get the transform between "frame1" and "frame2"
        geometry_msgs::msg::TransformStamped transformStamped;
        

        try {
            transformStamped = tf_buffer_->lookupTransform(
                "world",    // to frame
                "link00",    // from frame
                tf2::TimePointZero    // get the latest transform
            );

            // Store the translation and rotation
            base_translation_ = Eigen::Vector3d(
                transformStamped.transform.translation.x,
                transformStamped.transform.translation.y,
                transformStamped.transform.translation.z
            );
            
            base_rotation_ = Eigen::Quaterniond(
                transformStamped.transform.rotation.w,
                transformStamped.transform.rotation.x,
                transformStamped.transform.rotation.y,
                transformStamped.transform.rotation.z
            );
            base_rotation_.x() = transformStamped.transform.rotation.x;
            base_rotation_.y() = transformStamped.transform.rotation.y;
            base_rotation_.z() = transformStamped.transform.rotation.z;
            base_rotation_.w() = transformStamped.transform.rotation.w;
            

                      
                     

            // RCLCPP_INFO(this->get_logger(), "Received transform: translation [%f, %f, %f], rotation (quaternion) [%f, %f, %f, %f]",
            //         transformStamped.transform.translation.x,
            //         transformStamped.transform.translation.y,
            //         transformStamped.transform.translation.z,
            //         transformStamped.transform.rotation.w,
            //         transformStamped.transform.rotation.x,
            //         transformStamped.transform.rotation.y,
            //         transformStamped.transform.rotation.z);

            
        }
        catch (tf2::TransformException &ex) {
            RCLCPP_WARN(this->get_logger(), 
                "Could not transform: %s", ex.what());
        }
}



void ArmControl::objectCallback(const vision_msgs::msg::Detection3DArray::SharedPtr msg) {
    if (!waiting_for_perception_ || !sleeper.done()) {
        return;
    }

    this->queryTFTransform();

    // TODO: track those that haven't been picked
    Eigen::Vector3d object_pos, pos_offset; 
    Eigen::Quaterniond object_q;
    Eigen::Matrix3d object_rot;

    pending_grasps_.clear();
    selected_obj_ = nullptr;
    for (object_num = 0; object_num < msg->detections.size(); ++object_num) {
        object_pos.x() = msg->detections[object_num].bbox.center.position.x;
        object_pos.y() = msg->detections[object_num].bbox.center.position.y;
        object_pos.z() = msg->detections[object_num].bbox.center.position.z;
        object_q.x() = msg->detections[object_num].bbox.center.orientation.x;
        object_q.y() = msg->detections[object_num].bbox.center.orientation.y;
        object_q.z() = msg->detections[object_num].bbox.center.orientation.z;
        object_q.w() = msg->detections[object_num].bbox.center.orientation.w;

        //adjust axis: make object x axis align with the global x axis
        object_rot = object_q.toRotationMatrix();
        Eigen::Vector3d y_axis = object_rot.col(1);
        Eigen::Vector3d x_axis = Eigen::Vector3d::UnitX();
        Eigen::Vector3d z_axis = x_axis.cross(y_axis).normalized();
        y_axis = z_axis.cross(x_axis).normalized();
        object_rot.col(0) = x_axis;
        object_rot.col(1) = y_axis;
        object_rot.col(2) = z_axis;
        object_q = Eigen::Quaterniond(object_rot);



        

        // // Transform position to base frame
        // object_pos = base_rot.inverse() * (object_pos - base_translation_);        

        // //the rotation matrix in base frame 
        // object_rot = base_rot.inverse() * object_rot;

        // object_q = Eigen::Quaterniond(object_rot);

        RCLCPP_INFO(this->get_logger(), "object transform: translation [%f, %f, %f],  (quaternion) [%f, %f, %f, %f]  detection size {%d}",
                    object_pos.x(),
                    object_pos.y(),
                    object_pos.z(),
                    object_q.w(),
                    object_q.x(),
                    object_q.y(),
                    object_q.z(),
                   
                    msg->detections.size()
                    );


        // check if grasp position is feasible
        bool reachable = true;
        Eigen::VectorXd joint_angles;
        Eigen::Vector3d pre_grasp_pos = object_pos + object_rot * PRE_GRASP_POS_OFFSET;
        //reachable &= inverseKinematics(object_pos, object_rot, joint_angles);
        reachable &= inverseKinematics(pre_grasp_pos, object_rot, joint_angles);
        Eigen::Vector3d grasp_pos = object_pos + object_rot * GRASP_POS_OFFSET;
        reachable &= inverseKinematics(grasp_pos, object_rot, joint_angles);
        Eigen::Vector3d pose_grasp_pos = object_pos + object_rot * POST_GRASP_POS_OFFSET;
        reachable &= inverseKinematics(pose_grasp_pos, object_rot, joint_angles);
        if (reachable) {
            Eigen::Isometry3d candidate;
            candidate.translation() = object_pos;
            candidate.linear() = object_q.toRotationMatrix();
            pending_grasps_.push_back(candidate);
            RCLCPP_WARN(
                this->get_logger(), 
                "queued object %d at position %f %f %f",
                object_num,
                object_pos.x(), object_pos.y(), object_pos.z()
            );
        } else {
            RCLCPP_WARN(
                this->get_logger(), 
                "the object at position %f %f %f is not reachable",
                object_pos.x(), object_pos.y(), object_pos.z()
            );
        }
    }

    if (!pending_grasps_.empty()) {
        selected_obj_.reset(new Eigen::Isometry3d(pending_grasps_.front()));
        pending_grasps_.pop_front();
        RCLCPP_WARN(
            this->get_logger(),
            "selected next queued strawberry; %zu remaining",
            pending_grasps_.size()
        );
    } else {
        RCLCPP_WARN(
            this->get_logger(), 
            "no more objects to grasp"
        );
    }
    waiting_for_perception_ = false;
}

void ArmControl::addGripperToPlan(
    moveit::planning_interface::MoveGroupInterface::Plan &manipulation_plan,
    std::string gripper_joint_name,
    double gripper_start,
    double gripper_end,
    double gripper_init) {
    manipulation_plan.start_state_.joint_state.name.push_back(gripper_joint_name);
    manipulation_plan.start_state_.joint_state.position.push_back(gripper_start);
    manipulation_plan.start_state_.joint_state.velocity.push_back(0);

    const auto &end_time_from_start = manipulation_plan.trajectory_.joint_trajectory.points.back().time_from_start;
    double duration = end_time_from_start.sec + end_time_from_start.nanosec * 1.0e-9;
    double gripper_vel = (gripper_end - gripper_start) / duration / (1.0 - gripper_init);
    double gripper_init_time = duration * gripper_init;
    manipulation_plan.trajectory_.joint_trajectory.joint_names.push_back(gripper_joint_name);

    for (int i = 0; i < manipulation_plan.trajectory_.joint_trajectory.points.size(); ++i) {
        auto &point = manipulation_plan.trajectory_.joint_trajectory.points[i];
        const auto &time_from_start = point.time_from_start;
        double delta_t = time_from_start.sec + time_from_start.nanosec * 1.0e-9;
        if (delta_t < gripper_init_time) {
            point.positions.push_back(gripper_start);
            point.velocities.push_back(0.0);
            point.accelerations.push_back(0.0);
        } else {
            point.positions.push_back(gripper_start + gripper_vel * (delta_t -  gripper_init_time));
            point.velocities.push_back(gripper_vel);
            point.accelerations.push_back(0.0);
        }
    }
    manipulation_plan.trajectory_.joint_trajectory.points.back().positions.back() = gripper_end;
}

void addManipulatorToPlan(
    moveit::planning_interface::MoveGroupInterface::Plan &gripper_plan,
    const std::vector<std::string> manipulator_joint_names,
    const std::vector<double> manipulator_joint_angles
) {
    auto &start_state = gripper_plan.start_state_.joint_state;
    start_state.name.insert(
        start_state.name.begin(), 
        manipulator_joint_names.begin(), 
        manipulator_joint_names.end()
    );
    start_state.position.insert(
        start_state.position.begin(),
        manipulator_joint_angles.begin(),
        manipulator_joint_angles.end()
    );
    start_state.velocity.insert(
        start_state.velocity.begin(),
        manipulator_joint_names.size(),
        0.0
    );

    for (int i = 0; i < gripper_plan.trajectory_.joint_trajectory.points.size(); ++i) {
        auto &point = gripper_plan.trajectory_.joint_trajectory.points[i];
        point.positions.insert(
            point.positions.begin(),
            manipulator_joint_angles.begin(),
            manipulator_joint_angles.end()
        );
        point.velocities.insert(
            point.velocities.begin(),
            manipulator_joint_names.size(),
            0.0);
        point.accelerations.insert(
            point.accelerations.begin(),
            manipulator_joint_names.size(),
            0.0);
    }
}

void ArmControl::executeGrasp(const Eigen::Quaterniond object_q, const Eigen::Vector3d object_pos) {
    Eigen::Vector3d pos_offset;
    pos_offset = PRE_GRASP_POS_OFFSET;  // in the end-effector frame
    Eigen::Matrix3d end_rot = object_q.toRotationMatrix();
    Eigen::Vector3d end_pos = (end_rot * pos_offset + object_pos).eval();
    RCLCPP_INFO(this->get_logger(), "Pre-Grasp End-Effector Position: [%f, %f, %f]", end_pos.x(), end_pos.y(), end_pos.z());
    RCLCPP_INFO(this->get_logger(), "Object Position: [%f, %f, %f]", object_pos.x(), object_pos.y(), object_pos.z());
    
    Eigen::Quaterniond end_q = object_q;
    moveit::planning_interface::MoveGroupInterface::Plan plan;

    // Eigen::Matrix3d end_rot = object_q.toRotationMatrix();
    // Eigen::Vector3d end_pos = object_pos;
    // Eigen::Quaterniond end_q = object_q;
    // moveit::planning_interface::MoveGroupInterface::Plan plan;

    bool success = false;
    geometry_msgs::msg::Pose moveit_target;
    Eigen::Vector3d commanded_grasp_pos = object_pos;
    Eigen::Quaterniond commanded_grasp_q = end_q;
    bool grasp_command_valid = false;
    // if (grasp_state_ != IN_PROGRESS_RETRY) {
    //     // choose a random init position
    //     while (!success) {
    //         Eigen::Vector3d rand_pos(0.3, 0.0, 0.3);
    //         rand_pos += Eigen::Vector3d::Random() * 0.3;
    //         Eigen::Vector3d rand_rot_vect = Eigen::Vector3d::Random();
    //         rand_rot_vect(0) *= JOINT_LIMITS[5].second;
    //         rand_rot_vect(1) *= 0.3;
    //         rand_rot_vect(2) *= 0.3;
    //         Eigen::AngleAxisd rand_rot(rand_rot_vect.norm(), rand_rot_vect.normalized());
    //         Eigen::Quaterniond rand_q(rand_rot.toRotationMatrix());

    //         moveit_target.position.x = rand_pos.x();
    //         moveit_target.position.y = rand_pos.y();
    //         moveit_target.position.z = rand_pos.z();
    //         moveit_target.orientation.x = rand_q.x();
    //         moveit_target.orientation.y = rand_q.y();
    //         moveit_target.orientation.z = rand_q.z();
    //         moveit_target.orientation.w = rand_q.w();
    //         manipulator_move_group_->setStartStateToCurrentState();
    //         manipulator_move_group_->setPoseTarget(moveit_target);
    //         success = static_cast<bool>(manipulator_move_group_->plan(plan));
    //     }
    //     if (success) {
    //         addGripperToPlan(
    //             plan,
    //             gripper_move_group_->getJointNames()[0],
    //             gripper_move_group_->getCurrentJointValues()[0], 
    //             -0.9);
    //         executePlan(plan);
    //     } else {
    //         RCLCPP_ERROR(this->get_logger(), "Manipulator planning failed!");
    //         grasp_state_ = NO_PATH;
    //         auto finish_msg = std_msgs::msg::Empty();
    //         task_finish_pub_->publish(finish_msg);
    //         this->get_clock()->sleep_for(rclcpp::Duration(1, 0));
    //         return;
    //     }
    // }

    // move the arm to the pre-grasp position
    moveit_target.position.x = end_pos.x();
    moveit_target.position.y = end_pos.y();
    moveit_target.position.z = end_pos.z();
    moveit_target.orientation.x = end_q.x();
    moveit_target.orientation.y = end_q.y();
    moveit_target.orientation.z = end_q.z();
    moveit_target.orientation.w = end_q.w();
    manipulator_move_group_->setStartStateToCurrentState();
    manipulator_move_group_->setPoseTarget(moveit_target);
    success = static_cast<bool>(manipulator_move_group_->plan(plan));
    if (success) {
        auto ready_msg = std_msgs::msg::Empty();
        scene_ready_pub_->publish(ready_msg);
        addGripperToPlan(
            plan,
            gripper_move_group_->getJointNames()[0],
            gripper_move_group_->getCurrentJointValues()[0], 
            -0.9);
        executePlan(plan, GRASP);
    } else {
        RCLCPP_ERROR(this->get_logger(), "Manipulator planning failed! in pre grasp");
        grasp_state_ = NO_PATH;
        return;
    }

    bool diffusion_succeed = false;
    if (use_diffusion_grasp_) {
        RCLCPP_WARN(this->get_logger(), "Requesting diffusion policy");
        diffusion_succeed = requestDiffusionPolicy();

        if (!diffusion_succeed) {
            RCLCPP_WARN(this->get_logger(), "Diffusion policy failed");
        } else {
            RCLCPP_WARN(this->get_logger(), "Diffusion policy succeed");
        }
    }

    if (!use_diffusion_grasp_ || !diffusion_succeed) {
        // move the arm to the grasp position
        pos_offset = GRASP_POS_OFFSET;  // in end-effector frame    
        end_rot = end_q.toRotationMatrix();
        end_pos = (end_rot * pos_offset + object_pos).eval();
        commanded_grasp_pos = end_pos;
        commanded_grasp_q = end_q;
        grasp_command_valid = true;
        moveit_target.position.x = end_pos.x();
        moveit_target.position.y = end_pos.y();
        moveit_target.position.z = end_pos.z();
        moveit_target.orientation.x = end_q.x();
        moveit_target.orientation.y = end_q.y();
        moveit_target.orientation.z = end_q.z();
        moveit_target.orientation.w = end_q.w();
        manipulator_move_group_->setStartStateToCurrentState();
        manipulator_move_group_->setPoseTarget(moveit_target);
        success = static_cast<bool>(manipulator_move_group_->plan(plan));
        if (success) {
            addGripperToPlan(
                plan,
                gripper_move_group_->getJointNames()[0],
                gripper_move_group_->getCurrentJointValues()[0], 
                -0.2, 
                0.7);
            executePlan(plan, GRASP);
        } else {
            RCLCPP_ERROR(this->get_logger(), "Manipulator planning failed!");
            grasp_state_ = NO_PATH;
            return;
        }
    }

    // sleep for one second to make sure the execution is complete
    this->get_clock()->sleep_for(rclcpp::Duration(1, 0));

    if (grasp_command_valid) {
        Eigen::Isometry3d measured_pose = cur_pose_;
        Eigen::Vector3d measured_pos = measured_pose.translation();
        Eigen::Quaterniond measured_q(measured_pose.linear());
        Eigen::Vector3d pos_error = measured_pos - commanded_grasp_pos;
        Eigen::Vector3d target_vs_fruit = commanded_grasp_pos - object_pos;
        Eigen::Quaterniond q_error = measured_q * commanded_grasp_q.conjugate();
        q_error.normalize();
        RCLCPP_INFO(
            this->get_logger(),
            "Grasp pose check — commanded pos [%f, %f, %f], measured pos [%f, %f, %f], "
            "pos error [%f, %f, %f]",
            commanded_grasp_pos.x(), commanded_grasp_pos.y(), commanded_grasp_pos.z(),
            measured_pos.x(), measured_pos.y(), measured_pos.z(),
            pos_error.x(), pos_error.y(), pos_error.z()
        );
        RCLCPP_INFO(
            this->get_logger(),
            "Target vs strawberry center offset [%f, %f, %f]; orientation error quaternion [%f, %f, %f, %f]",
            target_vs_fruit.x(), target_vs_fruit.y(), target_vs_fruit.z(),
            q_error.w(), q_error.x(), q_error.y(), q_error.z()
        );
    }

    // // grasp failed if the gripper is fully close
    // double gripper_angle;
    // gripper_angle = joint_angles_[6];
    // if (gripper_angle > -0.25) {
    //     grasp_state_ = MISS;
    //     return;
    // }

    // retract the arm
    pos_offset = POST_GRASP_POS_OFFSET;  // in end-effector frame    
    end_q = READY_Q;
    end_rot = end_q.toRotationMatrix();
    end_pos = (end_rot * pos_offset + object_pos).eval();
    moveit_target.position.x = end_pos.x();
    moveit_target.position.y = end_pos.y();
    moveit_target.position.z = end_pos.z();
    moveit_target.orientation.x = end_q.x();
    moveit_target.orientation.y = end_q.y();
    moveit_target.orientation.z = end_q.z();
    moveit_target.orientation.w = end_q.w();
    manipulator_move_group_->setStartStateToCurrentState();
    manipulator_move_group_->setPoseTarget(moveit_target);
    success = static_cast<bool>(manipulator_move_group_->plan(plan));
    if (success) {
        addGripperToPlan(
            plan,
            gripper_move_group_->getJointNames()[0],
            std::min(gripper_move_group_->getCurrentJointValues()[0] + 0.1, -0.2), 
            std::min(gripper_move_group_->getCurrentJointValues()[0] + 0.1, -0.2));
        executePlan(plan, GRASP);
    } else {
        RCLCPP_ERROR(this->get_logger(), "Manipulator planning failed!");
        grasp_state_ = NO_PATH;
        return;
    }

    // move the arm to the drop position
    end_pos = DROP_POS;
    end_q = DROP_Q;
    moveit_target.position.x = end_pos.x();
    moveit_target.position.y = end_pos.y();
    moveit_target.position.z = end_pos.z();
    moveit_target.orientation.x = end_q.x();
    moveit_target.orientation.y = end_q.y();
    moveit_target.orientation.z = end_q.z();
    moveit_target.orientation.w = end_q.w();
    manipulator_move_group_->setStartStateToCurrentState();
    manipulator_move_group_->setPoseTarget(moveit_target);
    success = static_cast<bool>(manipulator_move_group_->plan(plan));
    if (success) {
        addGripperToPlan(
            plan,
            gripper_move_group_->getJointNames()[0],
            std::min(gripper_move_group_->getCurrentJointValues()[0] + 0.1, -0.2), 
            -0.7, 
            0.9);
        executePlan(plan, GRASP);
        auto finish_msg = std_msgs::msg::Empty();
        task_finish_pub_->publish(finish_msg);
    } else {
        RCLCPP_ERROR(this->get_logger(), "Manipulator planning failed!");
        grasp_state_ = NO_PATH;
        return;
    }

    // move the arm to the ready position
    end_pos = READY_POS;
    end_q = READY_Q;
    moveit_target.position.x = end_pos.x();
    moveit_target.position.y = end_pos.y();
    moveit_target.position.z = end_pos.z();
    moveit_target.orientation.x = end_q.x();
    moveit_target.orientation.y = end_q.y();
    moveit_target.orientation.z = end_q.z();
    moveit_target.orientation.w = end_q.w();
    manipulator_move_group_->setStartStateToCurrentState();
    manipulator_move_group_->setPoseTarget(moveit_target);
    success = static_cast<bool>(manipulator_move_group_->plan(plan));
    if (success) {
        addGripperToPlan(
            plan,
            gripper_move_group_->getJointNames()[0],
            gripper_move_group_->getCurrentJointValues()[0], 
            -0.5);
        executePlan(plan, GRASP);
        auto finish_msg = std_msgs::msg::Empty();
        task_finish_pub_->publish(finish_msg);
    } else {
        RCLCPP_ERROR(this->get_logger(), "Manipulator planning failed!");
        grasp_state_ = NO_PATH;
        return;
    }

    grasp_state_ = SUCCESS;
}

void ArmControl::contactSensorCallback(const std_msgs::msg::Float32MultiArray::SharedPtr msg) {
    const int SCALE_FACTOR = 10; 
    latest_contact_sensor_.assign(msg->data.begin(), msg->data.end());
    const double contact_sum = currentContactSum(latest_contact_sensor_);
    if (ac_gom_trial_monitor_.active) {
        ac_gom_trial_monitor_.peak_contact_stator =
            std::max(ac_gom_trial_monitor_.peak_contact_stator, contact_sum);
        if (ac_gom_trial_monitor_.current_phase == "approach") {
            ac_gom_trial_monitor_.grasp_contact_stator =
                std::max(ac_gom_trial_monitor_.grasp_contact_stator, contact_sum);
        } else if (ac_gom_trial_monitor_.current_phase == "lift") {
            ac_gom_trial_monitor_.lift_contact_stator =
                std::max(ac_gom_trial_monitor_.lift_contact_stator, contact_sum);
        }
    }

    // if (msg->data.size() != CONTACT_SENSOR_ROW * CONTACT_SENSOR_COL) {
    //     RCLCPP_ERROR(this->get_logger(),
    //          "[ArmControl][contactSensorCallback] contact sensor wrong dimension");
    //     return;
    // }

    cv::Mat gray_sensor_image(
        cv::Size(CONTACT_SENSOR_COL, CONTACT_SENSOR_ROW), 
        CV_8UC1);
    
    for (int i = 0; i < CONTACT_SENSOR_ROW; ++i) {
        for (int j = 0; j < CONTACT_SENSOR_COL; ++j) {
            int index = i * CONTACT_SENSOR_COL + j;
            gray_sensor_image.at<uint8_t>(i, j) = std::min(msg->data[index] * SCALE_FACTOR, float(255.0));
        }
    }

    cv::Mat color_sensor_image;
    // cv::applyColorMap(gray_sensor_image, color_sensor_image, cv::COLORMAP_JET);
    color_sensor_image = gray_sensor_image;
    
    std_msgs::msg::Header header;
    header.stamp = this->get_clock()->now();
    sensor_msgs::msg::Image::SharedPtr sensor_image =
        cv_bridge::CvImage(header, "mono8", color_sensor_image).toImageMsg();

    contact_sensor_image_pub_->publish(*sensor_image);
}

void ArmControl::contactSensorMoverCallback(const std_msgs::msg::Float32MultiArray::SharedPtr msg) {
    const int SCALE_FACTOR = 10; 
    latest_contact_sensor_mover_.assign(msg->data.begin(), msg->data.end());
    const double contact_sum = currentContactSum(latest_contact_sensor_mover_);
    if (ac_gom_trial_monitor_.active) {
        ac_gom_trial_monitor_.peak_contact_mover =
            std::max(ac_gom_trial_monitor_.peak_contact_mover, contact_sum);
        if (ac_gom_trial_monitor_.current_phase == "approach") {
            ac_gom_trial_monitor_.grasp_contact_mover =
                std::max(ac_gom_trial_monitor_.grasp_contact_mover, contact_sum);
        } else if (ac_gom_trial_monitor_.current_phase == "lift") {
            ac_gom_trial_monitor_.lift_contact_mover =
                std::max(ac_gom_trial_monitor_.lift_contact_mover, contact_sum);
        }
    }

    // if (msg->data.size() != CONTACT_SENSOR_ROW * CONTACT_SENSOR_COL) {
    //     RCLCPP_ERROR(this->get_logger(),
    //          "[ArmControl][contactSensorCallback] contact sensor wrong dimension");
    //     return;
    // }

    cv::Mat gray_sensor_image(
        cv::Size(CONTACT_SENSOR_COL, CONTACT_SENSOR_ROW), 
        CV_8UC1);
    
    for (int i = 0; i < CONTACT_SENSOR_ROW; ++i) {
        for (int j = 0; j < CONTACT_SENSOR_COL; ++j) {
            int index = i * CONTACT_SENSOR_COL + j;
            gray_sensor_image.at<uint8_t>(i, j) = std::min(msg->data[index] * SCALE_FACTOR, float(255.0));
        }
    }

    cv::Mat color_sensor_image;
    // cv::applyColorMap(gray_sensor_image, color_sensor_image, cv::COLORMAP_JET);
    color_sensor_image = gray_sensor_image;

    std_msgs::msg::Header header;
    header.stamp = this->get_clock()->now();
    sensor_msgs::msg::Image::SharedPtr sensor_image =
        cv_bridge::CvImage(header, "mono8", color_sensor_image).toImageMsg();

    contact_sensor_mover_image_pub_->publish(*sensor_image);
}


bool ArmControl::publishInitTraj() {
    // move the arm to the ready position
    Eigen::Vector3d end_pos = READY_POS;
    Eigen::Quaterniond end_q = READY_Q;
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    geometry_msgs::msg::Pose moveit_target;
    moveit_target.position.x = end_pos.x();
    moveit_target.position.y = end_pos.y();
    moveit_target.position.z = end_pos.z();
    moveit_target.orientation.x = end_q.x();
    moveit_target.orientation.y = end_q.y();
    moveit_target.orientation.z = end_q.z();
    moveit_target.orientation.w = end_q.w();

    for (int i = 0; i < JOINT_NAMES.size(); ++i) {
        double bounded_angle = std::min(std::max(joint_angles_[i], JOINT_LIMITS[i].first), JOINT_LIMITS[i].second); 
        robot_state_->setJointPositions(JOINT_NAMES[i], &bounded_angle);
    }
    manipulator_move_group_->setStartState(*robot_state_);
    manipulator_move_group_->setPoseTarget(moveit_target);
    bool success = static_cast<bool>(manipulator_move_group_->plan(plan));
    if (success) {
        addGripperToPlan(
            plan,
            "jointGripper",
            joint_angles_.back(), 
            -0.5);
        std::thread{
            std::bind(&ArmControl::executePlan, this, std::placeholders::_1, std::placeholders::_2), 
            plan, 
            INIT
        }.detach();
        return true;
    } else {
        RCLCPP_ERROR(this->get_logger(), "Manipulator planning failed! Exiting...");
        return false;
    }
}

bool ArmControl::publishReturnTraj() {
    // plan for the trajectory to rest
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    for (int i = 0; i < JOINT_NAMES.size(); ++i) {
        double bounded_angle = std::min(std::max(joint_angles_[i], JOINT_LIMITS[i].first), JOINT_LIMITS[i].second); 
        robot_state_->setJointPositions(JOINT_NAMES[i], &bounded_angle);
    }
    manipulator_move_group_->setStartState(*robot_state_);
    std::vector<std::string> manipulator_joint_names(JOINT_NAMES.begin(), JOINT_NAMES.begin() + 6);
    std::vector<double> target_manipulator_angles(REST_ANGLE.begin(), REST_ANGLE.begin() + 6);
    manipulator_move_group_->setJointValueTarget(manipulator_joint_names, target_manipulator_angles);
    bool success = static_cast<bool>(manipulator_move_group_->plan(plan));
    if (success) {
        addGripperToPlan(
            plan,
            "jointGripper",
            joint_angles_.back(), 
            -0.1);
        std::thread{
            std::bind(&ArmControl::executePlan, this, std::placeholders::_1, std::placeholders::_2), 
            plan, 
            RETURN
        }.detach();
        return true;
    } else {
        RCLCPP_ERROR(this->get_logger(), "Manipulator planning failed! Exiting...");
        return false;
    }
}

void ArmControl::fsmCallback() {
    static long long fsm_num = 0;
    fsm_num++;
    if (fsm_num % 100 == 0) {
        printFSMState();
        if (!joint_state_received_) {
            std::cout << "no joint state" << std::endl;
        }
        if (!robot_ready_) {
          std::cout << "robot base is not ready" << std::endl;
        }
    }

    switch (fsm_state_) {
        case ERROR: {
            // if error, do notiong
            break;
        }
        case RESTED: {
            if (!joint_state_received_ || !robot_ready_) {
                return;
            }
            fsm_state_ = INIT;
            grasp_state_ = IDLE;
            RCLCPP_INFO(
                this->get_logger(), 
                "[FSM] from RESTED to INIT"
            );
            break;
        }
        case INIT: {
            if (!init_traj_published_) {
                bool succeed = publishInitTraj();
                if (succeed) {
                    init_traj_published_ = true;
                } else {
                    fsm_state_ = ERROR;
                    RCLCPP_ERROR(
                        this->get_logger(), 
                        "failed to move the arm to the ready position"
                    );
                    RCLCPP_ERROR(
                        this->get_logger(), 
                        "[FSM] from INIT to ERROR"
                    );
                    for (int i = 0; i < 10; ++i) {
                        std_msgs::msg::String msg;
                        msg.data = "b";
                        pick_done_pub_->publish(msg);
                        this->get_clock()->sleep_for(rclcpp::Duration(0, 1e8));
                    }
                } 
            }

            if (!initialized_) {
                RCLCPP_INFO_THROTTLE(
                    this->get_logger(), 
                    *this->get_clock(),
                    1000,
                    "Initializing..."
                );
            } else {
                if (control_mode_ == DIFFUSION_POLICY) {
                    return;
                }
                fsm_state_ = PERCEPT;
                waiting_for_perception_ = true;
                init_traj_published_ = false;
                selected_obj_ = nullptr;
                sleeper.start(1.0);
                std::thread{std::bind(&ArmControl::requestDetection, this)}.detach();
                RCLCPP_INFO(
                    this->get_logger(), 
                    "moved the arm to the ready position"
                );
                RCLCPP_INFO(
                    this->get_logger(), 
                    "[FSM] from INIT to PERCEPT"
                );
            }
            break;
        }
        case PERCEPT: {
            if (!sleeper.done()) {
                return;
            }
            if (waiting_for_perception_ && selected_obj_ == nullptr) {
                RCLCPP_INFO(
                    this->get_logger(), 
                    "waiting for perception result..."
                );
            } else if (waiting_for_perception_ == false && selected_obj_ == nullptr) {
                // no object detected; return
                returned_ = false;
                return_traj_published_ = false;
                fsm_state_ = RETURN;
                RCLCPP_INFO(
                    this->get_logger(), 
                    "[FSM] from PERCEPT to RETURN"
                );
            } else if (waiting_for_perception_ == false && selected_obj_ != nullptr) {
                // execute grasping
                obj_being_grasped_ = selected_obj_;
                std::thread{
                    std::bind(&ArmControl::executeGrasp, this, std::placeholders::_1, std::placeholders::_2), 
                    Eigen::Quaterniond(selected_obj_->linear()), 
                    selected_obj_->translation()
                }.detach();
                fsm_state_ = GRASP;
                grasp_state_ = IN_PROGRESS;
                RCLCPP_INFO(
                    this->get_logger(), 
                    "[FSM] from PERCEPT to GRASP"
                );
            }
            break;
        }
        case GRASP: {
            if (grasp_state_ == IN_PROGRESS ||
                grasp_state_ == IN_PROGRESS_RETRY) {
                // publish object pose
                geometry_msgs::msg::PoseArray object_poses;
                object_poses.header.frame_id = "world";
                object_poses.header.stamp = this->get_clock()->now();
                geometry_msgs::msg::Pose object_pose;
                object_pose.position.x = obj_being_grasped_->translation().x();
                object_pose.position.y = obj_being_grasped_->translation().y();
                object_pose.position.z = obj_being_grasped_->translation().z();
                Eigen::Quaterniond q(obj_being_grasped_->linear());
                object_pose.orientation.w = q.w();
                object_pose.orientation.x = q.x();
                object_pose.orientation.y = q.y();
                object_pose.orientation.z = q.z();
                object_poses.poses.push_back(object_pose);
                object_pose_pub_->publish(object_poses);
                return;
            }

            if (grasp_state_ == NO_PATH) {
                if (simulation_) {
                    // reset the scene
                    auto reset_msg = std_msgs::msg::Empty();
                    //scene_reset_pub_->publish(reset_msg);
                }
                RCLCPP_WARN(
                    this->get_logger(), 
                    "grasping has no path"
                ); 
                grasp_state_ = IDLE;
                fsm_state_ = INIT;
                RCLCPP_INFO(
                    this->get_logger(), 
                    "[FSM] from GRASP to INIT"
                );
            }

            if (grasp_state_ == SUCCESS) {
                RCLCPP_INFO(
                    this->get_logger(), 
                    "grasping succeeded"
                );

                if (!pending_grasps_.empty()) {
                    auto next_target = pending_grasps_.front();
                    pending_grasps_.pop_front();
                    selected_obj_ = std::make_shared<Eigen::Isometry3d>(next_target);
                    obj_being_grasped_ = selected_obj_;
                    grasp_state_ = IN_PROGRESS;
                    std::thread{
                        std::bind(&ArmControl::executeGrasp, this, std::placeholders::_1, std::placeholders::_2),
                        Eigen::Quaterniond(selected_obj_->linear()),
                        selected_obj_->translation()
                    }.detach();
                    RCLCPP_INFO(
                        this->get_logger(),
                        "continuing with next queued strawberry (%zu remaining)",
                        pending_grasps_.size()
                    );
                } else {
                    if (simulation_) {
                        auto reset_msg = std_msgs::msg::Empty();
                        //scene_reset_pub_->publish(reset_msg);
                    }
                    grasp_state_ = IDLE;
                    fsm_state_ = PERCEPT;
                    waiting_for_perception_ = true;
                    selected_obj_ = nullptr;
                    sleeper.start(1.0);
                    std::thread{std::bind(&ArmControl::requestDetection, this)}.detach();
                    RCLCPP_INFO(
                        this->get_logger(), 
                        "[FSM] from GRASP to PERCEPT"
                    );
                }
            }

            if (grasp_state_ == MISS) {
                grasp_state_ = IN_PROGRESS_RETRY;
            }

            break;
        }
        case RETURN: {
            if (!return_traj_published_) {
                bool succeed = publishReturnTraj();
                if (succeed) {
                    return_traj_published_ = true;
                } else {
                    RCLCPP_ERROR(
                        this->get_logger(), 
                        "no return trajectory found..."
                    ); 
                    for (int i = 0; i < 10; ++i) {
                        std_msgs::msg::String msg;
                        msg.data = "b";
                        pick_done_pub_->publish(msg);
                        this->get_clock()->sleep_for(rclcpp::Duration(0, 1e8));
                    }
                    fsm_state_ = ERROR;
                }
            }

            if (!returned_) {
                RCLCPP_INFO_THROTTLE(
                    this->get_logger(), 
                    *this->get_clock(),
                    1000,
                    "returning..."
                );
            } else {
                for (int i = 0; i < 10; ++i) {
                    std_msgs::msg::String msg;
                    msg.data = "b";
                    pick_done_pub_->publish(msg);
                    this->get_clock()->sleep_for(rclcpp::Duration(0, 1e8));
                }
                fsm_state_ = RESTED;
                robot_ready_ = false;
                RCLCPP_INFO(
                    this->get_logger(), 
                    "[FSM] from RETURN to RESTED"
                );
            }
            break;
        }
    }
}

void ArmControl::publishJointCommand() {
    if (!robot_ready_) {
        return;
    }

    sensor_msgs::msg::JointState joint_command;
    if (action_sequence_ != nullptr) {
        const auto& poses = action_sequence_->poses;
        std::vector<double> timestamps;
        for (int i = 0; i < poses.size(); ++i) {
            timestamps.push_back(toSecond(poses[i].header.stamp));
        }

        // quit if we have finished the action sequence
        double curr_time = this->get_clock()->now().seconds();
        if (curr_time >= timestamps.back()) {
            action_sequence_ = nullptr;
            return;
        }

        // find the current idx
        int idx = 0;
        for (int i = 0; i < timestamps.size(); ++i) {
            if (curr_time < timestamps[i]) {
                idx = i - 1;
                break;
            }
        }

        double ratio =  (curr_time - timestamps[idx]) / (timestamps[idx + 1] - timestamps[idx]);
        Eigen::Vector3d trans_first(
            poses[idx].pose.position.x,
            poses[idx].pose.position.y,
            poses[idx].pose.position.z
        );
        Eigen::Quaterniond quad_first(
            poses[idx].pose.orientation.w,
            poses[idx].pose.orientation.x,
            poses[idx].pose.orientation.y,
            poses[idx].pose.orientation.z
        );
        Eigen::Vector3d trans_second(
            poses[idx + 1].pose.position.x,
            poses[idx + 1].pose.position.y,
            poses[idx + 1].pose.position.z
        );
        Eigen::Quaterniond quad_second(
            poses[idx + 1].pose.orientation.w,
            poses[idx + 1].pose.orientation.x,
            poses[idx + 1].pose.orientation.y,
            poses[idx + 1].pose.orientation.z
        );
        Eigen::Vector3d pos_tar = trans_first * (1 - ratio) + trans_second * ratio;
        Eigen::Quaterniond quat_tar = quad_first.slerp(ratio, quad_second);
        Eigen::VectorXd joint_angle_tar;
        bool success = inverseKinematics(pos_tar, quat_tar.toRotationMatrix(), joint_angle_tar);
        if (!success) {
            RCLCPP_WARN(
                this->get_logger(),
                "[ArmControl][publishJointCommand] no IK solution"
            );
            return;
        }
        // only publish the first 6 joints
        joint_command.name.insert(
            joint_command.name.begin(),
            JOINT_NAMES.begin(), 
            JOINT_NAMES.begin() + NUM_JOINTS - 1);
        joint_command.position.resize(NUM_JOINTS - 1, 0.0);
        for (int i = 0; i < 6; ++i) {
            joint_command.position[i] = joint_angle_tar[i];
        }
        joint_command.velocity.resize(NUM_JOINTS - 1, 0.0);
        joint_command.effort.resize(NUM_JOINTS - 1, 0.0);
    }

    if (joint_trajectories_ != nullptr) {
        if (action_sequence_ != nullptr && joint_trajectories_->joint_names.size() > 1) {
            RCLCPP_WARN(
                this->get_logger(),
                "[ArmControl][publishJointCommand] got duplicated trajectory, skipping..."
            );
            return;
        }

        const auto& points = joint_trajectories_->points;
        double start_time = toSecond(joint_trajectories_->header.stamp);
        std::vector<double> timestamps;
        for (int i = 0; i < points.size(); ++i) {
            timestamps.push_back(toSecond(points[i].time_from_start) + start_time);
        }

        // quit if we have finished the action sequence
        double curr_time = this->get_clock()->now().seconds();
        if (curr_time >= timestamps.back()) {
            joint_trajectories_ = nullptr;
            return;
        }

        // find the current idx
        int idx = 0;
        for (int i = 0; i < timestamps.size(); ++i) {
            if (curr_time < timestamps[i]) {
                idx = i - 1;
                break;
            }
        }

        double ratio =  (curr_time - timestamps[idx]) / (timestamps[idx + 1] - timestamps[idx]);
        const auto first_point = points[idx];
        const auto second_point = points[idx + 1];
        for (int i = 0; i < joint_trajectories_->joint_names.size(); ++i) {
            joint_command.name.push_back(joint_trajectories_->joint_names[i]);
            joint_command.position.push_back(
                first_point.positions[i] * (1 - ratio) + second_point.positions[i] * ratio
            );
            joint_command.velocity.push_back(
                first_point.velocities[i] * (1 - ratio) + second_point.velocities[i] * ratio
            );
            joint_command.effort.push_back(
                first_point.effort[i] * (1 - ratio) + second_point.effort[i] * ratio
            );
        }
    }
    if (joint_command.name.size() != 0) {
        joint_command.header.stamp = this->get_clock()->now();
        joint_command_pub_->publish(joint_command);
    }
}

void ArmControl::actionSequenceCallback(const nav_msgs::msg::Path::SharedPtr msg) {
    double start_time = toSecond(msg->header.stamp);
    const auto& last_pose = msg->poses.back();
    double end_time = toSecond(last_pose.header.stamp);
    double curr_time =  this->get_clock()->now().seconds();
    RCLCPP_INFO(
        this->get_logger(),
        "[ArmControl][actionSequenceCallback] received action sequence starting from %f; curr time %f",
        start_time, curr_time
    );
    if (curr_time >= end_time) {
        RCLCPP_WARN(
            this->get_logger(),
            "[ArmControl][actionSequenceCallback] outdated action sequence; curr time %f, end time: %f",
            curr_time, end_time
        );
    }

    action_sequence_ = msg;
}

void ArmControl::jointTrajectoryCallback(const trajectory_msgs::msg::JointTrajectory::SharedPtr msg) {
    double start_time = toSecond(msg->header.stamp);
    double end_time = toSecond(msg->points.back().time_from_start) + start_time;
    double curr_time =  this->get_clock()->now().seconds();
    RCLCPP_INFO(
        this->get_logger(),
        "[ArmControl][jointTrajectoryCallback] received joint trajectory starting from %f; curr time %f",
        start_time, curr_time
    );
    if (curr_time >= end_time) {
        RCLCPP_WARN(
            this->get_logger(),
            "[ArmControl][jointTrajectoryCallback] outdated action sequence; curr time %f, end time: %f",
            curr_time, end_time
        );
    }

    joint_trajectories_ = msg;

    // publish path if joint number is 7
    if (msg->joint_names.size() == 7) {
        nav_msgs::msg::Path path;
        path.header = msg->header;
        double start_time = toSecond(path.header.stamp);
        for (int i = 0; i < msg->points.size(); ++i) {
            auto angles = msg->points[i].positions;
            angles.back() = 0;
            Eigen::VectorXd joint_angles = 
                Eigen::Map<Eigen::VectorXd, Eigen::Unaligned>(angles.data(), angles.size());;
            Eigen::Vector3d end_pos;
            Eigen::Matrix3d end_rot;
            forwardKinematics(joint_angles, end_pos, end_rot);

            geometry_msgs::msg::PoseStamped pose;
            pose.header.frame_id = msg->header.frame_id;
            double pose_time = start_time + toSecond(msg->points[i].time_from_start);
            pose.header.stamp.sec = int(std::floor(start_time));
            pose.header.stamp.nanosec = int((pose_time - pose.header.stamp.sec) * 1.0e9);

            pose.pose.position.x = end_pos.x();
            pose.pose.position.y = end_pos.y();
            pose.pose.position.z = end_pos.z();

            Eigen::Quaterniond end_q(end_rot);
            pose.pose.orientation.w = end_q.w();
            pose.pose.orientation.x = end_q.x();
            pose.pose.orientation.y = end_q.y();
            pose.pose.orientation.z = end_q.z();

            path.poses.push_back(pose);
        }
        end_effector_path_pub_->publish(path);
    }
}

bool ArmControl::updateObstacles() {
    std::string frame_id = manipulator_move_group_->getPlanningFrame();
    moveit_msgs::msg::CollisionObject collision_object;
    collision_object.header.frame_id = frame_id;
    collision_object.id = "box1";
    shape_msgs::msg::SolidPrimitive primitive;

    // define the size of the box in meters
    primitive.type = primitive.BOX;
    primitive.dimensions.resize(3);
    primitive.dimensions[primitive.BOX_X] = 0.20;
    primitive.dimensions[primitive.BOX_Y] = 0.20;
    primitive.dimensions[primitive.BOX_Z] = 0.18;

    // define the pose of the box (relative to the frame_id)
    geometry_msgs::msg::Pose box_pose;
    box_pose.orientation.w = 1.0;
    box_pose.position.x = 0.35;
    box_pose.position.y = 0.0;
    box_pose.position.z = 0.09;

    collision_object.primitives.push_back(primitive);
    collision_object.primitive_poses.push_back(box_pose);
    collision_object.operation = collision_object.ADD;
    // bool success = planning_scene_interface_->applyCollisionObject(collision_object);
    bool success = true;  
    if (!success) {
        RCLCPP_WARN(
            this->get_logger(), "[addObstacles] not able to add obstacles"
        );
    }

    return success;
}

bool ArmControl::executePlan(
    const moveit::planning_interface::MoveGroupInterface::Plan& plan,
    FSM_STATE type) {
    if (simulation_) {
        moveit::core::MoveItErrorCode code = manipulator_gripper_move_group_->execute(plan);
        if (code.val != moveit::core::MoveItErrorCode::SUCCESS) {
            RCLCPP_ERROR(
                this->get_logger(),
                "executing arm trajectory failed"
            );
            return false;
        }

        if (type == INIT) {
            initialized_ = true;
            RCLCPP_INFO(
                this->get_logger(),
                "moving the arm to the ready position succeed"
            );
        } else if (type == RETURN) {
            returned_ = true;
            RCLCPP_INFO(
                this->get_logger(),
                "moving the arm to the rest position succeed"
            );
        }
        return true;

    } else {
        RCLCPP_INFO(
            this->get_logger(),
            "publishing trajectory to real robot"
        );

        z1_traj_request_->trajectory = plan.trajectory_.joint_trajectory;
        while (!z1_traj_client_->wait_for_action_server()) {
            RCLCPP_INFO(this->get_logger(), "service not available, waiting again...");
        }

        rclcpp_action::Client<control_msgs::action::FollowJointTrajectory>::SendGoalOptions request_options;
        request_options.goal_response_callback =
            [this](const rclcpp_action::Client<control_msgs::action::FollowJointTrajectory>::GoalHandle::SharedPtr& goal_handle) { 
                RCLCPP_INFO(this->get_logger(), " started execution"); 
            if (!goal_handle) {
                RCLCPP_WARN(get_logger(), "goal request rejected");
            } else {
                RCLCPP_INFO(get_logger(), "goal request accepted!");
            }
        };
        
        auto current_goal_future = z1_traj_client_->async_send_goal(*z1_traj_request_, request_options);
        auto current_goal = current_goal_future.get();
        if (!current_goal) {
          RCLCPP_ERROR(get_logger(), "traj goal was rejected by server");
          return false;
        }

        auto succeed = std::make_shared<std::promise<bool>>();
        auto result_future = z1_traj_client_->async_get_result(
            current_goal, [&](const auto& wrapped_result) {
            succeed->set_value(z1ControllerDoneCallback(wrapped_result));
        });
        result_future.wait();

        if (!succeed->get_future().get()) {
            RCLCPP_ERROR(
                this->get_logger(),
                "executing arm trajectory failed"
            );
            return false;
        }

        if (type == INIT) {
            initialized_ = true;
            RCLCPP_INFO(
                this->get_logger(),
                "moving the arm to the ready position succeed"
            );
        } else if (type == RETURN) {
            returned_ = true;
            RCLCPP_INFO(
                this->get_logger(),
                "moving the arm to the rest position succeed"
            );
        }
        return true;
    }
}

bool ArmControl::z1ControllerDoneCallback(
    const rclcpp_action::ClientGoalHandle<control_msgs::action::FollowJointTrajectory>::WrappedResult& wrapped_result)
{
    auto errorCodeToMessage = [&](int error_code) {
        switch (error_code) {
          case control_msgs::action::FollowJointTrajectory::Result::SUCCESSFUL:
            return "SUCCESSFUL";
          case control_msgs::action::FollowJointTrajectory::Result::INVALID_GOAL:
            return "INVALID_GOAL";
          case control_msgs::action::FollowJointTrajectory::Result::INVALID_JOINTS:
            return "INVALID_JOINTS";
          case control_msgs::action::FollowJointTrajectory::Result::OLD_HEADER_TIMESTAMP:
            return "OLD_HEADER_TIMESTAMP";
          case control_msgs::action::FollowJointTrajectory::Result::PATH_TOLERANCE_VIOLATED:
            return "PATH_TOLERANCE_VIOLATED";
          case control_msgs::action::FollowJointTrajectory::Result::GOAL_TOLERANCE_VIOLATED:
            return "GOAL_TOLERANCE_VIOLATED";
          default:
            return "unknown error";
        }
    };

    // Output custom error message for FollowJointTrajectoryResult if necessary
    if (!wrapped_result.result) {
        RCLCPP_WARN(get_logger(), "z1 done, no result returned");
        return false;
    } else if (wrapped_result.result->error_code == control_msgs::action::FollowJointTrajectory::Result::SUCCESSFUL) {
        RCLCPP_INFO(get_logger(), "z1 successfully finished");
        return true;
    } else {
        std::string error_code_message = errorCodeToMessage(wrapped_result.result->error_code);
        std::string msg = std::string("z1 failed with error ") + error_code_message + ":, " + wrapped_result.result->error_string;
        RCLCPP_WARN(get_logger(), msg.c_str());
        return false;
    }
}

void ArmControl::robotReadyCallback(const std_msgs::msg::Empty::SharedPtr msg){
    if (!returned_) {
        RCLCPP_WARN(get_logger(), "arm is not in rest position; can't receive new task");
        return;
    }

    returned_ = false;
    initialized_ = false;
    init_traj_published_ = false;
    robot_ready_ = true;

    RCLCPP_WARN(get_logger(), "robot is ready; start picking");
}

bool ArmControl::requestDiffusionPolicy() {
#ifndef ARM_CONTROL_HAVE_NAV2_MSGS
    RCLCPP_ERROR(
        this->get_logger(),
        "diffusion policy requested but nav2_msgs is not installed in this workspace"
    );
    return false;
#else
    RCLCPP_INFO(
        this->get_logger(),
        "requesting diffusion policy"
    );
    while (!diffusion_policy_client_->wait_for_action_server()) {
        RCLCPP_INFO(this->get_logger(), "service not available, waiting again...");
    }
    rclcpp_action::Client<DiffusionPolicyAction>::SendGoalOptions request_options;
    request_options.goal_response_callback =
        [this](const rclcpp_action::Client<DiffusionPolicyAction>::GoalHandle::SharedPtr& goal_handle) {
            RCLCPP_INFO(this->get_logger(), " started diffusion policy"); 
        if (!goal_handle) {
            RCLCPP_WARN(get_logger(), "diffusion policy request rejected");
        } else {
            RCLCPP_INFO(get_logger(), "diffusion policy request accepted!");
        }
    };
    
    auto current_goal_future = diffusion_policy_client_->async_send_goal(*diffusion_policy_request_, request_options);
    auto current_goal = current_goal_future.get();
    if (!current_goal) {
      RCLCPP_ERROR(get_logger(), "diffusion policy request was rejected by server");
      return false;
    }
    auto succeed = std::make_shared<std::promise<bool>>();
    auto result_future = diffusion_policy_client_->async_get_result(
        current_goal, [&](const auto& wrapped_result) {
        succeed->set_value(diffusionPolicyDoneCallback(wrapped_result));
    });
    result_future.wait();
    if (!succeed->get_future().get()) {
        RCLCPP_ERROR(
            this->get_logger(),
            "executing diffusion policy failed"
        );
        return false;
    }
    return true;
#endif
}

#ifdef ARM_CONTROL_HAVE_NAV2_MSGS
bool ArmControl::diffusionPolicyDoneCallback(
        const rclcpp_action::ClientGoalHandle<DiffusionPolicyAction>::WrappedResult& wrapped_result) {
    // Output custom error message for FollowJointTrajectoryResult if necessary
    if (!wrapped_result.result) {
        RCLCPP_WARN(get_logger(), "diffusion policy finished, no result returned");
        return false;
    } else if (wrapped_result.result->total_elapsed_time.sec > 0 || wrapped_result.result->total_elapsed_time.nanosec > 0) {
        RCLCPP_INFO(get_logger(), "diffusion policy successfully finished");
        return true;
    } else {
        RCLCPP_WARN(get_logger(), "diffusion policy failed");
        return false;
    }
}
#endif

void ArmControl::requestDetection() {
    RCLCPP_INFO(
        this->get_logger(),
        "requesting detection result"
    );

    while (!sleeper.done()) {
        // wait
    }

    if (simulation_) {
        vision_msgs::msg::Detection3DArray result_detections;
        bool succeed = false;
        while (!succeed) {
            RCLCPP_INFO(this->get_logger(), "waiting for detection msg");
            succeed = rclcpp::wait_for_message<vision_msgs::msg::Detection3DArray>(
                result_detections, 
                this->shared_from_this(), 
                object_topic_
            );
        }

        auto detections_ptr = std::make_shared<vision_msgs::msg::Detection3DArray>();
        detections_ptr->header = result_detections.header;
        detections_ptr->detections = result_detections.detections;
        objectCallback(detections_ptr);
    } else {
        while (!detection_client_->wait_for_service()) {
            RCLCPP_INFO(this->get_logger(), "service not available, waiting again...");
        }

        auto request = std::make_shared<custom_srvs::srv::Detection3dArray::Request>();
        auto result = detection_client_->async_send_request(request);
        result.wait();
        auto result_detections = result.get()->detections;

        auto detections_ptr = std::make_shared<vision_msgs::msg::Detection3DArray>();
        detections_ptr->header = result_detections.header;
        detections_ptr->detections = result_detections.detections;
        objectCallback(detections_ptr);
    }
}
