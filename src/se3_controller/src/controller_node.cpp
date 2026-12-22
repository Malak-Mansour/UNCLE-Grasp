#include <Eigen/Eigen>

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <trajectory_msgs/msg/joint_trajectory_point.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <rclcpp/wait_for_message.hpp>
#include <tf2_ros/static_transform_broadcaster.h>
#include <rclcpp_action/rclcpp_action.hpp>
#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <std_msgs/msg/bool.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include "se3_controller.h"

const std::vector<std::string> JOINT_NAMES = {
  "joint1", 
  "joint2", 
  "joint3", 
  "joint4",
  "joint5", 
  "joint6", 
  "jointGripper"
};

class ArmController : public rclcpp::Node
{
public:
    ArmController(): Node("arm_controller") {
        // publish static tf
        tf_static_broadcaster_ = std::make_shared<tf2_ros::StaticTransformBroadcaster>(this);
        geometry_msgs::msg::TransformStamped t;
        t.header.stamp = this->get_clock()->now();
        t.header.frame_id = "gripperStator";
        t.child_frame_id = "eye_in_hand_camera";
        // t.child_frame_id = "camera_link";
        Eigen::Matrix3d rotation;
        rotation << -0.01684008, 0.0045613, 0.99984779,
                    -0.99903349, 0.0405303, -0.01701126,
                    -0.04060177, -0.9991679, 0.00387436;
        Eigen::Quaterniond q(rotation);
        t.transform.translation.x = 0.11748946;
        t.transform.translation.y = 0.0313249;
        t.transform.translation.z = -0.04578267;
        t.transform.rotation.x = q.x();
        t.transform.rotation.y = q.y();
        t.transform.rotation.z = q.z();
        t.transform.rotation.w = q.w();
        tf_static_broadcaster_->sendTransform(t);

        // move the arm to the ready position
        controller.sendRecvThread->start();
        controller.backToStart();
        controller.setFsm(UNITREE_ARM::ArmFSMState::JOINTCTRL);

        // // for testing
        // std::cout << "[TO Homing Pose]" << std::endl;/// to homing position
        // controller.labelRun("forward");

        // // switch to cartesion control if using armCtrl_CARTESIAN_POSITION
        // controller.startTrack(UNITREE_ARM::ArmFSMState::CARTESIAN);
        // switch to cartesion control
        controller.startTrack(UNITREE_ARM::ArmFSMState::JOINTCTRL);

        // get the state
        Eigen::Matrix<double, 6, 1> end_pose = controller.lowstate->endPosture;
        p_cur_ = Eigen::Vector3d(end_pose(3), end_pose(4), end_pose(5));
        R_cur_ = rpyToRotMat(end_pose(0), end_pose(1), end_pose(2));
        q_cur_ = controller.lowstate->getQ();
        dq_cur_ = controller.lowstate->getQd();
        tau_cur_ = controller.lowstate->getTau();
        gripper_q_cur_ = controller.lowstate->getGripperQ();
        gripper_dq_cur_ = controller.lowstate->getGripperQd();
        gripper_tau_cur_ = controller.lowstate->getGripperTau();

        p_last_ = p_cur_;
        p0_ = p_cur_;
        R_last_ = R_cur_;
        R0_ = R_cur_;
        last_update_time = -1.0;

        // timer
        update_timer_ = this->create_wall_timer(
            std::chrono::milliseconds(10), std::bind(&ArmController::updateCallback, this)
        );
        joint_state_timer_ = this->create_wall_timer(
            std::chrono::milliseconds(10), std::bind(&ArmController::jointStateCallback, this)
        );
        clock_timer_ = this->create_wall_timer(
            std::chrono::milliseconds(50), std::bind(&ArmController::clockCallback, this)
        );

        // define QoS
        rclcpp::QoS qos(10);
        qos.reliable();
        qos.durability_volatile();

        // subscribers
        planned_joint_traj_sub_ = this->create_subscription<trajectory_msgs::msg::JointTrajectory>(
            "planned_joint_traj", qos, std::bind(&ArmController::jointTrajectoryCallback, this, std::placeholders::_1));

        emergency_stop_sub_ = this->create_subscription<std_msgs::msg::Bool>(
            "emergency_stop", qos, std::bind(&ArmController::emergencyStopCallback, this, std::placeholders::_1));

        joint_command_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
            "joint_command", qos, std::bind(&ArmController::jointCommandCallback, this, std::placeholders::_1));

        // publishers
        joint_state_publisher_ = this->create_publisher<sensor_msgs::msg::JointState>(
            "joint_states", qos
        );
        clock_pub_ = this->create_publisher<rosgraph_msgs::msg::Clock>(
            "clock", qos
        );
        joint_traj_exec_result_pub_ = this->create_publisher<std_msgs::msg::String>(
            "joint_traj_exec_result", qos
        );

        // uncommend the following line for calibration
        // controller.setFsm(UNITREE_ARM::ArmFSMState::PASSIVE);

        std::cout << "initializing..." << std::endl;
    };

    ~ArmController() {
        stop();
    }

    void init() {
        // check if clock already exist
        rosgraph_msgs::msg::Clock clock;
        clock_exist = rclcpp::wait_for_message<rosgraph_msgs::msg::Clock>(
            clock, this->shared_from_this(), 
            "clock", 
            std::chrono::duration<int64_t, std::milli>(3000)
        );
        if (clock_exist) {
            RCLCPP_WARN(this->get_logger(), 
                "clock topic already exists; not publishing clock"
            );
        } else {
            RCLCPP_WARN(this->get_logger(), 
                "publishing clock topic"
            );
        }

        using namespace std::placeholders;
        z1_action_server_ = rclcpp_action::create_server<control_msgs::action::FollowJointTrajectory>(
            this,
            "z1_execute_trajectory",
            std::bind(&ArmController::handleTrajGoal, this, std::placeholders::_1, std::placeholders::_2),
            std::bind(&ArmController::handleTrajCancel, this, std::placeholders::_1),
            std::bind(&ArmController::handleTrajAccepted, this, std::placeholders::_1)
        );

        std::cout << "initialization done..." << std::endl;
    };

    void stop() {
        controller.sendRecvThread->start();
        controller.backToStart();
        controller.setFsm(UNITREE_ARM::ArmFSMState::PASSIVE);
        controller.sendRecvThread->shutdown();
        std::cout << "Arm stopped" << std::endl;
    }

private:
    SE3Controller controller;
    rclcpp::TimerBase::SharedPtr update_timer_;
    rclcpp::TimerBase::SharedPtr joint_state_timer_;
    rclcpp::TimerBase::SharedPtr clock_timer_;
    double last_update_time;

    Eigen::Vector3d p_cur_, p_last_, p_tar_, p0_;
    Eigen::Matrix3d R_cur_, R_last_, R_tar_, R0_;
    Eigen::Matrix<double, 6, 1> q_cur_, dq_cur_, tau_cur_;
    double gripper_q_cur_, gripper_dq_cur_, gripper_tau_cur_;

    trajectory_msgs::msg::JointTrajectory::SharedPtr joint_trajectories_;

    // publishers
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_state_publisher_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr joint_traj_exec_result_pub_;
    rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_pub_;

    // subscribers
    rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr planned_joint_traj_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr emergency_stop_sub_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_command_sub_;

    // flags
    bool clock_exist = false;
    bool emergency_stop_ = false;

    // static tf
    std::shared_ptr<tf2_ros::StaticTransformBroadcaster> tf_static_broadcaster_;

    // callbacks
    void updateCallback();
    void jointStateCallback();
    void clockCallback();
    void jointTrajectoryCallback(const trajectory_msgs::msg::JointTrajectory::SharedPtr msg);
    void emergencyStopCallback(const std_msgs::msg::Bool::SharedPtr msg);
    void jointCommandCallback(const sensor_msgs::msg::JointState::SharedPtr msg);

    // helper functions
    double toSecond(builtin_interfaces::msg::Time stamp) {
        return stamp.sec + stamp.nanosec * 1.0e-9;
    }
    double toSecond(builtin_interfaces::msg::Duration duration) {
        return duration.sec + duration.nanosec * 1.0e-9;
    }

    // obstacles
    bool updateObstacles();

    // action server functions
    using GoalHandle = std::shared_ptr<rclcpp_action::ServerGoalHandle<control_msgs::action::FollowJointTrajectory>> ;
    rclcpp_action::Server<control_msgs::action::FollowJointTrajectory>::SharedPtr z1_action_server_;
    GoalHandle goal_handle_;
    rclcpp_action::GoalResponse handleTrajGoal(
        const rclcpp_action::GoalUUID & uuid,
        std::shared_ptr<const control_msgs::action::FollowJointTrajectory::Goal> goal);
    rclcpp_action::CancelResponse handleTrajCancel(
        const GoalHandle goal_handle);
    void handleTrajAccepted(
        const GoalHandle goal_handle);
};

void ArmController::emergencyStopCallback(const std_msgs::msg::Bool::SharedPtr msg) {
    emergency_stop_ = msg->data;
}

void ArmController::updateCallback() {
    double cur_time = this->get_clock()->now().seconds();
    static double init_time = cur_time;
    if (last_update_time < 0) {
        last_update_time = cur_time;
        return;
    } else if (cur_time - last_update_time < 1.0e-6) {
        return;
    }

    if (goal_handle_ != nullptr && goal_handle_->is_canceling()) {
        auto result = std::make_shared<control_msgs::action::FollowJointTrajectory::Result>();
        result->error_code = result->SUCCESSFUL;
        goal_handle_->canceled(result);
        joint_trajectories_ = nullptr;
        goal_handle_ = nullptr;
    }

    /*
    // test
    static int count = 0;
    if (joint_trajectories_ != nullptr) {
        count++;
    } else {
        count = 0;
    }
    if (count == 15000) {
        if (emergency_stop_) {
            RCLCPP_WARN(this->get_logger(), 
                "collision detected; current trajectory terminated");
            joint_trajectories_ = nullptr;
            std_msgs::msg::String result_msg;
            result_msg.data = "collision";
            joint_traj_exec_result_pub_->publish(result_msg);
            // if the server is active
            if (goal_handle_ != nullptr) {
                auto result = std::make_shared<control_msgs::action::FollowJointTrajectory::Result>();
                result->error_code = result->PATH_TOLERANCE_VIOLATED;
                goal_handle_->succeed(result);
                goal_handle_ = nullptr;
            }
        } else {
            joint_trajectories_ = nullptr;
            auto result = std::make_shared<control_msgs::action::FollowJointTrajectory::Result>();
            result->error_code = result->SUCCESSFUL;
            goal_handle_->succeed(result);
            std::cout << "execution done" << std::endl;
        }
    }
    */

    if (joint_trajectories_ != nullptr) {
        auto feedback = std::make_shared<control_msgs::action::FollowJointTrajectory::Feedback>();
        goal_handle_->publish_feedback(feedback);

        const auto& points = joint_trajectories_->points;
        double start_time = toSecond(joint_trajectories_->header.stamp);
        std::vector<double> timestamps;
        for (int i = 0; i < points.size(); ++i) {
            timestamps.push_back(toSecond(points[i].time_from_start) + start_time);
        }
        double duration = toSecond(points.back().time_from_start);

        // check the difference between the current and the goal state
        double max_difference = 0;
        const auto& end_angles = points.back().positions;
        for (int i = 0; i < JOINT_NAMES.size() - 1; ++i) {
            double diff = std::abs(end_angles[i] - q_cur_[i]);
            if (diff > max_difference) {
                max_difference = diff;
            }
        }

        // quit if we have finished the trajectory
        if (cur_time >= timestamps.back() && max_difference < 0.05) {
            joint_trajectories_ = nullptr;
            std_msgs::msg::String result_msg;
            result_msg.data = "finished";
            joint_traj_exec_result_pub_->publish(result_msg);
            std::cout << "trajectory execution finished" << std::endl;

            // if the server is active
            if (goal_handle_ != nullptr) {
                auto result = std::make_shared<control_msgs::action::FollowJointTrajectory::Result>();
                result->error_code = result->SUCCESSFUL;
                goal_handle_->succeed(result);
                goal_handle_ = nullptr;
            }

        } else if (cur_time < timestamps.back() ) {
            // find the current idx
            int idx = 0;
            for (int i = 0; i < timestamps.size(); ++i) {
                if (cur_time < timestamps[i]) {
                    idx = i - 1;
                    break;
                }
            }
            
            // interpolate joint positions
            Eigen::Matrix<double, 7, 1> q_des;
            double ratio =  (cur_time - timestamps[idx]) / (timestamps[idx + 1] - timestamps[idx]);
            const auto first_point = points[idx];
            const auto second_point = points[idx + 1];
            for (int i = 0; i < 7; ++i) {
                q_des[i] = first_point.positions[i] * (1 - ratio) + second_point.positions[i] * ratio;
            }

            // check collision
            if (emergency_stop_) {
                RCLCPP_WARN(this->get_logger(), 
                    "collision detected; current trajectory terminated");
                joint_trajectories_ = nullptr;
                std_msgs::msg::String result_msg;
                result_msg.data = "collision";
                joint_traj_exec_result_pub_->publish(result_msg);
                // if the server is active
                if (goal_handle_ != nullptr) {
                    auto result = std::make_shared<control_msgs::action::FollowJointTrajectory::Result>();
                    result->error_code = result->PATH_TOLERANCE_VIOLATED;
                    goal_handle_->succeed(result);
                    goal_handle_ = nullptr;
                }
            }
            controller.armCtrl_JOINT_POSITION(q_des);
        } else {
            std::cout << "waiting the arm to reach the target position" << std::endl;
        }
    }

    /*
    // for testing
    R_tar_ = R0_;
    p_tar_ = p0_;
    double dt = cur_time - init_time;
    p_tar_ += 0.1 * Eigen::Vector3d(
        std::sin(0.1 * M_PI * dt),
        std::sin(0.1 * M_PI * dt),
        std::sin(0.1 * M_PI * dt));
    R_tar_ = R_tar_ * Eigen::AngleAxisd(
        0.5 * std::sin(0.1 * M_PI * dt), 
        Eigen::Vector3d(1.0, 0.0, 0.0)).toRotationMatrix();
    controller.armCtrl_CARTESIAN_POSITION(
        R_tar_, 
        R_cur_, 
        R_last_, 
        p_tar_, 
        p_cur_, 
        p_last_, 
        -std::sin(0.3 * M_PI * dt), 
        cur_time - last_update_time
    );
    // controller.armCtrl_CARTESIAN_POSITION_IK(
    //     R_tar_, 
    //     p_tar_, 
    //     -std::sin(0.3 * M_PI * dt), 
    //     q_cur_
    // );
    static double max_diff_x = 0;
    static double max_diff_y = 0;
    static double max_diff_z = 0;
    max_diff_x = std::max(max_diff_x, std::abs((p_tar_ - p_cur_).x()));
    max_diff_y = std::max(max_diff_y, std::abs((p_tar_ - p_cur_).y()));
    max_diff_z = std::max(max_diff_z, std::abs((p_tar_ - p_cur_).z()));
    std::cout << "position max diff x" << max_diff_x << std::endl;
    std::cout << "position max diff y" << max_diff_y << std::endl;
    std::cout << "position max diff z" << max_diff_z << std::endl;
    std::cout << "posiiton diff" << p_tar_ - p_cur_ << std::endl;
    std::cout << "rotation diff" << rotMatToRPY(R_tar_.transpose() * R_cur_) << std::endl;
    */
    
    p_last_ = p_cur_;
    R_last_ = R_cur_;
    last_update_time = cur_time;
    return;
}

void ArmController::jointStateCallback() {
    /*
    // test
    static double angle = 0;

    q_cur_ << 0.0, angle, -0.3, -0.54, 0.0, 0.0;
    gripper_q_cur_ = -0.5;
    angle += 0.002;
    */

    Eigen::Matrix<double, 6, 1> end_pose = controller.lowstate->endPosture;
    p_cur_ = Eigen::Vector3d(end_pose(3), end_pose(4), end_pose(5));
    R_cur_ = rpyToRotMat(end_pose(0), end_pose(1), end_pose(2));
    q_cur_ = controller.lowstate->getQ();
    dq_cur_ = controller.lowstate->getQd();
    tau_cur_ = controller.lowstate->getTau();
    gripper_q_cur_ = controller.lowstate->getGripperQ();
    gripper_dq_cur_ = controller.lowstate->getGripperQd();
    gripper_tau_cur_ = controller.lowstate->getGripperTau();

    // publish joint state
    sensor_msgs::msg::JointState joint_state;
    joint_state.header.frame_id = "base_link";
    joint_state.header.stamp = this->get_clock()->now();
    joint_state.name = JOINT_NAMES;
    for (int i = 0; i < 6; ++i) {
        joint_state.position.push_back(q_cur_[i]);
        joint_state.velocity.push_back(dq_cur_[i]);
        joint_state.effort.push_back(tau_cur_[i]);
    }
    joint_state.position.push_back(gripper_q_cur_);
    joint_state.velocity.push_back(gripper_dq_cur_);
    joint_state.effort.push_back(gripper_tau_cur_);
    joint_state_publisher_->publish(joint_state);
}

void ArmController::clockCallback() {
    if (!clock_exist) {
        double now = this->get_clock()->now().seconds();
        rosgraph_msgs::msg::Clock msg;
        msg.clock.sec = int32_t(std::floor(now));
        msg.clock.nanosec = uint32_t((now - msg.clock.sec) * 1.0e9);
        clock_pub_->publish(msg);
    }
}

void ArmController::jointTrajectoryCallback(const trajectory_msgs::msg::JointTrajectory::SharedPtr msg) {
    if (msg->joint_names.size() != 7) {
        std::cout << "recieve trajectory with incorrect joint numbers" << std::endl;

        std_msgs::msg::String result_msg;
        result_msg.data = "wrong_format";
        joint_traj_exec_result_pub_->publish(result_msg);
        return;
    }
    joint_trajectories_ = msg;
    joint_trajectories_->header.stamp = this->get_clock()->now();  // set trajectory start time to the receive time
    std::cout << "received new trajectory" << std::endl;
}

rclcpp_action::GoalResponse ArmController::handleTrajGoal(
    const rclcpp_action::GoalUUID & uuid,
    std::shared_ptr<const control_msgs::action::FollowJointTrajectory::Goal> goal) {

    RCLCPP_INFO(
        this->get_logger(), 
        "[handleTrajGoal] Received trajectory request %d",
        uuid);
    (void)uuid;

    // // print goal information
    // std::cout << "State time: " << rclcpp::Time(goal->trajectory.header.stamp).seconds() << std::endl;
    // for (const auto& point : goal->trajectory.points) {
    //     std::cout << "Point time: " 
    //               << point.time_from_start.sec + point.time_from_start.nanosec * 1.0e-9 << std::endl;
    //     for (int i = 0; i < goal->trajectory.joint_names.size(); ++i) {
    //         std::cout << goal->trajectory.joint_names[i] << ' '
    //                   << point.positions[i] << ' '
    //                   << point.velocities[i] << ' '
    //                   << point.accelerations[i]
    //                   << std::endl;
    //     }
    // }
    return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
}

rclcpp_action::CancelResponse ArmController::handleTrajCancel(
    GoalHandle goal_handle) {
    RCLCPP_INFO(this->get_logger(), "[handleTrajCancel] Received request to cancel trajectory");
    (void)goal_handle;
    goal_handle_ = nullptr;
    joint_trajectories_ = nullptr;
    return rclcpp_action::CancelResponse::ACCEPT;
}

void ArmController::handleTrajAccepted(
    GoalHandle goal_handle) {
    goal_handle_ = goal_handle;
    joint_trajectories_.reset(new trajectory_msgs::msg::JointTrajectory);
    *joint_trajectories_ = goal_handle->get_goal()->trajectory;
    joint_trajectories_->header.stamp = this->get_clock()->now();  // set trajectory start time to the receive time
    RCLCPP_INFO(this->get_logger(), "[handleTrajAccepted] Executing trajectory");
}

void ArmController::jointCommandCallback(const sensor_msgs::msg::JointState::SharedPtr msg) {
    // check joint names
    for (int i = 0; i < msg->name.size(); ++i) {
        if (msg->name[i] != JOINT_NAMES[i]) {
            RCLCPP_ERROR(this->get_logger(), 
            "[jointCommandCallback] joint name does not match; received %s but should be %s",
            msg->name[i].c_str(), JOINT_NAMES[i].c_str());
            return;
        }
    }

    // check timestamp
    double msg_time = msg->header.stamp.sec + msg->header.stamp.nanosec * 1.0e-9;
    const auto now = this->get_clock()->now();
    double cur_time = now.seconds() + now.nanoseconds() * 1.0e-9;
    if (std::abs(msg_time - cur_time) > 0.5) {
        RCLCPP_ERROR(
            this->get_logger(), 
            "[jointCommandCallback] received a command with a timestamp different from the current time; ignoring..."
        );
        // return;
    }

    // check joint angle difference
    for (int i = 0; i < std::min(msg->name.size(), std::size_t(q_cur_.size())); ++i) {
        if (std::abs(q_cur_[i] - msg->position[i]) > 0.5) {
            RCLCPP_ERROR(
                this->get_logger(), 
                "[jointCommandCallback] too much deviation from current angles; ignoring...");
            return;
        }
    }

    Eigen::Matrix<double, 7, 1> q_des;
    for (int i = 0; i < 6; ++i) {
        q_des[i] = q_cur_[i];
    }
    q_des[6] = gripper_q_cur_;
    for (int i = 0; i < msg->name.size(); ++i) {
        q_des[i] = msg->position[i];
    }
    controller.armCtrl_JOINT_POSITION(q_des);
}


int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<ArmController>();
    node->init();
    rclcpp::spin(node);
    node->stop();
    rclcpp::shutdown();
    return 0;
}
