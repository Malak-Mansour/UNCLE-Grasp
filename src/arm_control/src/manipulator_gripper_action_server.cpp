#include <rclcpp/rclcpp.hpp>
#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

class ManipulatorGripperActionServer : public rclcpp::Node
{
private:
    rclcpp_action::Server<control_msgs::action::FollowJointTrajectory>::SharedPtr action_server_;

    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_command_pub_;
    std::string joint_command_topic_;

    std::vector<std::string> joint_names{"joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "jointGripper"};

public:
    using GoalHandleTraj = rclcpp_action::ServerGoalHandle<control_msgs::action::FollowJointTrajectory>;
    using FollowJointTrajectory = control_msgs::action::FollowJointTrajectory;

    ManipulatorGripperActionServer(const rclcpp::NodeOptions & options = rclcpp::NodeOptions())
    : Node("manipulator_gripper_action_server", options)
    {
        using namespace std::placeholders;
        this->action_server_ = rclcpp_action::create_server<FollowJointTrajectory>(
            this,
            "manipulator_gripper_controller/follow_joint_trajectory",
            std::bind(&ManipulatorGripperActionServer::handleGoal, this, _1, _2),
            std::bind(&ManipulatorGripperActionServer::handleCancel, this, _1),
            std::bind(&ManipulatorGripperActionServer::handleAccepted, this, _1));

        // define QoS
        rclcpp::QoS qos(10);
        qos.reliability(RMW_QOS_POLICY_RELIABILITY_RELIABLE);
        qos.durability(RMW_QOS_POLICY_DURABILITY_VOLATILE);

        // parameters
        this->declare_parameter("joint_command_topic", "joint_command");
        joint_command_topic_ = this->get_parameter("joint_command_topic").as_string();

        // publisher
        joint_command_pub_ = this->create_publisher<sensor_msgs::msg::JointState>(
            joint_command_topic_, qos);
    }

private:
    rclcpp_action::GoalResponse handleGoal(
      const rclcpp_action::GoalUUID & uuid,
      std::shared_ptr<const FollowJointTrajectory::Goal> goal)
    {
        RCLCPP_INFO(
            this->get_logger(), 
            "[ManipulatorGripperActionServer] Received trajectory request %d",
            uuid);
        (void)uuid;

        // print goal information
        std::cout << "State time: " << rclcpp::Time(goal->trajectory.header.stamp).seconds() << std::endl;
        for (const auto& point : goal->trajectory.points) {
            std::cout << "Point time: " 
                      << point.time_from_start.sec + point.time_from_start.nanosec * 1.0e-9 << std::endl;
            for (int i = 0; i < goal->trajectory.joint_names.size(); ++i) {
                std::cout << goal->trajectory.joint_names[i] << ' '
                          << point.positions[i] << ' '
                          << point.velocities[i] << ' '
                          << point.accelerations[i]
                          << std::endl;
            }
        }
        return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
    }

    rclcpp_action::CancelResponse handleCancel(
      const std::shared_ptr<GoalHandleTraj> goal_handle)
    {
        RCLCPP_INFO(this->get_logger(), "[ManipulatorGripperActionServer] Received request to cancel trajectory");
        (void)goal_handle;
        return rclcpp_action::CancelResponse::ACCEPT;
    }
  
    void handleAccepted(const std::shared_ptr<GoalHandleTraj> goal_handle)
    {
        using namespace std::placeholders;
        // this needs to return quickly to avoid blocking the executor, so spin up a new thread
        std::thread{std::bind(&ManipulatorGripperActionServer::execute, this, _1), goal_handle}.detach();
    }
  
    void execute(const std::shared_ptr<GoalHandleTraj> goal_handle)
    {
        RCLCPP_INFO(this->get_logger(), "[ManipulatorGripperActionServer] Executing trajectory");
        rclcpp::Rate loop_rate(60);
        const auto goal = *goal_handle->get_goal();
        if (goal.trajectory.points.empty()) {
            return;
        }
        auto feedback = std::make_shared<FollowJointTrajectory::Feedback>();
        auto result = std::make_shared<FollowJointTrajectory::Result>();
    
        // double time_start = rclcpp::Time(goal->trajectory.header.stamp).seconds();
        double time_start = this->get_clock()->now().seconds();
        double duration_sec = goal.trajectory.points.back().time_from_start.sec;
        double duration_nanosec = goal.trajectory.points.back().time_from_start.nanosec;
        double duration = duration_sec + duration_nanosec * 1.0e-9;

        sensor_msgs::msg::JointState joint_command;
        joint_command.name = joint_names;
        joint_command.position.resize(joint_names.size(), 0.0);
        joint_command.velocity.resize(joint_names.size(), 0.0);
        joint_command.effort.resize(joint_names.size(), 0.0);
        while (this->get_clock()->now().seconds() - time_start <= duration) {
            // Check if there is a cancel request
            if (goal_handle->is_canceling()) {
              goal_handle->canceled(result);
              RCLCPP_INFO(this->get_logger(), "[ManipulatorGripperActionServer] Goal canceled");
              return;
            }
    
            // publish joint command
            // determine the point
            double curr_time = this->get_clock()->now().seconds() - time_start;
            int index = 0;
            double point_time = goal.trajectory.points[index].time_from_start.sec + 
                                goal.trajectory.points[index].time_from_start.nanosec * 1.0e-9;
            while (curr_time >= point_time && index < goal.trajectory.points.size() - 1) {
                index++;
                point_time = goal.trajectory.points[index].time_from_start.sec + 
                             goal.trajectory.points[index].time_from_start.nanosec * 1.0e-9;
            }
            trajectory_msgs::msg::JointTrajectoryPoint point = goal.trajectory.points[index];
            trajectory_msgs::msg::JointTrajectoryPoint prev_point;
            double ratio, prev_ratio;
            if (index > 0) {
                prev_point = goal.trajectory.points[index - 1];
                double prev_point_time = 
                    prev_point.time_from_start.sec + 
                    prev_point.time_from_start.nanosec * 1.0e-9;
                double time_interval = point_time - prev_point_time;
                ratio = (curr_time - prev_point_time) / time_interval;
                ratio = std::min(ratio, 1.0);
                prev_ratio = 1.0 - ratio;
            } else {
                prev_point = goal.trajectory.points[index];
                ratio = 1.0;
                prev_ratio = 0.0;
            }

            // interpolate to get the current command values
            for (int i = 0; i < joint_names.size(); ++i) {
                joint_command.position[i] = 
                    point.positions[i] * ratio + 
                    prev_point.positions[i] * prev_ratio;
                joint_command.velocity[i] =
                    point.velocities[i] * ratio + 
                    prev_point.velocities[i] * prev_ratio;
            }
            feedback->joint_names = joint_names;
            feedback->desired.positions = joint_command.position;
            feedback->desired.velocities = joint_command.velocity;

            // Publish
            goal_handle->publish_feedback(feedback);
            joint_command_pub_->publish(joint_command);
            loop_rate.sleep();
        }

        const auto &final_point = goal.trajectory.points.back();
        for (int i = 0; i < joint_names.size(); ++i) {
            joint_command.position[i] = final_point.positions[i];
            joint_command.velocity[i] =
                i < final_point.velocities.size() ? final_point.velocities[i] : 0.0;
            joint_command.effort[i] = 0.0;
        }
        feedback->joint_names = joint_names;
        feedback->desired.positions = joint_command.position;
        feedback->desired.velocities = joint_command.velocity;
        goal_handle->publish_feedback(feedback);
        joint_command_pub_->publish(joint_command);
        loop_rate.sleep();
  
        // Check if goal is done
        if (rclcpp::ok()) {
            result->error_code = result->SUCCESSFUL;
            goal_handle->succeed(result);
            RCLCPP_INFO(this->get_logger(), "Goal succeeded");
        }
    }
};

RCLCPP_COMPONENTS_REGISTER_NODE(ManipulatorGripperActionServer)

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  std::shared_ptr<ManipulatorGripperActionServer> manipulator_gripper_server = 
    std::make_shared<ManipulatorGripperActionServer>();
  rclcpp::spin(manipulator_gripper_server);
  rclcpp::shutdown();
  return 0;
}
