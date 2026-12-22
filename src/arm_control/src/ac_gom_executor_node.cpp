#include <rclcpp/rclcpp.hpp>
#include <rclcpp/executors/multi_threaded_executor.hpp>
#include <arm_control/arm_control.h>

int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);

    bool sim = true;
    bool use_diffusion_grasp = false;
    bool enable_fsm = false;
    bool enable_dataset_service = true;

    std::shared_ptr<ArmControl> arm_controller = std::make_shared<ArmControl>(
        sim,
        use_diffusion_grasp,
        enable_fsm,
        enable_dataset_service);
    if (!arm_controller->init()) {
        RCLCPP_ERROR(
          arm_controller->get_logger(),
          "failed to init the AC-GOM executor node; exiting...");
        rclcpp::shutdown();
        return 1;
    }
    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 4);
    executor.add_node(arm_controller);
    executor.spin();
    rclcpp::shutdown();
    return 0;
}
