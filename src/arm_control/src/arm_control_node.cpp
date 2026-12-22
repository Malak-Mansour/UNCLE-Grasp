#include <rclcpp/rclcpp.hpp>
#include <arm_control/arm_control.h>

int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);
    
    // SIM FLAG TO SWITCH BETWEEN SIMULATION AND REAL ROBOT
    bool sim = true;

    bool use_diffusion_grasp = false;
    std::shared_ptr<ArmControl> arm_controller = std::make_shared<ArmControl>(sim, use_diffusion_grasp);
    if (!arm_controller->init()) {
        RCLCPP_ERROR(
          arm_controller->get_logger(),
          "failed to init the node; exiting..."
        );
        rclcpp::shutdown();
        return 1;
    }
    rclcpp::spin(arm_controller);
    rclcpp::shutdown();
    return 0;
}
