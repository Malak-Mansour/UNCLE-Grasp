#include "utils.h"

#include "unitree_arm_sdk/control/ctrlComponents.h"
#include "unitree_arm_sdk/control/unitreeArm.h"


class SE3Controller : public UNITREE_ARM::unitreeArm {
private:
    double Kp_position_ = 10, Ki_position_ = 0.0, Kd_position_ = 0, e_sum_position_ = 0.0;
    double Kp_ori_ = 9.5, Ki_ori_ = 0.0, Kd_ori_ = 0, e_sum_ori_ = 0.0;

    double ANGULAR_VEL_MAX = 3.14;
    double LINEAR_VEL_MAX = 1.0;

    Eigen::Matrix<double, 7, 1> Q_MIN, Q_MAX;

public:
    SE3Controller() : unitreeArm(true) {
        Q_MIN << -150*M_PI/180, 0, -165*M_PI/180, -80*M_PI/180, -85*M_PI/180, -160*M_PI/180, -1.0;
        Q_MAX << 150*M_PI/180, M_PI, 0, 80*M_PI/180, 85*M_PI/180, 160*M_PI/180, 0.0;
    };

    void armCtrl_CARTESIAN_POSITION(
        const Eigen::Matrix3d& R_tar,
        const Eigen::Matrix3d& R_cur,
        const Eigen::Matrix3d& R_last,
        const Eigen::Vector3d& p_tar,
        const Eigen::Vector3d& p_cur,
        const Eigen::Vector3d& p_last,
        double gripper,
        double dt);
    void armCtrl_CARTESIAN_VEL(
        Eigen::Matrix<double, 7, 1> twist_in_ee_des, 
        Eigen::Matrix3d R_cur, 
        double dt);
    void armCtrl_CARTESIAN_POSITION_IK(
        const Eigen::Matrix3d& R_tar, 
        const Eigen::Vector3d& p_tar, 
        double gripper, 
        const Eigen::Matrix<double, 6, 1> & q_cur);
    void armCtrl_JOINT_POSITION(
        Eigen::Matrix<double, 7, 1> q_des);
};

