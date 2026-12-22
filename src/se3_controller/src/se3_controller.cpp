#include "se3_controller.h"

void SE3Controller::armCtrl_CARTESIAN_VEL(
    Eigen::Matrix<double, 7, 1> twist_in_ee_des, 
    Eigen::Matrix3d R_cur, 
    double dt) {
    // in directions, we set the first 3x1 and the second 3x1 vectors are both unit vector
    Eigen::Matrix<double, 7, 1> directions; 
    Eigen::Vector3d omega, vel;
    omega << twist_in_ee_des(0), twist_in_ee_des(1), twist_in_ee_des(2);
    vel << twist_in_ee_des(3), twist_in_ee_des(4), twist_in_ee_des(5);

    // angular velocity
    double oriSpeed = omega.norm();
    if (oriSpeed > ANGULAR_VEL_MAX ) {
        std::cout << "Warning!!!: the desired speed of angular velocity is over limits [0, " 
                     << ANGULAR_VEL_MAX << "]rad/s. " << "The desired value is: "
                      << oriSpeed << ". We have set it to the maximum value." << std::endl;
        oriSpeed = ANGULAR_VEL_MAX;
    }
    if( oriSpeed > 1.0e-15) {
        omega = (1.0 / omega.norm()) * omega;
    }

    // transfer the angular velocity to delta_RPY. 
    // This is needed because the cartesianCtrlCmd(directions, oriSpeed, linearSpeed) need the delta_rpy
    Eigen::Vector3d rpy_cur, rpy_predict, rpy_delta;
    Eigen::Matrix3d R_predict;
    rpy_cur = rotMatToRPY(R_cur);
    R_predict = R_cur * expRotation(oriSpeed * omega); // predict time is 1 second
    rpy_predict = rotMatToRPY(R_predict);
    rpy_delta = rpy_predict - rpy_cur;

    /// linear velocity
    double linearSpeed = vel.norm();
    if (linearSpeed > LINEAR_VEL_MAX) {
        std::cout << "Warning!!!: the desired speed of linear velocity is over limits [0, " 
                  << LINEAR_VEL_MAX << "]m/s. The desired value is: "
                  << linearSpeed << ". We have set it to the maximum value." << std::endl;
        linearSpeed = LINEAR_VEL_MAX;
    }
    if (linearSpeed > 1e-15) {
        vel = (1.0 / vel.norm()) * vel;
    }

    /// for gripper;
    double gripper = twist_in_ee_des(6);
    if (fabs(gripper) > 1) {
        std::cout << "Warning!!!: the desired gripper closure degree is over limits [-1, 0]. The desired value is: "
                  << gripper << std::endl;
        gripper = gripper / std::norm(gripper);
    }

    directions << rpy_delta(0), rpy_delta(1), rpy_delta(2), vel(0), vel(1), vel(2), gripper;
    // call SDK function; here the second parameter is a scale for the desired joint speed
    cartesianCtrlCmd(directions, oriSpeed, linearSpeed);
}


void SE3Controller::armCtrl_CARTESIAN_POSITION(const Eigen::Matrix3d& R_tar,
                                const Eigen::Matrix3d& R_cur,
                                const Eigen::Matrix3d& R_last,
                                const Eigen::Vector3d& p_tar,
                                const Eigen::Vector3d& p_cur,
                                const Eigen::Vector3d& p_last,
                                double gripper,
                                double dt){
    Eigen::Matrix<double, 7, 1> twist_des;

    /// for orientation part
    Eigen::Vector3d omega_error = logRotation(R_cur.transpose() * R_tar);

    // the first term is the last error, expressed in last end-effector frame. we should transfer it to current end-effector frame
    Eigen::Vector3d omega_d = ((R_cur.transpose() * R_last) * logRotation(R_last.transpose() * R_tar) - omega_error) / dt; 
    Eigen::Vector3d angular_vel = Kp_ori_ * omega_error + Kd_ori_ * omega_d;

    // for position part
    // please note that these errors are expressed in the base frame
    Eigen::Vector3d posi_error = p_tar - p_cur;
    Eigen::Vector3d posi_d = (p_cur - p_last) / dt;  
    // we need to transfer them to the end-effector frame;
    Eigen::Vector3d linear_vel = R_cur.transpose() * (Kp_position_ * posi_error + Kd_position_ * posi_d);

    /// for gripper
    if (fabs(gripper) > 1) {
        std::cout << "Warning!!!: the desired gripper closure degree is over limits [-1, 0]. The desired value is: "
                  << gripper << std::endl;
        gripper = gripper / std::norm(gripper);
    }

    twist_des << angular_vel(0), angular_vel(1), angular_vel(2), linear_vel(0), linear_vel(1), linear_vel(2), gripper;
    armCtrl_CARTESIAN_VEL(twist_des, R_cur, dt);
}

void SE3Controller::armCtrl_CARTESIAN_POSITION_IK(
    const Eigen::Matrix3d& R_tar, 
    const Eigen::Vector3d& p_tar, 
    double gripper, 
    const Eigen::Matrix<double, 6, 1>& q_cur) {
    Eigen::Isometry3d T_tar;
    T_tar.linear() = R_tar;
    T_tar.translation() = p_tar;
    Eigen::Matrix<double, 6, 1> q_des;
    bool has_solution = true;
    if (!_ctrlComp->armModel->inverseKinematics(T_tar.matrix(), q_cur, q_des, true)) {
        std::cout << "Cannot find aN inverse solution for the given Cartesian pose." << std::endl;
        has_solution = false;
    }
    for (int i = 0; i < 6; ++i) {
        if (q_des(i) < Q_MIN(i) || q_des(i) > Q_MAX(i)) {
            std::cout << "The found solution is out the joint limits." << std::endl;
            has_solution = false;
        }
    }
    gripper = std::min(std::max(gripper, Q_MIN[6]), Q_MAX[6]);

    Eigen::Matrix<double, 7, 1> q_des_gripper;
    if (has_solution) {
        q_des_gripper << q_des(0), q_des(1), q_des(2), q_des(3), q_des(4), q_des(5), gripper;
        armCtrl_JOINT_POSITION(q_des_gripper);
    } else {
        q_des_gripper << q_cur(0), q_cur(1), q_cur(2), q_cur(3), q_cur(4), q_cur(5), gripper;  // don't move
        armCtrl_JOINT_POSITION(q_des_gripper);
    }
}

void SE3Controller::armCtrl_JOINT_POSITION(
    const Eigen::Matrix<double, 7, 1> q_des) {
    for (int i = 0; i < 6; ++i) {
        if (q_des(i) < Q_MIN(i) || q_des(i) > Q_MAX(i)) {
            std::cout << "desired joint position out of limit; joint " << i << ': ' <<  q_des(i) << std::endl;
            return;
        }
        q(i) = q_des(i);
    }
    gripperQ = std::min(std::max(q_des(6), Q_MIN[6]), Q_MAX[6]);
    
    qd.setZero();
    this->setArmCmd(q, qd);
    this->setGripperCmd(gripperQ, 0.0);
}
