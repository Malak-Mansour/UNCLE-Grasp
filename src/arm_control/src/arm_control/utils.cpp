#include <arm_control/utils.h>

Eigen::Vector3d rotMatToRPY(const Eigen::Matrix3d &R) {
        Eigen::Vector3d rpy;
        rpy(0) = std::atan2(R(2,1), R(2,2));
        rpy(1) = std::asin(-R(2,0));
        rpy(2) = std::atan2(R(1,0), R(0,0));
        return rpy;
    }

Eigen::Matrix3d rotX(const double &theta) {
    double s = std::sin(theta);
    double c = std::cos(theta);

    Eigen::Matrix3d R;
    R << 1, 0, 0, 0, c, -s, 0, s, c;
    return R;
}

Eigen::Matrix3d rotY(const double &theta) {
    double s = std::sin(theta);
    double c = std::cos(theta);

    Eigen::Matrix3d R;
    R << c, 0, s, 0, 1, 0, -s, 0, c;
    return R;
}

Eigen::Matrix3d rotZ(const double &theta) {
    double s = std::sin(theta);
    double c = std::cos(theta);

    Eigen::Matrix3d R;
    R << c, -s, 0, s, c, 0, 0, 0, 1;
    return R;
}

Eigen::Matrix3d rpyToRotMat(const double& roll, const double& pitch, const double& yaw) {
    Eigen::Matrix3d m = rotZ(yaw) * rotY(pitch) * rotX(roll);
    return m;
}

Eigen::Vector3d logRotation(const Eigen::Matrix3d &rot) {
    Eigen::AngleAxisd angle_axis(rot);
    Eigen::Vector3d omega = angle_axis.angle() * angle_axis.axis();
    return omega;
}

Eigen::Matrix3d expRotation(const Eigen::Vector3d &omega) {
    double angle = omega.stableNorm();
    if (angle < 1.0e-9) {
        return Eigen::Matrix3d::Identity();
    }
    Eigen::AngleAxisd angle_axis;
    angle_axis.angle() = angle;
    angle_axis.axis() = omega / angle;
    return angle_axis.toRotationMatrix();
}