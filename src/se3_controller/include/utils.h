#ifndef _SE3_CONTROL_UTILS_H_
#define _SE3_CONTROL_UTILS_H_

#include <Eigen/Eigen>

Eigen::Vector3d rotMatToRPY(const Eigen::Matrix3d &R);

Eigen::Matrix3d rotX(const double &theta);

Eigen::Matrix3d rotY(const double &theta);

Eigen::Matrix3d rotZ(const double &theta);

Eigen::Matrix3d rpyToRotMat(const double& roll, const double& pitch, const double& yaw);

Eigen::Vector3d logRotation(const Eigen::Matrix3d &rot);

Eigen::Matrix3d expRotation(const Eigen::Vector3d &omega);

#endif
