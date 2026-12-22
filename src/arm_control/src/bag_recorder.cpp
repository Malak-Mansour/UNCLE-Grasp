#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/empty.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection3_d_array.hpp>
#include <vision_msgs/msg/detection3_d.hpp>
#include <rosbag2_cpp/writer.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#include <tf2_sensor_msgs/tf2_sensor_msgs.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

// /clock
// /contact_sensor
// /eye_in_hand/bbox3d
// /eye_in_hand/depth
// /eye_in_hand/pointcloud
// /eye_in_hand/rgb
// /eye_in_hand/segmentation
// /joint_command
// /joint_states
// /parameter_events
// /reset
// /rosout
// /semantic_labels
// /shoulder_eye/depth
// /shoulder_eye/pointcloud
// /shoulder_eye/rgb
// /shoulder_eye/segmentation

class BagRecorder : public rclcpp::Node {
private:
    // topic names
    std::string finish_topic_name_ = "/finish";
    std::string ready_topic_name_ = "/ready";
    // std::vector<std::string> rgb_topic_names_{"/eye_in_hand/rgb", "/shoulder_eye/rgb"};
    // std::vector<std::string> depth_topic_names_{"/eye_in_hand/depth", "/shoulder_eye/depth"};
    // std::vector<std::string> seg_topic_names_{"/eye_in_hand/segmentation", "/shoulder_eye/segmentation"};
    std::string contact_sensor_topic_name_ = "/contact_sensor_image";
    std::string bbox_topic_name_ = "/shoulder_eye/bbox3d";
    std::string joint_state_topic_name_ = "/joint_states";
    std::string end_pose_topic_name_ = "/end_effector_pose";
    std::string point_cloud_topic_name_ = "/shoulder_eye/pointcloud";
    
    // subscribers
    rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr finish_sub_;
    rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr ready_sub_;
    std::vector<rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr> rgb_subs_;
    std::vector<rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr> depth_subs_;
    std::vector<rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr> segmentation_subs_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr contact_sub_;
    rclcpp::Subscription<vision_msgs::msg::Detection3DArray>::SharedPtr bbox_sub_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr point_cloud_sub_;

    // bag writer
    std::unique_ptr<rosbag2_cpp::Writer> writer_;
    std::string save_dir_ = "";
    std::string bag_base_name_ = "sequence_";
    int bag_index_ = 0;

    // tf listener
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_{nullptr};
    std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
    rclcpp::TimerBase::SharedPtr tf_timer_;

    // flags
    bool ready = false;

public:
    BagRecorder(): Node("bag_recorder")
    {   
        // get parameters
        this->declare_parameter("save_dir", "./");
        save_dir_ = this->get_parameter("save_dir").as_string();

        // define QoS
        rclcpp::QoS qos(10);
        qos.reliability(RMW_QOS_POLICY_RELIABILITY_RELIABLE);
        qos.durability(RMW_QOS_POLICY_DURABILITY_VOLATILE);
        qos.history(RMW_QOS_POLICY_HISTORY_KEEP_ALL);

        writer_ = std::make_unique<rosbag2_cpp::Writer>();
        std::string bag_path = save_dir_ + "/" + bag_base_name_ + std::to_string(bag_index_);
        writer_->open(bag_path);

        // finish topic
        finish_sub_ = this->create_subscription<std_msgs::msg::Empty>(
            finish_topic_name_, qos, std::bind(&BagRecorder::finishCallback, this, std::placeholders::_1));

        // ready topic 
        ready_sub_ = this->create_subscription<std_msgs::msg::Empty>(
            ready_topic_name_, qos, std::bind(&BagRecorder::readyCallback, this, std::placeholders::_1));

        // // rgb topic
        // for (const auto& rgb_topic : rgb_topic_names_) {
        //     writer_->create_topic({
        //         rgb_topic,
        //         "sensor_msgs/msg/Image",
        //         rmw_get_serialization_format(),
        //         ""});
        //     std::function<void(const sensor_msgs::msg::Image::SharedPtr msg)> rgb_cb_func = 
        //         std::bind(&BagRecorder::msgCallback, this, std::placeholders::_1, rgb_topic);
        //     rgb_subs_.push_back(this->create_subscription<sensor_msgs::msg::Image>(
        //         rgb_topic, qos, rgb_cb_func));
        // }

        // // depth topic
        // for (const auto& depth_topic : depth_topic_names_) {
        //     writer_->create_topic({
        //         depth_topic,
        //         "sensor_msgs/msg/Image",
        //         rmw_get_serialization_format(),
        //         ""});
        //     std::function<void(const sensor_msgs::msg::Image::SharedPtr msg)> depth_cb_func = 
        //         std::bind(&BagRecorder::msgCallback, this, std::placeholders::_1, depth_topic);
        //     depth_subs_.push_back(this->create_subscription<sensor_msgs::msg::Image>(
        //         depth_topic, qos, depth_cb_func));
        // }

        // // segmentation topic
        // for (const auto& seg_topic : seg_topic_names_) {
        //     writer_->create_topic({
        //         seg_topic,
        //         "sensor_msgs/msg/Image",
        //         rmw_get_serialization_format(),
        //         ""});
        //     std::function<void(const sensor_msgs::msg::Image::SharedPtr msg)> seg_cb_func = 
        //         std::bind(&BagRecorder::msgCallback, this, std::placeholders::_1, seg_topic);
        //     segmentation_subs_.push_back(this->create_subscription<sensor_msgs::msg::Image>(
        //         seg_topic, qos, seg_cb_func));
        // }
        
        // contact sensor topic
        writer_->create_topic({
            contact_sensor_topic_name_,
            "sensor_msgs/msg/Image",
            rmw_get_serialization_format(),
            ""});
        std::function<void(const sensor_msgs::msg::Image::SharedPtr msg)> contact_cb_func = 
            std::bind(&BagRecorder::msgCallback, this, std::placeholders::_1, contact_sensor_topic_name_);
        contact_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            contact_sensor_topic_name_, qos, contact_cb_func);

        // bounding box topic 
        writer_->create_topic({
            bbox_topic_name_,
            "vision_msgs/msg/Detection3D",
            rmw_get_serialization_format(),
            ""});
        std::function<void(const vision_msgs::msg::Detection3DArray::SharedPtr msg)> bbox_cb_func = 
            std::bind(&BagRecorder::bboxCallback, this, std::placeholders::_1, bbox_topic_name_);
        bbox_sub_ = this->create_subscription<vision_msgs::msg::Detection3DArray>(
            bbox_topic_name_, qos, bbox_cb_func);

        // joint state callback
        writer_->create_topic({
            joint_state_topic_name_,
            "sensor_msgs/msg/JointState",
            rmw_get_serialization_format(),
            ""});
        std::function<void(const sensor_msgs::msg::JointState::SharedPtr msg)> joint_cb_func = 
            std::bind(&BagRecorder::jointCallback, this, std::placeholders::_1, joint_state_topic_name_);
        joint_state_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
            joint_state_topic_name_, qos, joint_cb_func);

        // point cloud topic
        qos.reliability(RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT);
        writer_->create_topic({
            point_cloud_topic_name_,
            "sensor_msgs/msg/PointCloud2",
            rmw_get_serialization_format(),
            ""});
        std::function<void(const sensor_msgs::msg::PointCloud2::SharedPtr msg)> pc_cb_func = 
            std::bind(&BagRecorder::pcCallback, this, std::placeholders::_1, point_cloud_topic_name_);
        point_cloud_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
            point_cloud_topic_name_, qos, pc_cb_func);

        // tf listener
        writer_->create_topic({
            end_pose_topic_name_,
            "geometry_msgs/msg/PoseStamped",
            rmw_get_serialization_format(),
            ""});
        tf_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
        tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
        tf_timer_ = this->create_wall_timer(
            std::chrono::nanoseconds(int(1.0 / 60.0 * 1.0e9)), 
            std::bind(&BagRecorder::tfCallback, this));
    }

    ~BagRecorder() {
        writer_->close();
    }

    void msgCallback(
        const sensor_msgs::msg::Image::SharedPtr msg,
        std::string topic_name) {
        if (!ready) {
            return;
        }
        RCLCPP_INFO(this->get_logger(), "received msg from topic %s", topic_name.c_str());
        writer_->write(*msg, topic_name, this->get_clock()->now());
    };

    void pcCallback(
        const sensor_msgs::msg::PointCloud2::SharedPtr msg,
        std::string topic_name) {
        if (!ready) {
            return;
        }

        // transform the point cloud
        geometry_msgs::msg::TransformStamped transform;
        rclcpp::Time msg_time = rclcpp::Time(msg->header.stamp);
        while (!tf_buffer_->canTransform(
            "world", 
            "shoulder_eye_camera", 
            msg_time,
            rclcpp::Duration::from_seconds(0.25))) {
            RCLCPP_INFO(this->get_logger(), "waiting for tf for %s at %f", 
                topic_name.c_str(),
                msg_time.seconds());
        }
        transform = tf_buffer_->lookupTransform("world", "shoulder_eye_camera", msg_time);

        sensor_msgs::msg::PointCloud2 transformed_msg;
        tf2::doTransform<sensor_msgs::msg::PointCloud2>(*msg, transformed_msg, transform);
        transformed_msg.header.frame_id = "world";
        RCLCPP_INFO(this->get_logger(), "received msg from topic %s", topic_name.c_str());
        writer_->write(transformed_msg, topic_name, this->get_clock()->now());
    };

    void finishCallback(const std_msgs::msg::Empty::SharedPtr msg) {
        writer_->close();
        ready = false;
    };

    void readyCallback(const std_msgs::msg::Empty::SharedPtr msg) {
        ready = true;

        // open a new bag
        bag_index_++;
        std::string bag_path = save_dir_ + "/" + bag_base_name_ + std::to_string(bag_index_);
        writer_->open(bag_path);
    };

    void bboxCallback(const vision_msgs::msg::Detection3DArray::SharedPtr msg,
                      std::string topic_name) {
        if (!ready) {
            return;
        }
        RCLCPP_INFO(this->get_logger(), "received msg from topic %s", topic_name.c_str());
        if (msg->detections.empty()) {
            return;
        }
        vision_msgs::msg::Detection3D det = msg->detections[0];
        det.header = msg->header;
        writer_->write(det, topic_name, this->get_clock()->now());
    };

    void tfCallback() {
        if (!ready) {
            return;
        }
        try {
            geometry_msgs::msg::TransformStamped transform;
            transform = tf_buffer_->lookupTransform("world", "gripperStator", tf2::TimePointZero);

            geometry_msgs::msg::PoseStamped pose;
            pose.header = transform.header;
            pose.pose.position.x = transform.transform.translation.x;
            pose.pose.position.y = transform.transform.translation.y;
            pose.pose.position.z = transform.transform.translation.z;
            pose.pose.orientation = transform.transform.rotation;

            writer_->write(pose, end_pose_topic_name_, this->get_clock()->now());
        } catch (tf2::LookupException e) {
            RCLCPP_ERROR(this->get_logger(), "no tf");
        } catch (tf2::ConnectivityException e) {
            RCLCPP_ERROR(this->get_logger(), "no tf");
        }
    }

    void jointCallback(const sensor_msgs::msg::JointState::SharedPtr msg,
                      std::string topic_name) {
        if (!ready) {
            return;
        }
        RCLCPP_INFO(this->get_logger(), "received msg from topic %s", topic_name.c_str());
        writer_->write(*msg, topic_name, this->get_clock()->now());
    };
};

int main(int argc, char * argv[]) {
    rclcpp::init(argc, argv);
    auto recorder = std::make_shared<BagRecorder>();
    rclcpp::spin(recorder);
    rclcpp::shutdown();
    return 0;
}