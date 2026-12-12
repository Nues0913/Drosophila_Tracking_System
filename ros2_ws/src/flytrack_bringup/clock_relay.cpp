// Restrict ROS clock traffic without changing Gazebo's physics integration,
// camera update rate, sensor timestamps, or the supplied simulation times.
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <gz/msgs/clock.pb.h>
#include <gz/transport/Node.hh>
#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>

class ClockRelay final : public rclcpp::Node {
  using ClockMsg = rosgraph_msgs::msg::Clock;
  rclcpp::Publisher<ClockMsg>::SharedPtr pub_;
  rclcpp::Subscription<ClockMsg>::SharedPtr sub_;
  std::unique_ptr<gz::transport::Node> transport_;
public:
  ClockRelay() : Node("flytrack_clock_relay") {
    const auto ms = declare_parameter<int>("period_ms", 5);
    if (ms != 2 && ms != 5 && ms != 10) {
      throw std::invalid_argument("period_ms must divide both 20 ms and 50 ms");
    }
    pub_ = create_publisher<ClockMsg>("/clock", rclcpp::ClockQoS());
    // Send only the first actual message in each time bucket. Never invent
    // missing timestamps. A backwards clock jump starts a new bucket sequence.
    auto bucket = std::make_shared<std::atomic<int64_t>>(-1);
    auto relay = [pub = pub_, ms, bucket](const ClockMsg &msg) {
      const auto ns = int64_t(msg.clock.sec) * 1000000000LL + msg.clock.nanosec;
      const auto tick = ns / (1000000LL * ms);
      if (tick != bucket->exchange(tick)) {
        pub->publish(msg);
      }
    };
    if (declare_parameter<bool>("direct", false)) {
      transport_ = std::make_unique<gz::transport::Node>();
      std::function<void(const gz::msgs::Clock &)> callback =
        [relay](const gz::msgs::Clock &src) {
          if (!src.has_sim()) return;
          ClockMsg msg;
          msg.clock.sec = static_cast<int32_t>(src.sim().sec());
          msg.clock.nanosec = static_cast<uint32_t>(src.sim().nsec());
          relay(msg);
        };
      if (!transport_->Subscribe("/world/tracking/clock", callback)) {
        throw std::runtime_error("Gazebo clock subscription failed");
      }
    } else {
      sub_ = create_subscription<ClockMsg>(
          "/flytrack/raw_clock", rclcpp::ClockQoS().keep_last(256), relay);
    }
  }
};

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ClockRelay>());
  rclcpp::shutdown();
  return 0;
}
