// Restrict ROS clock traffic without changing Gazebo's physics integration,
// camera update rate, sensor timestamps, or the supplied simulation times.
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>

class ClockRelay final : public rclcpp::Node {
  using ClockMsg = rosgraph_msgs::msg::Clock;
  rclcpp::Publisher<ClockMsg>::SharedPtr pub_;
  rclcpp::Subscription<ClockMsg>::SharedPtr sub_;
public:
  ClockRelay() : Node("flytrack_clock_relay") {
    const auto ms = declare_parameter<int>("period_ms", 5);
    if (ms != 2 && ms != 5 && ms != 10) {
      throw std::invalid_argument("period_ms must divide both 20 ms and 50 ms");
    }
    pub_ = create_publisher<ClockMsg>("/clock", rclcpp::ClockQoS());
    sub_ = create_subscription<ClockMsg>("/flytrack/raw_clock", rclcpp::ClockQoS().keep_last(256),
      [this, ms](const ClockMsg &msg) {
        // Always retain the first actual message in each bucket. If the bridge
        // dropped a tick, never invent its stamp or catch up with synthetic time.
        const auto ns = int64_t(msg.clock.sec) * 1000000000LL + msg.clock.nanosec;
        const auto tick = ns / (1000000LL * ms);
        if (tick != last_) {
          last_ = tick;
          pub_->publish(msg);
        }
      });
  }
private:
  int64_t last_ = -1;
};

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ClockRelay>());
  rclcpp::shutdown();
  return 0;
}
