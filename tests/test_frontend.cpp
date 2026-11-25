#include "mslam/frontend.hpp"

#include <opencv2/imgproc.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>

int main() {
    const cv::Matx33d k(400., 0., 160., 0., 400., 120., 0., 0., 1.);
    const mslam::Calibration cal{k, .0001, .85, 1.2, {{240, 40, 20}}};
    auto check = [](bool success, const char* message) {
        if (!success) {
            throw std::runtime_error(message);
        }
    };
    try {
        check(cv::norm(mslam::backProject(k, {200, 140}, 1.) - cv::Vec3d(.1, .05, 1.)) < 1e-12,
              "metric projection");
        cv::Mat color(240, 320, CV_8UC3);
        cv::RNG rng(381);
        rng.fill(color, cv::RNG::UNIFORM, 0, 255);
        cv::Mat grey;
        cv::cvtColor(color, grey, cv::COLOR_BGR2GRAY);
        cv::cvtColor(grey, color, cv::COLOR_GRAY2BGR);
        cv::Mat depth(240, 320, CV_16UC1, cv::Scalar(10000));
        cv::circle(color, {160, 120}, 5, {240, 40, 20}, cv::FILLED);
        cv::circle(depth, {160, 120}, 5, cv::Scalar(6000), cv::FILLED);
        mslam::Frontend frontend(cal);
        const auto initial = frontend.process(color, depth);
        check(initial.valid && initial.keyframe && initial.landmarks > 25, "initial map");
        check(initial.markers.size() == 1 && cv::norm(initial.markers[0].world -
              cv::Vec3d(0., 0., .6)) < 1e-10, "material marker identity and depth");
        const auto repeated = frontend.process(color, depth);
        check(repeated.valid && repeated.inliers > 25 &&
              cv::norm(repeated.center()) < 1e-7, "stationary absolute tracking");
        cv::Mat blank(color.size(), color.type(), cv::Scalar::all(0));
        check(!frontend.process(blank, depth).valid, "failed tracking should abstain");
        check(frontend.process(color, depth).valid, "relocalization after tracking loss");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
