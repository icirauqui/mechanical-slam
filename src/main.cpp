#include "mslam/frontend.hpp"

#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using Clock = std::chrono::steady_clock;

void writeVec(cv::FileStorage& stream, const cv::Vec3d& value) {
    stream << "[" << value[0] << value[1] << value[2] << "]";
}

void emit(const mslam::Frame& frame, int index, double decodeMs) {
    cv::FileStorage line("", cv::FileStorage::WRITE | cv::FileStorage::MEMORY |
                             cv::FileStorage::FORMAT_JSON);
    line << "frame" << index << "valid" << frame.valid << "inliers" << frame.inliers
         << "matches" << frame.matches << "landmarks" << frame.landmarks
         << "keyframe" << frame.keyframe << "reprojection_px" << frame.reprojectionPx
         << "decode_ms" << decodeMs << "tracking_ms" << frame.trackingMs
         << "optimization_ms" << frame.optimizationMs << "mapping_ms" << frame.mappingMs;
    if (frame.valid) {
        line << "center";
        writeVec(line, frame.center());
        line << "rotation" << "[";
        for (double a : frame.rotation.val) {
            line << a;
        }
        line << "]";
    }
    line << "markers" << "[";
    for (const auto& marker : frame.markers) {
        line << "{" << "id" << marker.id << "uv" << "[" << marker.pixel.x
             << marker.pixel.y << "]" << "xyz";
        writeVec(line, marker.world);
        line << "}";
    }
    line << "]" << "added" << "[";
    for (const auto& point : frame.added) {
        writeVec(line, point);
    }
    line << "]";
    auto json = line.releaseAndGetString();
    for (auto& c : json) {
        if (c == '\n') {
            c = ' ';
        }
    }
    std::cout << json << '\n' << std::flush;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 && (argc != 3 || std::string(argv[2]) != "--gated")) {
        std::cerr << "Usage: mslam-track SEQUENCE_DIRECTORY [--gated]\n";
        return 2;
    }
    try {
        cv::setNumThreads(1);
        cv::setRNGSeed(7101);
        const std::filesystem::path sequence(argv[1]);
        cv::FileStorage config((sequence / "camera.json").string(), cv::FileStorage::READ);
        if (!config.isOpened()) {
            throw std::runtime_error("cannot read camera.json");
        }
        const double fx = config["fx"], fy = config["fy"], cx = config["cx"], cy = config["cy"];
        mslam::Calibration calibration{
            {fx, 0., cx, 0., fy, cy, 0., 0., 1.},
            config["depth_unit_m"], config["rigid_min_m"], config["rigid_max_m"], {}};
        for (auto node : config["palette_bgr"]) {
            std::vector<int> bgr;
            node >> bgr;
            if (bgr.size() != 3) {
                throw std::runtime_error("invalid BGR palette entry");
            }
            calibration.palette.emplace_back(bgr[0], bgr[1], bgr[2]);
        }
        if (!config["marker_min_m"].empty()) {
            calibration.markerMinDepth = config["marker_min_m"];
            calibration.markerMaxDepth = config["marker_max_m"];
        }
        mslam::Frontend frontend(calibration);
        std::ifstream manifest(sequence / "images.txt");
        std::string rgbPath, depthPath;
        int index = 0;
        while (manifest >> rgbPath >> depthPath) {
            if (argc == 3) {
                std::string trigger;
                if (!std::getline(std::cin, trigger)) {
                    break;
                }
            }
            const auto start = Clock::now();
            const auto color = cv::imread((sequence / rgbPath).string(), cv::IMREAD_COLOR);
            const auto depth = cv::imread((sequence / depthPath).string(), cv::IMREAD_UNCHANGED);
            const double decode = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            const auto frame = frontend.process(color, depth);
            emit(frame, index++, decode);
        }
        if (index == 0) {
            throw std::runtime_error("missing or empty images.txt");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
