#include "mslam/frontend.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace mslam {
namespace {
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double depthAt(const cv::Mat& depth, cv::Point2f point, double unit) {
    const auto x = std::clamp(cvRound(point.x), 0, depth.cols - 1);
    const auto y = std::clamp(cvRound(point.y), 0, depth.rows - 1);
    return depth.at<uint16_t>(y, x) * unit;
}
}  // namespace

cv::Vec3d backProject(const cv::Matx33d& k, cv::Point2f uv, double z) {
    return {(uv.x - k(0, 2)) * z / k(0, 0), (uv.y - k(1, 2)) * z / k(1, 1), z};
}

std::vector<Track> observeMarkers(const cv::Mat& color, const cv::Mat& depth,
                                  const Calibration& calibration) {
    std::vector<Track> result;
    if (calibration.palette.empty()) {
        return result;
    }

    // Reject grey texture and weakly chromatic pixels once before matching the palette.
    std::vector<cv::Moments> sums(calibration.palette.size());
    for (int y = 0; y < color.rows; ++y) {
        const auto* pixels = color.ptr<cv::Vec3b>(y);
        const auto* depths = depth.ptr<uint16_t>(y);
        for (int x = 0; x < color.cols; ++x) {
            const auto& c = pixels[x];
            if (std::max({c[0], c[1], c[2]}) - std::min({c[0], c[1], c[2]}) < 70) {
                continue;
            }
            const double z = depths[x] * calibration.depthUnit;
            if (z <= calibration.markerMinDepth || z >= calibration.markerMaxDepth) {
                continue;
            }
            for (std::size_t i = 0; i < calibration.palette.size(); ++i) {
                const auto& p = calibration.palette[i];
                if (std::abs(c[0] - p[0]) <= 24 && std::abs(c[1] - p[1]) <= 24 &&
                    std::abs(c[2] - p[2]) <= 24) {
                    auto& s = sums[i];
                    s.m00 += 1.;
                    s.m10 += x;
                    s.m01 += y;
                    s.m20 += x * x;
                    s.m02 += y * y;
                    break;
                }
            }
        }
    }
    for (std::size_t i = 0; i < sums.size(); ++i) {
        const auto& s = sums[i];
        if (s.m00 < 16 || s.m00 > 250) {
            continue;
        }
        const cv::Point2f center(s.m10 / s.m00, s.m01 / s.m00);
        const double variance = (s.m20 + s.m02) / s.m00 - center.dot(center);
        if (variance > 24.) {
            continue;
        }
        const double z = depthAt(depth, center, calibration.depthUnit);
        if (z > calibration.markerMinDepth && z < calibration.markerMaxDepth) {
            result.push_back({static_cast<int>(i), center,
                              backProject(calibration.intrinsics, center, z)});
        }
    }
    return result;
}

Frontend::Frontend(Calibration calibration)
    : calibration_(std::move(calibration)),
      extractor_(cv::ORB::create(calibration_.features, 1.2f, 6, 24)) {
    if (calibration_.intrinsics(0, 0) <= 0 || calibration_.intrinsics(1, 1) <= 0 ||
        calibration_.depthUnit <= 0 || calibration_.rigidMinDepth < 0 ||
        calibration_.rigidMinDepth >= calibration_.rigidMaxDepth ||
        calibration_.markerMinDepth < 0 ||
        calibration_.markerMinDepth >= calibration_.markerMaxDepth) {
        throw std::invalid_argument("invalid metric RGB-D calibration");
    }
}

bool Frontend::locate(Frame& frame, const std::vector<cv::KeyPoint>& keys,
                      const cv::Mat& descriptors, std::vector<bool>& associated) const {
    if (descriptors.empty() || referenceDescriptors_.rows < 2) {
        return false;
    }
    // The first map fixes the camera gauge and later keyframes permit bounded growth.
    // Use long-range matches against the original map as well as later keyframes.
    cv::BFMatcher matcher(cv::NORM_HAMMING);
    std::vector<std::vector<cv::DMatch>> pairs;
    matcher.knnMatch(descriptors, referenceDescriptors_, pairs, 2);
    std::vector<cv::DMatch> good;
    for (const auto& pair : pairs) {
        if (pair.size() == 2 && pair[0].distance < .79f * pair[1].distance) {
            good.push_back(pair[0]);
        }
    }
    std::sort(good.begin(), good.end(), [](const auto& a, const auto& b) {
        return a.distance < b.distance;
    });
    std::vector<cv::Point3f> world;
    std::vector<cv::Point2f> image;
    std::vector<bool> used(landmarks_.size());
    for (const auto& match : good) {
        associated[match.queryIdx] = true;
        if (!used[match.trainIdx]) {
            used[match.trainIdx] = true;
            world.push_back(landmarks_[match.trainIdx]);
            image.push_back(keys[match.queryIdx].pt);
        }
    }
    frame.matches = static_cast<int>(world.size());
    if (world.size() < 15) {
        return false;
    }
    cv::Vec3d rvec, translation;
    std::vector<int> inlierIds;
    if (!cv::solvePnPRansac(world, image, calibration_.intrinsics, cv::noArray(), rvec,
                            translation, false, 80, 2.f, .995, inlierIds,
                            cv::SOLVEPNP_EPNP) ||
        inlierIds.size() < 15 || inlierIds.size() < .30 * world.size()) {
        return false;
    }
    std::vector<cv::Point3f> fitWorld;
    std::vector<cv::Point2f> fitImage;
    for (int id : inlierIds) {
        fitWorld.push_back(world[id]);
        fitImage.push_back(image[id]);
    }
    cv::solvePnPRefineLM(fitWorld, fitImage, calibration_.intrinsics, cv::noArray(),
                         rvec, translation);
    cv::Matx33d rotation;
    cv::Rodrigues(rvec, rotation);
    std::vector<cv::Point2f> projected;
    cv::projectPoints(fitWorld, rvec, translation, calibration_.intrinsics, cv::noArray(),
                      projected);
    double error = 0.;
    for (std::size_t i = 0; i < projected.size(); ++i) {
        const auto& point = fitWorld[i];
        const cv::Vec3d local = rotation * cv::Vec3d(point.x, point.y, point.z) + translation;
        if (local[2] <= 0.) {
            return false;
        }
        const auto residual = projected[i] - fitImage[i];
        error += residual.dot(residual);
    }
    frame.inliers = static_cast<int>(fitWorld.size());
    frame.reprojectionPx = std::sqrt(error / fitWorld.size());
    if (!std::isfinite(frame.reprojectionPx) || frame.reprojectionPx > 1.65) {
        return false;
    }
    frame.rotation = rotation;
    frame.translation = translation;
    return true;
}

void Frontend::extend(Frame& frame, const std::vector<cv::KeyPoint>& keys,
                     const cv::Mat& descriptors, const cv::Mat& depth,
                     const std::vector<bool>& associated, bool initializing) {
    constexpr std::size_t maxLandmarks = 2200;
    constexpr std::size_t additionsPerKeyframe = 120;
    ++framesSinceKeyframe_;
    if (!initializing && (framesSinceKeyframe_ < 8 ||
                         cv::norm(frame.center() - lastKeyframeCenter_) < .022)) {
        return;
    }
    for (std::size_t i = 0; i < keys.size() && landmarks_.size() < maxLandmarks; ++i) {
        if (associated[i] || (!initializing && frame.added.size() >= additionsPerKeyframe)) {
            continue;
        }
        const double z = depthAt(depth, keys[i].pt, calibration_.depthUnit);
        if (z <= calibration_.rigidMinDepth || z >= calibration_.rigidMaxDepth) {
            continue;
        }
        const auto world = frame.rotation.t() *
            (backProject(calibration_.intrinsics, keys[i].pt, z) - frame.translation);
        landmarks_.emplace_back(world[0], world[1], world[2]);
        referenceDescriptors_.push_back(descriptors.row(static_cast<int>(i)));
        frame.added.push_back(world);
    }
    if (!frame.added.empty()) {
        frame.keyframe = true;
        framesSinceKeyframe_ = 0;
        lastKeyframeCenter_ = frame.center();
    }
}

Frame Frontend::process(const cv::Mat& color, const cv::Mat& depth) {
    if (color.empty() || color.type() != CV_8UC3 || depth.type() != CV_16UC1 ||
        color.size() != depth.size()) {
        throw std::invalid_argument("expected registered BGR8 and uint16 axial depth images");
    }

    Frame frame;
    const auto start = Clock::now();
    cv::Mat grey, mask, upper, lower, descriptors;
    cv::cvtColor(color, grey, cv::COLOR_BGR2GRAY);
    cv::compare(depth, calibration_.rigidMinDepth / calibration_.depthUnit, lower, cv::CMP_GT);
    cv::compare(depth, calibration_.rigidMaxDepth / calibration_.depthUnit, upper, cv::CMP_LT);
    cv::bitwise_and(lower, upper, mask);
    cv::erode(mask, mask, cv::getStructuringElement(cv::MORPH_RECT, {17, 17}));
    std::vector<cv::KeyPoint> keys;
    extractor_->detectAndCompute(grey, mask, keys, descriptors);
    const bool initializing = landmarks_.empty();
    std::vector<bool> associated(keys.size(), false);
    frame.trackingMs = elapsed(start);
    const auto optimizationStart = Clock::now();
    frame.valid = initializing ? keys.size() >= 24 : locate(frame, keys, descriptors, associated);
    frame.optimizationMs = elapsed(optimizationStart);

    const auto mapStart = Clock::now();
    if (frame.valid) {
        extend(frame, keys, descriptors, depth, associated, initializing);
        frame.markers = observeMarkers(color, depth, calibration_);
        for (auto& marker : frame.markers) {
            marker.world = frame.rotation.t() * (marker.world - frame.translation);
        }
    }
    frame.landmarks = static_cast<int>(landmarks_.size());
    frame.mappingMs = elapsed(mapStart);
    return frame;
}

}  // namespace mslam
