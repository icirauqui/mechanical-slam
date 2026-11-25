#pragma once

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>

#include <optional>
#include <vector>

namespace mslam {

struct Calibration {
    cv::Matx33d intrinsics;
    double depthUnit;
    double rigidMinDepth;
    double rigidMaxDepth;
    std::vector<cv::Vec3b> palette;
    double markerMinDepth = .25;
    double markerMaxDepth = .83;
    int features = 900;
};

struct Track {
    int id;
    cv::Point2f pixel;
    cv::Vec3d world;
};

struct Frame {
    bool valid = false;
    cv::Matx33d rotation = cv::Matx33d::eye();  // world to camera
    cv::Vec3d translation{0., 0., 0.};
    int inliers = 0;
    int matches = 0;
    int landmarks = 0;
    bool keyframe = false;
    double reprojectionPx = 0.;
    double trackingMs = 0.;
    double optimizationMs = 0.;
    double mappingMs = 0.;
    std::vector<Track> markers;
    std::vector<cv::Vec3d> added;
    cv::Vec3d center() const { return -(rotation.t() * translation); }
};

cv::Vec3d backProject(const cv::Matx33d& intrinsics, cv::Point2f uv, double z);
std::vector<Track> observeMarkers(const cv::Mat& color, const cv::Mat& depth,
                                  const Calibration& calibration);

class Frontend {
public:
    explicit Frontend(Calibration calibration);
    Frame process(const cv::Mat& color, const cv::Mat& depth);

private:
    void extend(Frame& frame, const std::vector<cv::KeyPoint>& keys,
                const cv::Mat& descriptors, const cv::Mat& depth,
                const std::vector<bool>& associated, bool initializing);
    bool locate(Frame& frame, const std::vector<cv::KeyPoint>& keys,
                const cv::Mat& descriptors, std::vector<bool>& associated) const;
    Calibration calibration_;
    cv::Ptr<cv::ORB> extractor_;
    cv::Mat referenceDescriptors_;
    std::vector<cv::Point3f> landmarks_;
    cv::Vec3d lastKeyframeCenter_{0., 0., 0.};
    std::size_t framesSinceKeyframe_ = 0;
};

}  // namespace mslam
