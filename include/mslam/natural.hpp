#pragma once

#include <opencv2/core.hpp>
#include <vector>

#include "mslam/frontend.hpp"

namespace mslam {

struct NaturalTrack {
    int id;
    cv::Point2f referencePixel;
    cv::Point2f pixel;
    cv::Vec3d camera;
    cv::Vec3d referenceCamera;
    double uncertaintyPx;
};

class NaturalTracker {
public:
    explicit NaturalTracker(Calibration calibration, bool anchored = true);
    std::vector<NaturalTrack> process(const cv::Mat& color, const cv::Mat& depth);

private:
    struct Anchor {
        cv::Point2f pixel;
        cv::Vec3d camera;
    };

    std::vector<NaturalTrack> follow(const cv::Mat& source, const cv::Mat& target,
                                     const cv::Mat& depth, const std::vector<int>& ids,
                                     const std::vector<cv::Point2f>& origin,
                                     std::vector<cv::Point2f> guess) const;
    double zAt(const cv::Mat& depth, cv::Point2f pixel) const;
    Calibration calibration_;
    bool anchored_;
    cv::Mat first_, previous_;
    std::vector<Anchor> anchors_;
    std::vector<int> active_;
    std::vector<cv::Point2f> locations_;
};

}  // namespace mslam
