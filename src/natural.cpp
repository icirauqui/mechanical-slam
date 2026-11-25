#include "mslam/natural.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>
#include <utility>

namespace mslam {

NaturalTracker::NaturalTracker(Calibration cal, bool anchored)
    : calibration_(std::move(cal)), anchored_(anchored) {}

double NaturalTracker::zAt(const cv::Mat& depth, cv::Point2f p) const {
    const int x = static_cast<int>(std::floor(p.x)), y = static_cast<int>(std::floor(p.y));
    if (x < 1 || x >= depth.cols - 2 || y < 1 || y >= depth.rows - 2) return 0.;
    const double u = p.x-x, v = p.y-y;
    const std::array<double,4> z = {depth.at<uint16_t>(y,x)*calibration_.depthUnit,
        depth.at<uint16_t>(y,x+1)*calibration_.depthUnit,
        depth.at<uint16_t>(y+1,x)*calibration_.depthUnit,
        depth.at<uint16_t>(y+1,x+1)*calibration_.depthUnit};
    const auto limits = std::minmax_element(z.begin(),z.end());
    if (*limits.first < calibration_.markerMinDepth ||
        *limits.second > calibration_.markerMaxDepth ||
        *limits.second - *limits.first > .0045) return 0.;
    return z[0]*(1-u)*(1-v)+z[1]*u*(1-v)+z[2]*(1-u)*v+z[3]*u*v;
}

std::vector<NaturalTrack> NaturalTracker::follow(
    const cv::Mat& source, const cv::Mat& target, const cv::Mat& depth,
    const std::vector<int>& ids, const std::vector<cv::Point2f>& origin,
    std::vector<cv::Point2f> guess) const {
    if (ids.empty()) return {};
    std::vector<uint8_t> valid, returned;
    std::vector<float> error, reverseError;
    auto reverse = origin;
    const cv::Size window(19,19);
    const auto termination = cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 22, .02);
    cv::calcOpticalFlowPyrLK(source,target,origin,guess,valid,error,window,3,termination,
                             cv::OPTFLOW_USE_INITIAL_FLOW);
    cv::calcOpticalFlowPyrLK(target,source,guess,reverse,returned,reverseError,window,3,termination,
                             cv::OPTFLOW_USE_INITIAL_FLOW);
    std::vector<NaturalTrack> result;
    for (std::size_t i=0;i<ids.size();++i) {
        const double fb = cv::norm(reverse[i]-origin[i]);
        if (!valid[i] || !returned[i] || fb>.95 || error[i]>23.) continue;
        const double z = zAt(depth,guess[i]);
        if (z<=0.) continue;
        const int id=ids[i];
        const auto& rest=anchors_[id];
        result.push_back({id,rest.pixel,guess[i],
                          backProject(calibration_.intrinsics,guess[i],z), rest.camera,
                          .10 + .60*fb + .025*error[i]});
    }
    return result;
}

std::vector<NaturalTrack> NaturalTracker::process(const cv::Mat& color,const cv::Mat& depth) {
    cv::Mat grey;
    cv::cvtColor(color,grey,cv::COLOR_BGR2GRAY);
    if (anchored_) {
        cv::Mat roi;
        cv::inRange(depth,cv::Scalar(calibration_.markerMinDepth/calibration_.depthUnit),
                         cv::Scalar(calibration_.markerMaxDepth/calibration_.depthUnit),roi);
        cv::Scalar mean,dev;
        cv::meanStdDev(grey,mean,dev,roi);
        if (dev[0]>5.) {
            const double gain=38./dev[0];
            grey.convertTo(grey,CV_8U,gain,121.-mean[0]*gain);
        }
    }
    std::vector<NaturalTrack> result;
    if (first_.empty()) {
        first_=grey;
        cv::Mat roi;
        cv::inRange(depth,cv::Scalar(calibration_.markerMinDepth/calibration_.depthUnit),
                         cv::Scalar(calibration_.markerMaxDepth/calibration_.depthUnit),roi);
        cv::erode(roi,roi,cv::getStructuringElement(cv::MORPH_ELLIPSE,{13,13}));
        std::vector<cv::Point2f> keys;
        cv::goodFeaturesToTrack(grey,keys,180,.012,6.,roi);
        if (!keys.empty()) {
            cv::cornerSubPix(grey,keys,{4,4},{-1,-1},
                cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS,15,.025));
        }
        for (const auto p:keys) {
            const double z=zAt(depth,p);
            if (z<=0.) continue;
            const auto x=backProject(calibration_.intrinsics,p,z);
            result.push_back({static_cast<int>(anchors_.size()),p,p,x,x,.16});
            anchors_.push_back({p,x});
        }
    } else {
        result = follow(previous_,grey,depth,active_,locations_,locations_);
        // A direct rest-to-current check provides recovery after occlusion. Failed
        // tracks retain identity and are never silently replaced by nearby corners.
        std::vector<bool> seen(anchors_.size(),false);
        cv::Point2f shift{0.,0.};
        for (const auto& track : result) {
            seen[track.id]=true;
            shift += track.pixel - track.referencePixel;
        }
        if (!result.empty()) shift *= 1.f/static_cast<float>(result.size());
        std::vector<int> missing;
        std::vector<cv::Point2f> rest, guess;
        for (std::size_t id=0; id<anchors_.size(); ++id) {
            if (seen[id]) continue;
            missing.push_back(static_cast<int>(id));
            rest.push_back(anchors_[id].pixel);
            guess.push_back(anchors_[id].pixel+shift);
        }
        auto recovered = follow(first_,grey,depth,missing,rest,std::move(guess));
        for (auto& track : recovered) {
            if (track.uncertaintyPx < .42) result.push_back(track);
        }
        if (anchored_ && result.size() >= 18) {
            std::vector<cv::Point2f> ref,now;
            for (const auto& track:result) {
                ref.push_back(track.referencePixel);
                now.push_back(track.pixel);
            }
            const auto warp=cv::estimateAffine2D(ref,now,cv::noArray(),cv::RANSAC,3.,220,.98,7);
            if (!warp.empty() && cv::determinant(warp.colRange(0,2))>.50 &&
                cv::determinant(warp.colRange(0,2))<1.8) {
                cv::Mat warped;
                cv::warpAffine(first_,warped,warp,grey.size());
                std::vector<cv::Point2f> from, to;
                std::vector<int> ids;
                cv::transform(ref,from,warp);
                for (const auto& track:result) ids.push_back(track.id);
                auto checked=follow(warped,grey,depth,ids,from,now);
                std::vector<int> byId(anchors_.size(),-1);
                for (std::size_t i=0;i<result.size();++i) byId[result[i].id]=static_cast<int>(i);
                // Local reference correction controls drift while requiring
                // agreement with the sequential correspondence.
                for (auto& track:checked) {
                    auto& old=result[byId[track.id]];
                    const double disagreement=cv::norm(track.pixel-old.pixel);
                    if (disagreement<=2.0 && track.uncertaintyPx<.55) {
                        track.uncertaintyPx+=.18*disagreement;
                        old=track;
                    } else {
                        old.uncertaintyPx+=.35;
                    }
                }
            }
        }
    }
    previous_=grey;
    active_.clear();
    locations_.clear();
    for (const auto& track:result) {
        active_.push_back(track.id);
        locations_.push_back(track.pixel);
    }
    return result;
}

}  // namespace mslam
