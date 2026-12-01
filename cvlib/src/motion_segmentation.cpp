/* Split and merge segmentation algorithm implementation.
 * @file
 * @date 2018-09-18
 * @author Anonymous
 */

#include "cvlib.hpp"

#include <iostream>

namespace cvlib
{
motion_segmentation::motion_segmentation() = default;

void motion_segmentation::apply(cv::InputArray _image, cv::OutputArray _fgmask, double learningRate)
{
    // \todo implement your own algorithm:
    //       * MinMax
    //       * Mean
    //       * 1G
    //       * GMM

    cv::Mat image = _image.getMat();
    cv::Mat gray;

    if (image.channels() == 3)
    {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }
    else if (image.channels() == 4)
    {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    }
    else
    {
        gray = image;
    }

    cv::Mat frame;
    gray.convertTo(frame, CV_32F);

    const double threshold = 50.0;

    if (bg_model_.empty() || bg_model_.size() != frame.size() || learningRate >= 1.0)
    {
        bg_model_ = frame.clone();
        cv::Mat mask = cv::Mat::zeros(frame.size(), CV_8UC1);
        mask.copyTo(_fgmask);
        return;
    }

    cv::Mat diff;
    cv::absdiff(frame, bg_model_, diff);
    cv::compare(diff, cv::Scalar(threshold), _fgmask, cv::CMP_GT);

    // \todo implement bg model updates
    if (learningRate < 0)
    {
        learningRate = 0.02;
    }

    cv::accumulateWeighted(frame, bg_model_, learningRate);
}
} // namespace cvlib