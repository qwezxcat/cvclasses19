
/* Split and merge segmentation algorithm implementation.
 * @file
 * @date 2018-09-18
 * @author Anonymous
 */

#include "cvlib.hpp"
#include <cmath>

namespace
{
struct descriptor : public std::vector<double>
{
    using std::vector<double>::vector;
    descriptor operator-(const descriptor& right) const
    {
        descriptor temp = *this;
        for (size_t i = 0; i < temp.size(); ++i)
        {
            temp[i] -= right[i];
        }
        return temp;
    }

    double norm_l1() const
    {
        double res = 0.0;
        for (auto v : *this)
        {
            res += std::abs(v);
        }
        return res;
    }

    double norm_l2() const
    {
        double res = 0.0;
        for (auto v : *this)
        {
            res += v * v;
        }
        return std::sqrt(res);
    }
};

void calculateFeatures(const cv::Mat& image, int kernel_size, cv::Size roi_size, std::vector<cv::Mat>& features)
{
    features.clear();
    const double gm = 0.5;

    // \todo implement complete texture segmentation based on Gabor filters
    // (find good combinations for all Gabor's parameters)
    for (auto sig = 5; sig <= 15; sig += 5)
    {
        const double lm = 2.0 * sig;
        for (int i = 0; i < 4; ++i)
        {
            const double th = i * CV_PI / 4;
            cv::Mat kernel = cv::getGaborKernel(cv::Size(kernel_size, kernel_size), sig, th, lm, gm, 0, CV_32F);
            kernel -= cv::mean(kernel);
            const auto norm = cv::norm(kernel, cv::NORM_L1);
            if (norm > 0)
            {
                kernel /= norm;
            }

            cv::Mat response;
            cv::Mat mean;
            cv::Mat dev;
            cv::filter2D(image, response, CV_32F, kernel);

            // Calculate mean and standard deviation for each ROI position.
            cv::boxFilter(response, mean, CV_32F, roi_size);
            cv::sqrBoxFilter(response, dev, CV_32F, roi_size);
            dev -= mean.mul(mean);
            cv::max(dev, 0.0, dev);
            cv::sqrt(dev, dev);

            features.emplace_back(mean);
            features.emplace_back(dev);
        }
    }
}

void calculateDescriptor(const std::vector<cv::Mat>& features, cv::Point point, descriptor& descr)
{
    descr.clear();
    for (const auto& feature : features)
    {
        descr.emplace_back(feature.at<float>(point));
    }
}
} // namespace

namespace cvlib
{
cv::Mat select_texture(const cv::Mat& image, const cv::Rect& roi, double eps)
{
    cv::Mat imROI = image(roi);

    int kernel_size = std::min(roi.height, roi.width) / 2; // \todo round to nearest odd
    if (kernel_size % 2 == 0)
    {
        ++kernel_size;
    }

    std::vector<cv::Mat> features;
    calculateFeatures(image, kernel_size, imROI.size(), features);

    descriptor reference;
    const auto center = roi.tl() + cv::Point(roi.width / 2, roi.height / 2);
    calculateDescriptor(features, center, reference);

    cv::Mat res = cv::Mat::zeros(image.size(), CV_8UC1);

    descriptor test(reference.size());

    // \todo move ROI smoothly pixel-by-pixel
    for (int i = 0; i < image.size().width; ++i)
    {
        for (int j = 0; j < image.size().height; ++j)
        {
            calculateDescriptor(features, cv::Point(i, j), test);

            // \todo implement and use norm L2
            res.at<uchar>(j, i) = 255 * ((test - reference).norm_l2() <= eps);
        }
    }

    return res;
}
} // namespace cvlib
