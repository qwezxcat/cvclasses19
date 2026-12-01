
/* Split and merge segmentation algorithm implementation.
 * @file
 * @date 2018-09-05
 * @author Anonymous
 */

#include "cvlib.hpp"
#include <vector>

namespace
{
struct Region
{
    int parent;
    int count;
    double sum;
    double sum_sq;
};

void split_image(cv::Mat image, double stddev, cv::Mat& labels, std::vector<Region>& regions)
{
    if (image.empty())
        return;

    cv::Mat mean;
    cv::Mat dev;
    cv::meanStdDev(image, mean, dev);

    if (dev.at<double>(0) <= stddev || image.total() == 1)
    {
        const auto id = static_cast<int>(regions.size());
        const auto count = static_cast<int>(image.total());
        const auto m = mean.at<double>(0);
        const auto d = dev.at<double>(0);

        regions.push_back({id, count, m * count, (d * d + m * m) * count});

        cv::Size size;
        cv::Point offset;
        image.locateROI(size, offset);
        labels(cv::Rect(offset, image.size())).setTo(id);

        image.setTo(mean);
        return;
    }

    const auto width = image.cols;
    const auto height = image.rows;

    split_image(image(cv::Range(0, height / 2), cv::Range(0, width / 2)), stddev, labels, regions);
    split_image(image(cv::Range(0, height / 2), cv::Range(width / 2, width)), stddev, labels, regions);
    split_image(image(cv::Range(height / 2, height), cv::Range(width / 2, width)), stddev, labels, regions);
    split_image(image(cv::Range(height / 2, height), cv::Range(0, width / 2)), stddev, labels, regions);
}

int find_region(std::vector<Region>& regions, int id)
{
    while (regions[id].parent != id)
    {
        regions[id].parent = regions[regions[id].parent].parent;
        id = regions[id].parent;
    }

    return id;
}

bool merge_regions(std::vector<Region>& regions, int a, int b, double stddev)
{
    a = find_region(regions, a);
    b = find_region(regions, b);

    if (a == b)
        return false;

    const auto mean_a = regions[a].sum / regions[a].count;
    const auto mean_b = regions[b].sum / regions[b].count;

    if (std::abs(mean_a - mean_b) >= stddev)
        return false;

    const auto count = regions[a].count + regions[b].count;
    const auto sum = regions[a].sum + regions[b].sum;
    const auto sum_sq = regions[a].sum_sq + regions[b].sum_sq;
    const auto mean = sum / count;
    const auto variance = sum_sq / count - mean * mean;

    if (variance > stddev * stddev)
        return false;

    regions[a].count = count;
    regions[a].sum = sum;
    regions[a].sum_sq = sum_sq;
    regions[b].parent = a;

    return true;
}

void merge_image(cv::Mat& image, const cv::Mat& labels, std::vector<Region>& regions, double stddev)
{
    bool changed;

    do
    {
        changed = false;

        for (int y = 0; y < image.rows; ++y)
        {
            for (int x = 0; x < image.cols; ++x)
            {
                const auto id = labels.at<int>(y, x);

                if (x + 1 < image.cols && merge_regions(regions, id, labels.at<int>(y, x + 1), stddev))
                    changed = true;

                if (y + 1 < image.rows && merge_regions(regions, id, labels.at<int>(y + 1, x), stddev))
                    changed = true;
            }
        }
    } while (changed);

    cv::Mat result(image.size(), CV_64F);

    for (int y = 0; y < image.rows; ++y)
    {
        for (int x = 0; x < image.cols; ++x)
        {
            const auto id = find_region(regions, labels.at<int>(y, x));
            result.at<double>(y, x) = regions[id].sum / regions[id].count;
        }
    }

    result.convertTo(image, image.type());
}
} // namespace

namespace cvlib
{
cv::Mat split_and_merge(const cv::Mat& image, double stddev)
{
    if (image.empty())
        return image.clone();

    CV_Assert(image.channels() == 1 && stddev >= 0);

    cv::Mat labels(image.size(), CV_32S);
    std::vector<Region> regions;

    // split part
    cv::Mat res = image.clone();
    split_image(res, stddev, labels, regions);

    // merge part
    merge_image(res, labels, regions, stddev);
    return res;
}
} // namespace cvlib
