// Image primitives only. All buffers are borrowed for the call and the
// caller retains ownership. Sizes are in elements, including for f32.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace {
bool grid(size_t n, uint32_t w, uint32_t h, size_t channels = 1) {
    return w && h && w < 32767 && h < 32767 && size_t(w)*h*channels == n;
}
template<typename T>
cv::Mat view(const T *data, int w, int h, int type) {
    return cv::Mat(h,w,type,const_cast<T*>(data));
}
}

extern "C" int pximage_colors(const uint8_t *src, size_t len,
    uint8_t *hsv, size_t a, uint8_t *lab, size_t b) noexcept {
    if (!len || len%3 || len > 3ULL*32768*32768 || a != len || b != len) return 0;
    try {
        auto count = int(len/3);
        auto image = view(src,count,1,CV_8UC3);
        cv::cvtColor(image,view(hsv,count,1,CV_8UC3),cv::COLOR_BGR2HSV);
        cv::cvtColor(image,view(lab,count,1,CV_8UC3),cv::COLOR_BGR2Lab);
        return 1;
    } catch (...) { return 0; }
}

extern "C" int pximage_blur(const float *src, size_t n, uint32_t w, uint32_t h,
    double sigma, float *dst, size_t m) noexcept {
    if (!grid(n,w,h) || m != n || !(sigma > 0.0 && sigma < 256.0)) return 0;
    try {
        cv::GaussianBlur(view(src,w,h,CV_32FC1),view(dst,w,h,CV_32FC1),cv::Size(),sigma,sigma);
        return 1;
    } catch (...) { return 0; }
}

extern "C" int pximage_labels(const uint8_t *src, size_t n, uint32_t w, uint32_t h,
    int32_t *labels, size_t m) noexcept {
    if (!grid(n,w,h) || m != n) return 0;
    try {
        return cv::connectedComponents(view(src,w,h,CV_8UC1),view(labels,w,h,CV_32SC1),8,CV_32S);
    } catch (...) { return 0; }
}

extern "C" int pximage_contour(const uint8_t *src, size_t n, uint32_t w, uint32_t h,
    double epsilon, int32_t *dst, size_t m) noexcept {
    if (!grid(n,w,h) || !(epsilon >= 0 && epsilon < 1e6)) return 0;
    try {
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(view(src,w,h,CV_8UC1),contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);
        if (contours.empty()) return 0;
        auto largest = std::max_element(contours.begin(),contours.end(),
            [](const auto& a, const auto& b) { return cv::contourArea(a) < cv::contourArea(b); });
        std::vector<cv::Point> reduced;
        cv::approxPolyDP(*largest,reduced,epsilon,true);
        if (reduced.size() > m/2) return 0;
        for (size_t i=0;i<reduced.size();++i) {
            dst[2*i] = reduced[i].x;
            dst[2*i+1] = reduced[i].y;
        }
        return int(reduced.size());
    } catch (...) { return 0; }
}
