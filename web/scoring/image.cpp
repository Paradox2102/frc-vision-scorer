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

extern "C" int pximage_hsv(const uint8_t *src, size_t n,
    uint8_t *dst, size_t m) noexcept {
    if (!n || n % 3 || n != m || n > 3ULL*32768*32768) return 0;
    try {
        cv::cvtColor(view(src,n/3,1,CV_8UC3),view(dst,n/3,1,CV_8UC3),cv::COLOR_BGR2HSV);
        return 1;
    } catch (...) { return 0; }
}

extern "C" int pximage_polygon(const int32_t *xy, size_t n,
    uint32_t w, uint32_t h, int shift, uint8_t *mask, size_t m) noexcept {
    if (!grid(m,w,h) || n < 6 || n % 2 || n > 65536 || shift < 0 || shift > 16) return 0;
    try {
        std::vector<cv::Point> pts;
        for (size_t i=0; i<n; i+=2) pts.emplace_back(xy[i],xy[i+1]);
        auto p = static_cast<const cv::Point*>(pts.data());
        int count = int(pts.size());
        cv::fillPoly(view(mask,w,h,CV_8UC1),&p,&count,1,cv::Scalar(1),cv::LINE_8,shift);
        return 1;
    } catch (...) { return 0; }
}

extern "C" int pximage_morph(const uint8_t *src, size_t n, uint32_t w,
    uint32_t h, int radius, int ellipse, uint8_t *dst, size_t m) noexcept {
    if (!grid(n,w,h) || n != m || radius < -256 || radius > 256) return 0;
    try {
        int k = 2*std::abs(radius)+1;
        auto element = cv::getStructuringElement(ellipse ? cv::MORPH_ELLIPSE : cv::MORPH_RECT,{k,k});
        cv::morphologyEx(view(src,w,h,CV_8UC1),view(dst,w,h,CV_8UC1),
                         radius < 0 ? cv::MORPH_ERODE : cv::MORPH_DILATE, element);
        return 1;
    } catch (...) { return 0; }
}

#include <opencv2/photo.hpp>
extern "C" int pximage_box(const float *src, size_t n, uint32_t w, uint32_t h,
    uint32_t k, float *dst, size_t m) noexcept {
    if (!grid(n,w,h) || m != n || !k || k > 255) return 0;
    try {
        cv::blur(view(src,w,h,CV_32FC1),view(dst,w,h,CV_32FC1),cv::Size(k,k));
        return 1;
    } catch (...) { return 0; }
}

extern "C" int pximage_inpaint(const uint8_t *src, size_t n, uint32_t w, uint32_t h,
    const uint8_t *mask, size_t a, uint8_t *dst, size_t b) noexcept {
    if (!grid(n,w,h) || a != n || b != n) return 0;
    try {
        cv::inpaint(view(src,w,h,CV_8UC1),view(mask,w,h,CV_8UC1),view(dst,w,h,CV_8UC1),9,cv::INPAINT_TELEA);
        return 1;
    } catch (...) { return 0; }
}

extern "C" int pximage_spread(const uint8_t *src, size_t n, uint32_t w, uint32_t h,
    uint32_t r, float *dist, size_t a, float *maxima, size_t b) noexcept {
    if (!grid(n,w,h) || a != n || b != n || r > 255) return 0;
    try {
        auto d = view(dist,w,h,CV_32FC1);
        cv::distanceTransform(view(src,w,h,CV_8UC1),d,cv::DIST_L2,5);
        auto kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE,cv::Size(2*r+1,2*r+1));
        cv::dilate(d,view(maxima,w,h,CV_32FC1),kernel);
        return 1;
    } catch (...) { return 0; }
}

extern "C" int pximage_bounds(const uint8_t *src, size_t n, uint32_t w, uint32_t h,
    double *dst, size_t m) noexcept {
    if (!grid(n,w,h) || m != 3) return 0;
    try {
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(view(src,w,h,CV_8UC1),contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);
        if (contours.empty()) return 0;
        auto largest = std::max_element(contours.begin(),contours.end(),
            [](const auto& a, const auto& b) { return cv::contourArea(a) < cv::contourArea(b); });
        std::vector<cv::Point> hull;
        cv::convexHull(*largest,hull);
        dst[0] = cv::contourArea(hull);
        auto box = cv::minAreaRect(*largest);
        dst[1] = box.size.width;
        dst[2] = box.size.height;
        return 1;
    } catch (...) { return 0; }
}
