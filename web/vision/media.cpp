// Narrow OpenCV C ABI. All frames are contiguous 8-bit BGR, owned by Blood.
// No cv::Mat header backed by a Blood slice is retained across a call.
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <sys/stat.h>

namespace {
bool size_ok(uint32_t w, uint32_t h, size_t n) {
    return w && h && w <= 32768 && h <= 32768 && uint64_t(w) * h * 3 == n;
}

cv::Mat bgr(const uint8_t *src, uint32_t w, uint32_t h) {
    return cv::Mat(int(h), int(w), CV_8UC3, const_cast<uint8_t *>(src));
}
}

extern "C" cv::VideoCapture *pxcv_open(const char *name, size_t length, double *props, size_t n) noexcept {
    if (!length || n != 4 || std::memchr(name, 0, length)) return nullptr;
    try {
        std::string path(name, length);
        struct stat st{};
        if (stat(path.c_str(), &st) || !S_ISREG(st.st_mode)) return nullptr;
        auto cap = std::make_unique<cv::VideoCapture>(path, cv::CAP_FFMPEG);
        if (!cap->isOpened()) return nullptr;
        props[0] = cap->get(cv::CAP_PROP_FRAME_WIDTH);
        props[1] = cap->get(cv::CAP_PROP_FRAME_HEIGHT);
        props[2] = cap->get(cv::CAP_PROP_FPS);
        props[3] = cap->get(cv::CAP_PROP_FRAME_COUNT);
        return cap.release();
    } catch (...) { return nullptr; }
}

extern "C" void pxcv_close(cv::VideoCapture *cap) noexcept { delete cap; }

extern "C" int pxcv_seek(cv::VideoCapture *cap, double pos, int millis) noexcept {
    try { return cap->set(millis ? cv::CAP_PROP_POS_MSEC : cv::CAP_PROP_POS_FRAMES, pos); }
    catch (...) { return 0; }
}

extern "C" int pxcv_grab(cv::VideoCapture *cap) noexcept {
    try { return cap->grab(); }
    catch (...) { return -1; }
}

extern "C" int pxcv_retrieve(cv::VideoCapture *cap, uint32_t w, uint32_t h,
                              uint8_t *dst, size_t n) noexcept {
    if (!size_ok(w,h,n)) return 0;
    try {
        auto image = bgr(dst,w,h);
        return cap->retrieve(image) && image.data == dst;
    } catch (...) { return 0; }
}

extern "C" int pxcv_resize(const uint8_t *src, size_t n, uint32_t w, uint32_t h,
                           uint8_t *dst, size_t m, uint32_t width, uint32_t height,
                           int area) noexcept {
    if (!size_ok(w,h,n) || !size_ok(width,height,m)) return 0;
    try {
        auto out = bgr(dst,width,height);
        cv::resize(bgr(src,w,h), out, out.size(), 0, 0, area == 2 ? cv::INTER_CUBIC : area ? cv::INTER_AREA : cv::INTER_LINEAR);
        return out.data == dst;
    } catch (...) { return 0; }
}

// Return required capacity if it does not fit. A caller never sees partial data.
extern "C" size_t pxcv_encode(const uint8_t *src, size_t n, uint32_t w, uint32_t h,
                              int quality, uint8_t *dst, size_t m) noexcept {
    if (!size_ok(w,h,n) || quality < -1 || quality > 100) return 0;
    try {
        std::vector<uint8_t> buf;
        std::vector<int> params;
        if (quality >= 0) params = {cv::IMWRITE_JPEG_QUALITY,quality};
        if (!cv::imencode(quality < 0 ? ".png" : ".jpg", bgr(src,w,h), buf, params)) return 0;
        if (!buf.empty() && buf.size() <= m) std::memcpy(dst,buf.data(),buf.size());
        return buf.size();
    } catch (...) { return 0; }
}

extern "C" int pxcv_decode(const uint8_t *src, size_t n, uint8_t *dst, size_t m,
                           uint32_t *shape, size_t count) noexcept {
    if (!n || n > INT_MAX || count != 2) return 0;
    try {
        const auto buf = cv::Mat(1, int(n), CV_8UC1, const_cast<uint8_t *>(src));
        const auto img = cv::imdecode(buf,cv::IMREAD_COLOR);
        if (img.empty() || !img.isContinuous()) return 0;
        shape[0] = img.cols;
        shape[1] = img.rows;
        if (!size_ok(img.cols,img.rows,m)) return 2;
        std::memcpy(dst,img.data,m);
        return 1;
    } catch (...) { return 0; }
}
