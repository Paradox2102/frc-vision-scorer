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

namespace {
bool size_ok(uint32_t w, uint32_t h, size_t n) {
    return w && h && w <= 32768 && h <= 32768 && uint64_t(w) * h * 3 == n;
}

cv::Mat bgr(const uint8_t *src, uint32_t w, uint32_t h) {
    return cv::Mat(int(h), int(w), CV_8UC3, const_cast<uint8_t *>(src));
}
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

#include <zlib.h>

extern "C" cv::VideoWriter *pxcv_writer(const char *name, size_t length, uint32_t w, uint32_t h,
                                         double fps, int h264) noexcept {
    if (!length || std::memchr(name,0,length) || !w || !h || w > 32768 || h > 32768 ||
        !(std::isfinite(fps) && fps > 0)) return nullptr;
    try {
        const auto code = h264 ? cv::VideoWriter::fourcc('a','v','c','1') :
                                 cv::VideoWriter::fourcc('m','p','4','v');
        auto dest = std::make_unique<cv::VideoWriter>(std::string(name,length),cv::CAP_FFMPEG,
                                                       code,fps,cv::Size(w,h));
        return dest->isOpened() ? dest.release() : nullptr;
    } catch (...) { return nullptr; }
}

extern "C" int pxcv_append(cv::VideoWriter *writer, const uint8_t *src, size_t n,
                            uint32_t w, uint32_t h) noexcept {
    if (!size_ok(w,h,n)) return 0;
    try { writer->write(bgr(src,w,h)); return writer->isOpened(); }
    catch (...) { return 0; }
}

extern "C" void pxcv_finish(cv::VideoWriter *writer) noexcept { delete writer; }

extern "C" gzFile pxcv_gzip(const char *name, size_t length, int write) noexcept {
    if (!length || std::memchr(name,0,length)) return nullptr;
    try { return gzopen(std::string(name,length).c_str(),write ? "wb9" : "rb"); }
    catch (...) { return nullptr; }
}

extern "C" int pxcv_gzip_write(gzFile f,const uint8_t *src,size_t n) noexcept {
    return n <= INT_MAX && gzwrite(f,src,n) == int(n);
}

extern "C" int pxcv_gzip_read(gzFile f,uint8_t *dst,size_t n) noexcept {
    if (n > INT_MAX) return -1;
    return gzread(f,dst,n);
}

extern "C" int pxcv_gzip_close(gzFile f) noexcept { return gzclose(f) == Z_OK; }

extern "C" int pxcv_gray(const uint8_t *src,size_t n,uint32_t w,uint32_t h,
                          uint8_t *dst,size_t m) noexcept {
    if (!size_ok(w,h,n) || n/3 != m) return 0;
    try {
        cv::Mat gray(int(h),int(w),CV_8UC1,dst);
        cv::cvtColor(bgr(src,w,h),gray,cv::COLOR_BGR2GRAY);
        return gray.data == dst;
    } catch (...) { return 0; }
}

extern "C" int pxcv_convex(uint8_t *src,size_t n,uint32_t w,uint32_t h,
                            const int32_t *xy,size_t count,int value) noexcept {
    if (!size_ok(w,h,3*n) || count < 6 || count > 4096 || count%2) return 0;
    try {
        std::vector<cv::Point> pts;
        for (size_t j=0; j<count; j+=2) pts.emplace_back(xy[j],xy[j+1]);
        cv::fillConvexPoly(cv::Mat(int(h),int(w),CV_8UC1,src),pts,value);
        return 1;
    } catch (...) { return 0; }
}

extern "C" int pxcv_blur(uint8_t *src,size_t n,uint32_t w,uint32_t h,double sigma) noexcept {
    if (!size_ok(w,h,3*n) || !(sigma > 0 && sigma < 128)) return 0;
    try {
        cv::Mat img(int(h),int(w),CV_8UC1,src);
        cv::GaussianBlur(img,img,{},sigma);
        return 1;
    } catch (...) { return 0; }
}

extern "C" int pxcv_match(const uint8_t *src,size_t n,uint32_t w,uint32_t h,
                           const uint8_t *ref,size_t m,uint32_t tw,uint32_t th,
                           const uint8_t *mask,size_t nm,uint32_t scale,
                           float *result,size_t count,uint32_t side) noexcept {
    if (!size_ok(w,h,3*n) || !size_ok(tw,th,3*m) || nm != m || !scale || scale>16 ||
        side>4096 || count != size_t(side)*side || tw+side-1 > w*scale || th+side-1 > h*scale ||
        uint64_t(w)*h*scale*scale > 67108864) return 0;
    try {
        cv::Mat up,score;
        cv::resize(cv::Mat(int(h),int(w),CV_8UC1,const_cast<uint8_t *>(src)),up,{},scale,scale,cv::INTER_CUBIC);
        cv::Mat pattern(int(th),int(tw),CV_8UC1,const_cast<uint8_t *>(ref));
        cv::Mat mask_image(int(th),int(tw),CV_8UC1,const_cast<uint8_t *>(mask));
        cv::matchTemplate(up,pattern,score,cv::TM_CCOEFF_NORMED,mask_image);
        cv::Mat out(int(side),static_cast<int>(side),CV_32FC1,result);
        score(cv::Rect(0,0,side,side)).copyTo(out);
        return out.data == reinterpret_cast<uint8_t *>(result);
    } catch (...) { return 0; }
}

extern "C" int pxcv_dilate(const float *src,size_t n,uint32_t side,uint32_t radius,
                            float *dst,size_t m) noexcept {
    if (!side || side>4096 || n != size_t(side)*side || n != m || radius>4096) return 0;
    try {
        const int k = radius*2+1;
        auto disk = cv::getStructuringElement(cv::MORPH_ELLIPSE,{k,k});
        cv::Mat img(int(side),static_cast<int>(side),CV_32FC1,const_cast<float *>(src));
        cv::Mat out(int(side),static_cast<int>(side),CV_32FC1,dst);
        cv::dilate(img,out,disk);
        return out.data == reinterpret_cast<uint8_t *>(dst);
    } catch (...) { return 0; }
}

extern "C" int pxcv_flip(uint8_t *p,size_t n,uint32_t w,uint32_t h) noexcept {
    if (!size_ok(w,h,n)) return 0;
    try {
        auto image = bgr(p,w,h);
        cv::flip(image,image,1);
        return image.data == p;
    } catch (...) { return 0; }
}

extern "C" int pxcv_unsharp(uint8_t *p,size_t n,uint32_t w,uint32_t h,
                            uint32_t size,double sigma,double weight) noexcept {
    if (!size_ok(w,h,n) || size>255) return 0;
    try {
        auto image = bgr(p,w,h);
        cv::Mat blurred;
        cv::GaussianBlur(image,blurred,{int(size),int(size)},sigma);
        cv::addWeighted(image,weight,blurred,1-weight,0,image);
        return image.data == p;
    } catch (...) { return 0; }
}

extern "C" int pxcv_distance(const uint8_t *src,size_t n,uint32_t w,uint32_t h,float *dst,size_t m) noexcept {
    if (!w || !h || w>8192 || h>8192 || n != size_t(w)*h || n != m) return 0;
    try {
        cv::Mat img(int(h),int(w),CV_8UC1,const_cast<uint8_t *>(src));
        cv::Mat out(int(h),int(w),CV_32FC1,dst);
        cv::distanceTransform(img,out,cv::DIST_L2,5);
        return out.data == reinterpret_cast<uint8_t *>(dst);
    } catch (...) { return 0; }
}

// Packed rows are x, y, width, height, pixel count, contour length, then xy pairs.
// A negative return signals malformed input. Never expose partial output.
extern "C" int pxcv_components(const uint8_t *src,size_t n,uint32_t w,uint32_t h,
                                int32_t *dst,size_t m) noexcept {
    if (!w || !h || w>8192 || h>8192 || n != size_t(w)*h) return -1;
    try {
        cv::Mat img(int(h),int(w),CV_8UC1,const_cast<uint8_t *>(src)),labels,stats,centers;
        int count = cv::connectedComponentsWithStats(img,labels,stats,centers,8);
        size_t used = 0;
        for (int i=1;i<count;++i) {
            const int *s = stats.ptr<int>(i);
            cv::Rect box(s[0],s[1],s[2],s[3]);
            std::vector<std::vector<cv::Point>> contours;
            cv::findContours(labels(box)==i,contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE,box.tl());
            auto best = std::max_element(contours.begin(),contours.end(),[](auto &a,auto &b) {
                return cv::contourArea(a) < cv::contourArea(b);
            });
            size_t len = best==contours.end() ? 0 : best->size();
            if (used+6+len*2>m) return -1;
            for (int j=0;j<5;++j) dst[used++] = s[j];
            dst[used++] = int32_t(len);
            if (len) for (auto p:*best) { dst[used++] = p.x; dst[used++] = p.y; }
        }
        return int(used);
    } catch (...) { return -1; }
}

extern "C" int pxcv_resize_gray(const uint8_t *src,size_t n,uint32_t w,uint32_t h,
                                uint8_t *dst,size_t m,uint32_t width,uint32_t height,
                                int blur) noexcept {
    if (!size_ok(w,h,n*3) || !size_ok(width,height,m*3) || blur < 0 || blur > 99) return 0;
    try {
        cv::Mat img(int(h),int(w),CV_8UC1,const_cast<uint8_t *>(src));
        cv::Mat out(int(height),int(width),CV_8UC1,dst);
        cv::resize(img,out,out.size(),0,0,cv::INTER_AREA);
        if (blur) cv::blur(out,out,{blur,blur});
        return out.data==dst;
    } catch (...) { return 0; }
}

// Morphological opening and closing followed by filled external contours.
extern "C" int pxcv_external(uint8_t *src,size_t n,uint32_t w,uint32_t h,
                             int opening,int closing,int32_t *boxes,size_t m) noexcept {
    if (!size_ok(w,h,n*3) || opening<1 || opening>255 || closing<1 || closing>255) return -1;
    try {
        cv::Mat img(int(h),int(w),CV_8UC1,src);
        cv::morphologyEx(img,img,cv::MORPH_OPEN,cv::getStructuringElement(cv::MORPH_RECT,{opening,opening}));
        cv::morphologyEx(img,img,cv::MORPH_CLOSE,cv::getStructuringElement(cv::MORPH_RECT,{closing,closing}));
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(img,contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);
        if (contours.size()*4>m) return -1;
        img.setTo(0);
        for (size_t i=0;i<contours.size();++i) {
            const cv::Rect box=cv::boundingRect(contours[i]);
            boxes[i*4]=box.x; boxes[i*4+1]=box.y; boxes[i*4+2]=box.width; boxes[i*4+3]=box.height;
            cv::drawContours(img,contours,int(i),cv::Scalar(1),cv::FILLED);
        }
        return int(contours.size());
    } catch (...) { return -1; }
}

extern "C" int pxcv_contour(const uint8_t *src,size_t n,uint32_t w,uint32_t h,
                            double eps,int32_t *xy,size_t cap) noexcept {
    try {
        if (!w || !h || w > 32768 || h > 32768 || n != size_t(w)*h) return -1;
        cv::Mat img(h,w,CV_8U,const_cast<uint8_t *>(src));
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(img,contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);
        if (contours.empty()) return 0;
        size_t best=0;
        double area=cv::contourArea(contours.front());
        for (size_t i=1;i<contours.size();++i) {
            const double a=cv::contourArea(contours[i]);
            if (a>area) { best=i; area=a; }
        }
        std::vector<cv::Point> points;
        cv::approxPolyDP(contours[best],points,eps,true);
        if (points.size() > INT_MAX) return -1;
        if (points.size() <= cap/2) {
            for (size_t i=0;i<points.size();++i) {
                xy[2*i]=points[i].x;
                xy[2*i+1]=points[i].y;
            }
        }
        return int(points.size());
    } catch (...) { return -1; }
}

extern "C" int pxcv_hsv(const uint8_t *src,size_t n,uint32_t w,uint32_t h,
                         uint8_t *dst,size_t m) noexcept {
    if (!size_ok(w,h,n) || n!=m) return 0;
    try {
        cv::Mat hsv(int(h),int(w),CV_8UC3,dst);
        cv::cvtColor(bgr(src,w,h),hsv,cv::COLOR_BGR2HSV);
        return hsv.data == dst;
    } catch (...) { return 0; }
}

extern "C" int pxcv_dilate_rect(uint8_t *src,size_t n,uint32_t w,uint32_t h,uint32_t k) noexcept {
    if (!size_ok(w,h,n*3) || k<1 || k>255) return 0;
    try {
        cv::Mat data(int(h),int(w),CV_8UC1,src);
        cv::dilate(data,data,cv::getStructuringElement(cv::MORPH_RECT,cv::Size(k,k)));
        return data.data == src;
    } catch (...) { return 0; }
}
