// Borrowed BGR buffers and OpenCV drawing operations. No persistent handles.
// Boxes, colors, typography, compositing choices and tracking state live in Blood.
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cstdint>

namespace {
bool valid(size_t n, uint32_t w, uint32_t h, size_t channels = 3) {
    return w && h && w <= 32768 && h <= 32768 && n == size_t(w) * h * channels;
}
cv::Scalar color(uint32_t rgb) {
    return cv::Scalar(rgb & 255u, (rgb >> 8) & 255u, (rgb >> 16) & 255u);
}
std::vector<cv::Point> points(const int32_t *xy, size_t count) {
    std::vector<cv::Point> out;
    out.reserve(count/2);
    for (size_t i=1; i<count; i+=2) out.emplace_back(xy[i-1], xy[i]);
    return out;
}
}
#define IMAGE uint8_t* data, size_t len, uint32_t w, uint32_t h
#define BEGIN if (!valid(len,w,h)) return; try { cv::Mat target(h,w,CV_8UC3,data);
#define END } catch (...) {}
extern "C" {
void pxhud_line(IMAGE,int32_t x,int32_t y,int32_t u,int32_t v,uint32_t rgb,int32_t weight,int32_t type,double tip) noexcept {
    BEGIN
    if (tip > 0) cv::arrowedLine(target,{x,y},{u,v},color(rgb),weight,type,0,tip);
    else cv::line(target,{x,y},{u,v},color(rgb),weight,type);
    END
}
void pxhud_rect(IMAGE,int32_t x,int32_t y,int32_t u,int32_t v,uint32_t rgb,int32_t weight,double alpha) noexcept {
    BEGIN
    if (alpha >= 1) cv::rectangle(target,{x,y},{u,v},color(rgb),weight);
    else {
        auto rect = cv::Rect(x,y,u-x+1,v-y+1) & cv::Rect(0,0,w,h);
        if (rect.empty()) return;
        auto roi = target(rect);
        cv::Mat layer(roi.size(),roi.type(),color(rgb));
        cv::addWeighted(layer,alpha,roi,1.0-alpha,0,roi);
    }
    END
}
void pxhud_circle(IMAGE,int32_t x,int32_t y,int32_t radius,uint32_t rgb,int32_t weight,int32_t type) noexcept {
    BEGIN
    cv::circle(target,{x,y},radius,color(rgb),weight,type);
    END
}
void pxhud_text(IMAGE,const uint8_t* text,size_t size,int32_t x,int32_t y,double scale,uint32_t rgb,int32_t weight,int32_t type) noexcept {
    BEGIN
    if (size) cv::putText(target,std::string((const char*)text,size),{x,y},cv::FONT_HERSHEY_SIMPLEX,scale,color(rgb),weight,type);
    END
}
void pxhud_measure(const uint8_t* text,size_t size,double scale,int32_t weight,int32_t* out,size_t count) noexcept {
    if (count < 2) return;
    try {
        auto s = cv::getTextSize(size ? std::string((const char*)text,size) : std::string(),
                                 cv::FONT_HERSHEY_SIMPLEX,scale,weight,nullptr);
        out[0] = s.width;
        out[1] = s.height;
    } catch (...) {}
}
void pxhud_poly(IMAGE,const int32_t* xy,size_t count,uint32_t rgb,int32_t weight,int32_t type,int32_t closed,double alpha) noexcept {
    BEGIN
    auto p = points(xy,count);
    if (p.empty()) return;
    if (weight > 0) cv::polylines(target,p,closed!=0,color(rgb),weight,type);
    else if (alpha >= 1.0) cv::fillPoly(target,p,color(rgb),type);
    else {
        auto roi = cv::boundingRect(p) & cv::Rect(0,0,w,h);
        if (roi.empty()) return;
        auto view = target(roi);
        auto overlay = view.clone();
        cv::fillPoly(overlay,p,color(rgb),type,0,-roi.tl());
        cv::addWeighted(overlay,alpha,view,1-alpha,0,view);
    }
    END
}
void pxhud_mask(IMAGE,const uint8_t* bytes,size_t count,uint32_t rgb,double alpha) noexcept {
    BEGIN
    if (!valid(count,w,h,1)) return;
    cv::Mat mask(h,w,CV_8UC1,const_cast<uint8_t*>(bytes));
    auto roi = cv::boundingRect(mask);
    if (roi.empty()) return;
    auto view = target(roi);
    auto overlay = view.clone();
    overlay.setTo(color(rgb),mask(roi));
    cv::addWeighted(overlay,alpha,view,1-alpha,0,view);
    END
}
void pxhud_fill_mask(IMAGE,const int32_t* xy,size_t count) noexcept {
    if (!valid(len,w,h,1) || count < 6) return;
    try {
        cv::Mat mask(h,w,CV_8UC1,data);
        cv::fillPoly(mask,points(xy,count),1);
    } catch (...) {}
}
size_t pxhud_contour(const uint8_t* data,size_t len,uint32_t w,uint32_t h,double eps,int32_t* out,size_t count) noexcept {
    if (!valid(len,w,h,1)) return 0;
    try {
        cv::Mat mask(h,w,CV_8UC1,const_cast<uint8_t*>(data));
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask,contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);
        if (contours.empty()) return 0;
        auto largest = std::max_element(contours.begin(),contours.end(),
            [](const auto& a,const auto& b){ return cv::contourArea(a) < cv::contourArea(b); });
        std::vector<cv::Point> shape;
        cv::approxPolyDP(*largest,shape,eps,true);
        if (count >= shape.size()*2) for (size_t i=0; i<shape.size(); ++i) {
            out[2*i]=shape[i].x;
            out[2*i+1]=shape[i].y;
        }
        return shape.size();
    } catch (...) { return 0; }
}
}

extern "C" int32_t pxhud_thumbnail(const uint8_t* bytes,size_t n,uint32_t w,uint32_t h,
                                   const float* matrix,size_t count,uint32_t tw,uint32_t th,
                                   uint8_t* dest,size_t size) noexcept {
    if (!valid(n,w,h) || !valid(size,tw,th,1)) return 0;
    try {
        cv::Mat input(h,w,CV_8UC3,const_cast<uint8_t*>(bytes)), mapped, grey;
        if (count == 9) {
            cv::Mat transform(3,3,CV_32FC1,const_cast<float*>(matrix));
            cv::transform(input,mapped,transform);
        } else mapped = input;
        cv::cvtColor(mapped,grey,cv::COLOR_BGR2GRAY);
        cv::Mat result(th,tw,CV_8UC1,dest);
        cv::resize(grey,result,result.size(),0,0,cv::INTER_AREA);
        return 1;
    } catch (...) { return 0; }
}

extern "C" void pxhud_ellipse(IMAGE,int32_t x,int32_t y,int32_t radius,double from,double to,uint32_t rgb,int32_t weight) noexcept {
    BEGIN
    cv::ellipse(target,{x,y},{radius,radius},0,from,to,color(rgb),weight,cv::LINE_AA);
    END
}

extern "C" void pxhud_blend(IMAGE,const uint8_t* pixels,size_t n,double alpha) noexcept {
    BEGIN
    if (len != n) return;
    cv::Mat src(h,w,CV_8UC3,const_cast<uint8_t*>(pixels));
    cv::addWeighted(src,alpha,target,1-alpha,0,target);
    END
}

extern "C" void pxhud_hsv(const uint8_t* data,size_t len,uint32_t w,uint32_t h,uint8_t* dest,size_t n) noexcept {
    if (!valid(len,w,h) || n != len) return;
    try {
        cv::Mat src(h,w,CV_8UC3,const_cast<uint8_t*>(data)), dst(h,w,CV_8UC3,dest);
        cv::cvtColor(src,dst,cv::COLOR_BGR2HSV);
    } catch (...) {}
}

extern "C" void pxhud_dilate(IMAGE,int32_t k) noexcept {
    if (!valid(len,w,h,1) || k < 1 || k > 65) return;
    try {
        cv::Mat mask(h,w,CV_8UC1,data);
        cv::dilate(mask,mask,cv::getStructuringElement(cv::MORPH_ELLIPSE,{k,k}));
    } catch (...) {}
}

extern "C" void pxhud_density(const float* data,size_t n,uint32_t w,uint32_t h,double sigma,
                               float* result,size_t size,uint32_t tw,uint32_t th) noexcept {
    if (!valid(n,w,h,1) || !valid(size,tw,th,1)) return;
    try {
        cv::Mat src(h,w,CV_32F,const_cast<float*>(data)), smooth, flipped, dst(th,tw,CV_32F,result);
        if (sigma > 0) cv::GaussianBlur(src,smooth,cv::Size(),sigma,sigma);
        else smooth = src;
        cv::flip(smooth,flipped,0);
        cv::resize(flipped,dst,dst.size(),0,0,cv::INTER_LINEAR);
    } catch (...) {}
}

extern "C" void pxhud_oval(IMAGE,int32_t x,int32_t y,int32_t a,int32_t b,uint32_t rgb,int32_t weight) noexcept {
    BEGIN
    cv::ellipse(target,{x,y},{a,b},0,0,360,color(rgb),weight,cv::LINE_AA);
    END
}
