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

#include <opencv2/video/tracking.hpp>

extern "C" int32_t pxhud_warp(const uint8_t* pixels,size_t n,uint32_t w,uint32_t h,const double* m,
                               size_t count,uint8_t* output,size_t size,uint32_t side) noexcept {
    if (!valid(n,w,h) || count != 6 || !valid(size,side,side)) return 0;
    try {
        cv::Mat src(h,w,CV_8UC3,const_cast<uint8_t*>(pixels)), dst(side,side,CV_8UC3,output);
        cv::Mat transform(2,3,CV_64F,const_cast<double*>(m));
        cv::warpAffine(src,dst,transform,dst.size(),cv::INTER_LINEAR | cv::WARP_INVERSE_MAP);
        return 1;
    } catch (...) {return 0;}
}

extern "C" void pxhud_blur(float* data,size_t count,uint32_t w,uint32_t h,int32_t k,double sigma) noexcept {
    if (!valid(count,w,h,1) || k <= 0 || k > 65) return;
    try {
        cv::Mat v(h,w,CV_32F,data);
        cv::GaussianBlur(v,v,{k,k},sigma);
    } catch (...) {}
}

extern "C" void pxhud_sample(const float* data,size_t count,uint32_t w,uint32_t h,const float* xy,
                             size_t n,float* out,size_t size) noexcept {
    if (!valid(count,w,h,1) || size*2 != n || size >= 32767) return;
    try {
        cv::Mat src(h,w,CV_32F,const_cast<float*>(data)), dst(1,int(size),CV_32F,out);
        cv::Mat points(1,int(size),CV_32FC2,const_cast<float*>(xy));
        cv::remap(src,dst,points,cv::Mat(),cv::INTER_LINEAR);
    } catch (...) {}
}

extern "C" void pxhud_expand(IMAGE,int32_t a,int32_t b) noexcept {
    if (!valid(len,w,h,1) || a <= 0 || b <= 0 || a > 65 || b > 65) return;
    try {
        cv::Mat m(h,w,CV_8U,data);
        cv::dilate(m,m,cv::getStructuringElement(cv::MORPH_RECT,{a,b}));
    } catch (...) {}
}

extern "C" uint64_t pxhud_components(const uint8_t* data,size_t n,uint32_t w,uint32_t h,int32_t* output,
                                    size_t count,double* stats,size_t size) noexcept {
    if (!valid(n,w,h,1) || n != count) return 0;
    try {
        cv::Mat mask(h,w,CV_8U,const_cast<uint8_t*>(data)), labels(h,w,CV_32S,output), table, center;
        int k = cv::connectedComponentsWithStats(mask,labels,table,center);
        if (size_t(k)*7 > size) return 0;
        for (int i=0; i<k; ++i) {
            for (int j=0;j<5;++j) stats[i*7+j] = table.at<int>(i,j);
            for (int j=0;j<2;++j) stats[i*7+5+j] = center.at<double>(i,j);
        }
        return k;
    } catch (...) {return 0;}
}

extern "C" uint64_t pxhud_flow(const uint8_t* first,size_t n,const uint8_t* last,size_t m,const uint8_t* mask,
                              size_t p,uint32_t side,const double* options,size_t count,double* out,size_t size) noexcept {
    if (!valid(n,side,side,1) || n!=m || n!=p || count!=5 || !(options[0] > 0 && options[0] <= 512)) return 0;
    try {
        cv::Mat a(side,side,CV_8U,const_cast<uint8_t*>(first)), b(side,side,CV_8U,const_cast<uint8_t*>(last));
        cv::Mat roi(side,side,CV_8U,const_cast<uint8_t*>(mask));
        std::vector<cv::Point2f> orig, next, rev;
        std::vector<uchar> status, recovered;
        std::vector<float> error, err;
        cv::goodFeaturesToTrack(a,orig,int(options[0]),options[1],options[2],roi,3);
        if (orig.empty() || orig.size()*9 > size) return 0;
        cv::Size win{int(options[3]),int(options[3])};
        cv::TermCriteria term(3,12,0.04);
        cv::calcOpticalFlowPyrLK(a,b,orig,next,status,error,win,int(options[4]),term);
        cv::calcOpticalFlowPyrLK(b,a,next,rev,recovered,err,win,int(options[4]),term);
        for (size_t i=0;i<orig.size();++i) {
            size_t k=i*9;
            out[k]=orig[i].x; out[k+1]=orig[i].y; out[k+2]=next[i].x; out[k+3]=next[i].y;
            out[k+4]=rev[i].x; out[k+5]=rev[i].y; out[k+6]=status[i]; out[k+7]=recovered[i];
            out[k+8]=error[i];
        }
        return orig.size();
    } catch (...) {return 0;}
}

extern "C" void pxhud_path(IMAGE,const int32_t* coords,size_t count,uint32_t rgb,int32_t weight,
                           int32_t closed,double alpha) noexcept {
    BEGIN
    const auto p = points(coords,count);
    if (p.size() < 2) return;
    if (weight > 0) cv::polylines(target,p,closed!=0,color(rgb),weight,cv::LINE_AA,4);
    else {
        auto tmp = target.clone();
        cv::fillConvexPoly(tmp,p,color(rgb),cv::LINE_AA,4);
        cv::addWeighted(tmp,alpha,target,1-alpha,0,target);
    }
    END
}
