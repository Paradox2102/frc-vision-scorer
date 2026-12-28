// OpenCV primitives on borrowed buffers. Blood owns the comb criterion,
// transform acceptance, blending weights and sharpening.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>

namespace {
bool sized(uint32_t w,uint32_t h,size_t n,size_t channels) {
    return w && h && w<=32768 && h<=32768 && uint64_t(w)*h*channels==n;
}
cv::Mat pixels(const uint8_t* data,uint32_t w,uint32_t h) {
    return cv::Mat(int(h),int(w),CV_8UC3,const_cast<uint8_t*>(data));
}
cv::Mat gray(const uint8_t* data,uint32_t w,uint32_t h) {
    cv::Mat out;
    cv::cvtColor(pixels(data,w,h),out,cv::COLOR_BGR2GRAY);
    return out;
}
cv::Mat scaled(const uint8_t* data,uint32_t w,uint32_t h,cv::Size shape) {
    cv::Mat a,b;
    gray(data,w,h).convertTo(a,CV_32F,1.0/255);
    cv::resize(a,b,shape,0,0,cv::INTER_CUBIC);
    return b;
}
}

extern "C" void pxcv_box_blur(float* data,size_t n,uint32_t w,uint32_t h,int32_t a,int32_t b) noexcept {
    if (!sized(w,h,n,1) || a<1 || a>65 || b<1 || b>65) return;
    try { cv::Mat m(h,w,CV_32F,data); cv::blur(m,m,{a,b}); } catch (...) {}
}

extern "C" void pxcv_blur_field(float* data,size_t n,uint32_t w,uint32_t h,double sigma) noexcept {
    if (!sized(w,h,n,3) || !(sigma>0 && sigma<=50)) return;
    try { cv::Mat m(h,w,CV_32FC3,data); cv::GaussianBlur(m,m,{},sigma); } catch (...) {}
}

extern "C" double pxcv_field_sharpness(const uint8_t* data,size_t n,uint32_t w,uint32_t h) noexcept {
    if (!sized(w,h,n,3)) return 0;
    try {
        cv::Mat edges;
        cv::Laplacian(gray(data,w,h),edges,CV_64F);
        cv::Scalar mean,sd;
        cv::meanStdDev(edges,mean,sd);
        return sd[0]*sd[0];
    } catch (...) { return 0; }
}

extern "C" double pxcv_align_fields(const uint8_t* a,size_t n,uint32_t w,uint32_t h,const uint8_t* b,size_t m,
                                     float* warp,size_t len,float* out,size_t size,uint8_t* mask,size_t count,double s) noexcept {
    if (!sized(w,h,n,3) || n!=m || len!=6 || size!=n || count!=n/3 || !(s>=0.5 && s<=2)) return -1;
    try {
        cv::Size shape(std::max(8,cvRound(w*s)),std::max(8,cvRound(h*s)));
        cv::Mat ref=scaled(a,w,h,shape), other=scaled(b,w,h,shape), window;
        cv::createHanningWindow(window,shape,CV_32F);
        cv::Point2d shift=cv::phaseCorrelate(ref.clone(),other.clone(),window);
        if (std::abs(shift.x)>0.35*shape.width || std::abs(shift.y)>0.35*shape.height) shift={0,0};
        cv::Mat map(2,3,CV_32F,warp);
        cv::setIdentity(map);
        warp[2]=float(shift.x);
        warp[5]=float(shift.y);
        double ecc=cv::findTransformECC(ref,other,map,cv::MOTION_AFFINE,{3,60,1e-4},cv::noArray(),3);
        warp[2]/=s;
        warp[5]/=s;
        cv::Mat target(h,w,CV_32FC3,out), valid(h,w,CV_8U,mask), original;
        pixels(b,w,h).convertTo(original,CV_32FC3);
        cv::warpAffine(original,target,map,target.size(),cv::INTER_CUBIC|cv::WARP_INVERSE_MAP,cv::BORDER_REPLICATE);
        cv::warpAffine(cv::Mat::ones(h,w,CV_8U),valid,map,valid.size(),cv::INTER_NEAREST|cv::WARP_INVERSE_MAP);
        return ecc;
    } catch (...) { return -1; }
}
