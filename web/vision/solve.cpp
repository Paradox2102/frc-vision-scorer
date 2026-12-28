// OpenCV nonlinear least squares and planar solvers only. Candidate
// generation, ranking, validation and projection are implemented in Blood.
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <cstring>
#include <vector>

namespace {
cv::Mat rows(const double *data, size_t n, int cols) {
    return cv::Mat(int(n/cols), cols, CV_64F, const_cast<double *>(data));
}

bool matches(size_t obj, size_t img) {
    return obj > 0 && obj <= INT_MAX && obj%3 == 0 && img == (obj/3)*2;
}
}

extern "C" int pxcv_homography(const double *img, size_t n, const double *field, size_t m,
                               double *out, size_t size) noexcept {
    if (n != m || n < 8 || n > INT_MAX || n%2 || size != 9) return 0;
    try {
        auto h = cv::findHomography(rows(img,n,2),rows(field,n,2),0);
        if (h.total() != 9 || h.type() != CV_64F || !h.isContinuous()) return 0;
        std::memcpy(out,h.data,9*sizeof(double));
        return 1;
    } catch (...) { return 0; }
}

extern "C" int pxcv_pnp(const double *obj, size_t n, const double *img, size_t m,
                        const double *k, size_t nk, int method,
                        double *out, size_t size) noexcept {
    if (!matches(n,m) || nk != 9 || size != 12) return 0;
    try {
        std::vector<cv::Mat> rv,tv;
        const auto count = cv::solvePnPGeneric(rows(obj,n,3),rows(img,m,2),rows(k,nk,3),
            cv::noArray(),rv,tv,false,static_cast<cv::SolvePnPMethod>(method));
        if (count < 1 || count > 2) return 0;
        for (int i=0; i<count; ++i) {
            for (int a=0; a<3; ++a) {
                out[6*i+a] = rv[i].at<double>(a);
                out[6*i+3+a] = tv[i].at<double>(a);
            }
        }
        return count;
    } catch (...) { return 0; }
}

extern "C" int pxcv_refine(const double *obj, size_t n, const double *img, size_t m,
                           const double *k, size_t nk, const double *d, size_t nd,
                           double *pose, size_t size) noexcept {
    if (!matches(n,m) || nk != 9 || nd > 14 || size != 6) return 0;
    try {
        auto r = cv::Mat(3,1,CV_64F,pose);
        auto t = cv::Mat(3,1,CV_64F,pose+3);
        cv::solvePnPRefineLM(rows(obj,n,3),rows(img,m,2),rows(k,nk,3),
            nd ? rows(d,nd,1) : cv::Mat(),r,t);
        return 1;
    } catch (...) { return 0; }
}

extern "C" int pxcv_pinhole(const double *obj, size_t n, const double *img, size_t m,
                            uint32_t w, uint32_t h, int flags,
                            double *result, size_t size) noexcept {
    if (!matches(n,m) || size != 21 || !w || !h || w > 32768 || h > 32768) return 0;
    try {
        cv::Mat xyz,uv;
        rows(obj,n,3).reshape(3).convertTo(xyz,CV_32F);
        rows(img,m,2).reshape(2).convertTo(uv,CV_32F);
        std::vector<cv::Mat> rv,tv;
        auto k = cv::Mat(3,3,CV_64F,result);
        auto d = cv::Mat(5,1,CV_64F,result+9);
        result[20] = cv::calibrateCamera(std::vector<cv::Mat>{xyz},std::vector<cv::Mat>{uv},
            cv::Size(w,h),k,d,rv,tv,flags);
        if (rv.size() != 1 || tv.size() != 1 || d.total() != 5) return 0;
        for (int a=0; a<3; ++a) {
            result[14+a] = rv[0].at<double>(a);
            result[17+a] = tv[0].at<double>(a);
        }
        return 1;
    } catch (...) { return 0; }
}

extern "C" int pxcv_fisheye(const double *obj, size_t n, const double *img, size_t m,
                            const uint32_t *counts, size_t views,
                            uint32_t w, uint32_t h, int flags, int iters, double eps,
                            double *result, size_t size) noexcept {
    if (!matches(n,m) || !views || views > n/3 || size != 13 || !w || !h || w > 32768 || h > 32768) return 0;
    try {
        std::vector<cv::Mat> xyz,uv;
        size_t start = 0;
        for (size_t i=0; i<views; ++i) {
            const size_t pts = counts[i];
            if (!pts || pts > n/3-start) return 0;
            xyz.push_back(rows(obj+start*3,pts*3,3).reshape(3));
            uv.push_back(rows(img+start*2,pts*2,2).reshape(2));
            start += pts;
        }
        if (start != n/3) return 0;
        auto k = cv::Mat(3,3,CV_64F,result);
        auto d = cv::Mat(4,1,CV_64F,result+9);
        cv::fisheye::calibrate(xyz,uv,cv::Size(w,h),k,d,cv::noArray(),cv::noArray(),
            flags,cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS,iters,eps));
        return 1;
    } catch (...) { return 0; }
}

extern "C" int pxcv_ransac(const double *obj,size_t n,const double *img,size_t m,
                           const double *k,size_t nk,double tolerance,int iterations,double confidence,
                           double *pose,size_t count,uint8_t *mask,size_t nm) noexcept {
    if (!matches(n,m) || n < 12 || nk != 9 || count != 6 || nm != n/3 ||
        iterations <= 0 || iterations > 100000 || !(confidence>0 && confidence<1 && tolerance>0)) return 0;
    try {
        cv::Mat r,t,inliers;
        if (!cv::solvePnPRansac(rows(obj,n,3),rows(img,m,2),rows(k,nk,3),cv::Mat::zeros(5,1,CV_64F),
                r,t,false,iterations,float(tolerance),confidence,inliers,cv::SOLVEPNP_EPNP)) return 0;
        for (int i=0; i<3; ++i) { pose[i] = r.at<double>(i); pose[3+i] = t.at<double>(i); }
        if (inliers.type() != CV_32S || !inliers.isContinuous()) return 0;
        std::memset(mask,0,nm);
        for (size_t i=0;i<inliers.total();++i) {
            const auto index = inliers.ptr<int>()[i];
            if (index < 0 || size_t(index) >= nm) return 0;
            mask[index] = 1;
        }
        return 1;
    } catch (...) { return 0; }
}
