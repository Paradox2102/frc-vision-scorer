// ORB, mutual nearest neighbours and robust homography estimation.
// All detector instances and index buffers are local to a call.
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <cstring>
#include <vector>

extern "C" int pxcv_orb(const uint8_t *gray, size_t n, uint32_t w, uint32_t h,
                        const uint8_t *mask, size_t m, uint32_t limit, float *points,
                        size_t np, uint8_t *desc, size_t nd) noexcept {
    try {
        if (!w || !h || w > 32768 || h > 32768 || !limit || limit > 65536 ||
            n != size_t(w)*h || (m && m != n)) return -1;
        cv::Mat image(h,w,CV_8U,const_cast<uint8_t *>(gray)), valid, descriptors;
        if (m) valid = cv::Mat(h,w,CV_8U,const_cast<uint8_t *>(mask));
        std::vector<cv::KeyPoint> kp;
        cv::ORB::create(int(limit))->detectAndCompute(image,valid,kp,descriptors);
        if (kp.empty()) return 0;
        if (kp.size() > np/2 || kp.size() > nd/32 || descriptors.cols != 32 ||
            descriptors.rows != int(kp.size()) || descriptors.type() != CV_8U) return -1;
        for (size_t i=0;i<kp.size();++i) {
            points[2*i]=kp[i].pt.x;
            points[2*i+1]=kp[i].pt.y;
            std::memcpy(desc+32*i,descriptors.ptr(int(i)),32);
        }
        return int(kp.size());
    } catch (...) { return -1; }
}

extern "C" int pxcv_hamming(const uint8_t *a, size_t n, const uint8_t *b,
                            size_t m, int32_t *pairs, size_t cap) noexcept {
    try {
        if (!n || !m || n%32 || m%32 || n/32 > INT_MAX || m/32 > INT_MAX) return -1;
        cv::Mat src(int(n/32),32,CV_8U,const_cast<uint8_t *>(a));
        cv::Mat dst(int(m/32),32,CV_8U,const_cast<uint8_t *>(b));
        std::vector<cv::DMatch> matches;
        cv::BFMatcher(cv::NORM_HAMMING,true).match(src,dst,matches);
        if (matches.size() > cap/2) return -1;
        for (size_t i=0;i<matches.size();++i) {
            pairs[2*i]=matches[i].queryIdx;
            pairs[2*i+1]=matches[i].trainIdx;
        }
        return int(matches.size());
    } catch (...) { return -1; }
}

extern "C" int pxcv_homography_ransac(const float *src, size_t n, const float *dst, size_t m,
                                      double limit, double *h, size_t nh, uint8_t *valid, size_t nv) noexcept {
    try {
        if (m!=n || n<8 || n%2 || n>INT_MAX || nh!=9 || nv!=n/2 || !(limit>0.0)) return 0;
        cv::Mat a(int(n/2),1,CV_32FC2,const_cast<float *>(src));
        cv::Mat b(int(m/2),1,CV_32FC2,const_cast<float *>(dst)), mask;
        const auto H = cv::findHomography(a,b,cv::RANSAC,limit,mask);
        if (H.empty() || mask.total()!=nv || H.total()!=9 || !cv::checkRange(H)) return 0;
        std::memcpy(h,H.ptr(),sizeof(double)*9);
        std::memcpy(valid,mask.ptr(),nv);
        return 1;
    } catch (...) { return 0; }
}
