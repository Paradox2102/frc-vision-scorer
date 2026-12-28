// Optional native AprilTag 3 ABI. OpenCV-only hosts can still decode footage,
// solve calibration records and project them without a detector installed.
#include <opencv2/imgproc.hpp>
#include <dlfcn.h>
#include <cstring>
#include <cstdlib>
#include <memory>

namespace {
// Prefixes of the libapriltag.so.3 public C structures. The library allocates
// detector state. Never allocate a detector or detection by value here.
struct Detector {
    int nthreads;
    float quad_decimate, quad_sigma;
    bool refine_edges;
    double decode_sharpening;
};
struct Family;
struct Image { int width, height, stride; uint8_t *buf; };
struct Detection {
    Family *family;
    int id, hamming;
    float decision_margin;
    void *H;
    double center[2], corners[4][2];
};
struct Array { size_t el_sz; int size, alloc; char *data; };

void *tag_library() {
#ifdef __APPLE__
    // Finder starts the app with a filtered dynamic-loader environment.
    // Prefer the versioned Homebrew library, then the model environment's
    // native dylib. No Python interpreter is required to use either.
    const char *wheel = std::getenv("PARALLAX_APRILTAG_LIBRARY");
    for (const char *name : {"/opt/homebrew/lib/libapriltag.3.dylib",
                             "/opt/homebrew/lib/libapriltag.dylib",
                             wheel && *wheel == '/' ? wheel : "",
                             "libapriltag.3.dylib"}) {
        if (*name) {
            if (void *lib = dlopen(name, RTLD_NOW | RTLD_LOCAL)) return lib;
        }
    }
    return nullptr;
#else
    return dlopen("libapriltag.so.3", RTLD_NOW | RTLD_LOCAL);
#endif
}

struct Library {
    void *handle = tag_library();
    template<class T> T load(const char *name) {
        return handle ? reinterpret_cast<T>(dlsym(handle,name)) : nullptr;
    }
    using Create = Family *(*)();
    using Destroy = void (*)(Family *);
    Create create[2] = { load<Create>("tag36h11_create"), load<Create>("tag16h5_create") };
    Destroy destroy[2] = { load<Destroy>("tag36h11_destroy"), load<Destroy>("tag16h5_destroy") };
    Detector *(*open)() = load<decltype(open)>("apriltag_detector_create");
    void (*close)(Detector *) = load<decltype(close)>("apriltag_detector_destroy");
    void (*add)(Detector *,Family *,int) = load<decltype(add)>("apriltag_detector_add_family_bits");
    Array *(*detect)(Detector *,Image *) = load<decltype(detect)>("apriltag_detector_detect");
    void (*release)(Array *) = load<decltype(release)>("apriltag_detections_destroy");
    bool ready() const {
        return open && close && detect && add && release &&
               create[0] && create[1] && destroy[0] && destroy[1];
    }
};
const Library &library() {
    // Kept mapped until process exit, including during TLS teardown.
    static const Library api;
    return api;
}
struct Session {
    // Detector destruction clears state on the family before it can be freed.
    std::unique_ptr<Family,Library::Destroy> family;
    std::unique_ptr<Detector,decltype(Library::close)> detector;
    Session(const Library &api, int small) :
        family(api.create[small](),api.destroy[small]), detector(api.open(),api.close) {
        if (detector && family) {
            api.add(detector.get(),family.get(),2);
            detector->nthreads = 1;
            detector->quad_decimate = 1.0f;
            detector->quad_sigma = 0.0f;
            detector->refine_edges = true;
            // The original binding stores int(sharpening), including for 0.5.
            detector->decode_sharpening = 0;
        }
    }
};
}

extern "C" int pxcv_has_apriltag() noexcept { return library().ready(); }

extern "C" int pxcv_detect(const uint8_t *src, size_t n, uint32_t w, uint32_t h,
                           int small, double *out, size_t cap) noexcept {
    if (!w || !h || w > 32768 || h > 32768 || uint64_t(w)*h*3 != n ||
        (small != 0 && small != 1) || cap % 11) return -1;
    const auto &api = library();
    if (!api.ready()) return -2;
    try {
        thread_local std::unique_ptr<Session> sessions[2];
        auto &s = sessions[small];
        if (!s) s = std::make_unique<Session>(api,small);
        if (!s->family || !s->detector) return -1;
        cv::Mat gray;
        cv::cvtColor(cv::Mat(int(h),int(w),CV_8UC3,const_cast<uint8_t *>(src)),gray,cv::COLOR_BGR2GRAY);
        Image image{int(w),int(h),int(gray.step[0]),gray.data};
        std::unique_ptr<Array,decltype(api.release)> hits(api.detect(s->detector.get(),&image),api.release);
        if (!hits || hits->el_sz != sizeof(Detection *) || hits->size < 0 ||
            hits->size > hits->alloc || (hits->size && !hits->data)) return -1;
        if (size_t(hits->size) > cap/11) return hits->size;
        for (int i=0; i<hits->size; ++i, out+=11) {
            const Detection *d;
            std::memcpy(&d,hits->data+sizeof(d)*i,sizeof(d));
            if (!d) return -1;
            out[0] = d->id;
            out[1] = d->hamming;
            out[2] = d->decision_margin;
            std::memcpy(out+3,d->corners,8*sizeof(double));
        }
        return hits->size;
    } catch (...) { return -1; }
}
