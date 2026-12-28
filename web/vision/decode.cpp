// Native demux/codec/scale ABI. In particular, OpenCV 4.6's VideoCapture
// converts BT.709 as BT.601, shifting model input pixels. Preserve the video's
// declared colour matrix and range during the one YUV -> BGR conversion.
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/display.h>
#include <libswscale/swscale.h>
}
#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <sys/stat.h>

namespace {
int matrix(AVColorSpace space) {
    switch (space) {
        case AVCOL_SPC_BT709: return SWS_CS_ITU709;
        case AVCOL_SPC_FCC: return SWS_CS_FCC;
        case AVCOL_SPC_SMPTE240M: return SWS_CS_SMPTE240M;
        case AVCOL_SPC_BT2020_NCL:
        case AVCOL_SPC_BT2020_CL: return SWS_CS_BT2020;
        default: return SWS_CS_DEFAULT;
    }
}

struct Decoder {
    AVFormatContext *format = nullptr;
    AVCodecContext *codec = nullptr;
    AVPacket *packet = nullptr;
    AVFrame *frame = nullptr;
    SwsContext *scale = nullptr;
    AVStream *stream = nullptr;
    AVRational rate{};
    int index = -1, rotation = 0;
    bool drained = false, ready = false;
    int64_t first = 0, skip_before = AV_NOPTS_VALUE;
    ~Decoder() {
        sws_freeContext(scale);
        av_packet_free(&packet);
        av_frame_free(&frame);
        avcodec_free_context(&codec);
        avformat_close_input(&format);
    }

    bool open(const std::string &path,double *info) {
        AVDictionary *opts = nullptr;
        if (av_dict_set(&opts,"protocol_whitelist","file",0) < 0) return false;
        const int opened = avformat_open_input(&format,path.c_str(),nullptr,&opts);
        av_dict_free(&opts);
        if (opened < 0 || avformat_find_stream_info(format,nullptr) < 0) return false;
        const AVCodec *decoder = nullptr;
        index = av_find_best_stream(format,AVMEDIA_TYPE_VIDEO,-1,-1,&decoder,0);
        if (index < 0 || !decoder) return false;
        stream = format->streams[index];
        codec = avcodec_alloc_context3(decoder);
        if (!codec || avcodec_parameters_to_context(codec,stream->codecpar) < 0) return false;
        codec->thread_count = 4;
        if (avcodec_open2(codec,decoder,nullptr) < 0 ||
            !(packet = av_packet_alloc()) || !(frame = av_frame_alloc())) return false;
        if (codec->width <= 0 || codec->height <= 0 || codec->width > 32768 || codec->height > 32768 ||
            int64_t(codec->width)*codec->height*3 > (512LL<<20)) return false;
        first = stream->start_time == AV_NOPTS_VALUE ? 0 : stream->start_time;
        rate = stream->avg_frame_rate;
        if (rate.num <= 0 || rate.den <= 0) rate = av_guess_frame_rate(format,stream,nullptr);
        if (rate.num <= 0 || rate.den <= 0) rate = AVRational{0,1};
#if LIBAVFORMAT_VERSION_MAJOR < 61
        size_t size = 0;
        const uint8_t *data = av_stream_get_side_data(stream,AV_PKT_DATA_DISPLAYMATRIX,&size);
#else
        const auto *sd = av_packet_side_data_get(stream->codecpar->coded_side_data,
                                                  stream->codecpar->nb_coded_side_data,AV_PKT_DATA_DISPLAYMATRIX);
        const uint8_t *data = sd ? sd->data : nullptr;
        const size_t size = sd ? sd->size : 0;
#endif
        if (data && size >= 9*sizeof(int32_t)) {
            const auto angle = -av_display_rotation_get(reinterpret_cast<const int32_t *>(data));
            if (std::isfinite(angle)) rotation = (int(std::lround(angle/90))+4)%4;
        }
        info[0] = rotation%2 ? codec->height : codec->width;
        info[1] = rotation%2 ? codec->width : codec->height;
        info[2] = av_q2d(rate);
        info[3] = double(stream->nb_frames);
        // A stream-copy trim keeps keyframe pre-roll in the sample table.
        // The MP4 edit list hides these packets from the decoder. Schedule
        // only the presentation interval, using the video stream's own clock.
        if (stream->duration > 0 && rate.num > 0) {
            const int64_t visible = av_rescale_q(stream->duration, stream->time_base,
                                                av_inv_q(rate));
            if (visible > 0 && (info[3] <= 0 || info[3] > visible + 1))
                info[3] = double(visible);
        }
        if (info[3] <= 0 && format->duration > 0)
            info[3] = std::round(format->duration*info[2]/AV_TIME_BASE);
        return true;
    }

    bool seek(double pos,bool millis) {
        if (!(pos >= 0 && pos < 1e15) || (!millis && !rate.num)) return false;
        const double seconds = millis ? pos/1000.0 : pos/av_q2d(rate);
        const double ticks = seconds/av_q2d(stream->time_base);
        if (!(ticks >= 0 && ticks < 4e18) || std::abs(double(first)) > 4e18) return false;
        const int64_t ts = first+std::llround(ticks);
        if (av_seek_frame(format,index,ts,AVSEEK_FLAG_BACKWARD) < 0) return false;
        avcodec_flush_buffers(codec);
        av_packet_unref(packet);
        av_frame_unref(frame);
        ready = drained = false;
        // Decoder starts at the preceding keyframe. The next grab walks forward
        // to the target presentation timestamp in stream time-base units.
        const double delta = rate.num ? 0.5/av_q2d(rate)/av_q2d(stream->time_base) : 0.0;
        skip_before = ts-int64_t(std::min(1e12,delta));
        return true;
    }

    int grab() {
        ready = false;
        for (;;) {
            const auto rc = avcodec_receive_frame(codec,frame);
            if (!rc) {
                const auto pts = frame->best_effort_timestamp;
                if (skip_before != AV_NOPTS_VALUE && pts != AV_NOPTS_VALUE && pts < skip_before) continue;
                skip_before = AV_NOPTS_VALUE;
                ready = true;
                return 1;
            }
            if (rc == AVERROR_EOF) return 0;
            if (rc != AVERROR(EAGAIN) || drained) return -1;
            for (;;) {
                const auto read = av_read_frame(format,packet);
                if (read == AVERROR_EOF) {
                    drained = true;
                    if (avcodec_send_packet(codec,nullptr) < 0) return -1;
                    break;
                }
                if (read < 0) return -1;
                const bool video = packet->stream_index == index;
                const auto send = video ? avcodec_send_packet(codec,packet) : 0;
                av_packet_unref(packet);
                if (send < 0 && send != AVERROR_INVALIDDATA) return -1;
                if (video && send == 0) break;
            }
        }
    }

    bool retrieve(int width,int height,uint8_t *dst) {
        const int w = rotation%2 ? height : width;
        const int h = rotation%2 ? width : height;
        if (!ready || frame->width != w || frame->height != h) return false;
        const auto pix = static_cast<AVPixelFormat>(frame->format);
        scale = sws_getCachedContext(scale,w,h,pix,w,h,AV_PIX_FMT_BGR24,SWS_BICUBIC,nullptr,nullptr,nullptr);
        if (!scale) return false;
        const auto space = frame->colorspace == AVCOL_SPC_UNSPECIFIED ? codec->colorspace : frame->colorspace;
        const auto range = frame->color_range == AVCOL_RANGE_UNSPECIFIED ? codec->color_range : frame->color_range;
        const int *coeff = sws_getCoefficients(matrix(space));
        const int full = range == AVCOL_RANGE_JPEG || pix == AV_PIX_FMT_YUVJ420P ||
                         pix == AV_PIX_FMT_YUVJ422P || pix == AV_PIX_FMT_YUVJ444P;
        sws_setColorspaceDetails(scale,coeff,full,coeff,1,0,1<<16,1<<16);
        // Scale writes into aligned, padded memory for odd strides. Copy only
        // the visible row bytes to the caller's tightly packed buffer.
        const int stride = ((w*3+63)/64)*64;
        pixels.resize(size_t(stride)*h+AV_INPUT_BUFFER_PADDING_SIZE);
        uint8_t *planes[] = {pixels.data(),nullptr,nullptr,nullptr};
        const int lines[] = {stride,0,0,0};
        if (sws_scale(scale,frame->data,frame->linesize,0,h,planes,lines) != h) return false;
        cv::Mat src(h,w,CV_8UC3,pixels.data(),stride), out(height,width,CV_8UC3,dst);
        if (!rotation) src.copyTo(out);
        else cv::rotate(src,out,rotation == 1 ? cv::ROTATE_90_CLOCKWISE :
                         rotation == 2 ? cv::ROTATE_180 : cv::ROTATE_90_COUNTERCLOCKWISE);
        return out.data == dst;
    }
    std::vector<uint8_t> pixels;
};
}

extern "C" Decoder *pxcv_open(const char *name,size_t length,double *props,size_t n) noexcept {
    if (!length || n != 4 || std::memchr(name,0,length)) return nullptr;
    try {
        std::string path(name,length);
        struct stat st{};
        if (stat(path.c_str(),&st) || !S_ISREG(st.st_mode)) return nullptr;
        auto decoder = std::make_unique<Decoder>();
        if (!decoder->open(path,props)) return nullptr;
        return decoder.release();
    } catch (...) { return nullptr; }
}
extern "C" void pxcv_close(Decoder *cap) noexcept { delete cap; }
extern "C" int pxcv_seek(Decoder *cap,double pos,int millis) noexcept {
    try { return cap->seek(pos,millis != 0); } catch (...) { return 0; }
}
extern "C" int pxcv_grab(Decoder *cap) noexcept {
    try { return cap->grab(); } catch (...) { return -1; }
}
extern "C" int pxcv_retrieve(Decoder *cap,uint32_t w,uint32_t h,uint8_t *dst,size_t n) noexcept {
    if (!w || !h || w > 32768 || h > 32768 || uint64_t(w)*h*3 != n) return 0;
    try { return cap->retrieve(w,h,dst); } catch (...) { return 0; }
}
