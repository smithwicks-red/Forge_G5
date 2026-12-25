// See forge/g5_gpu.h. The split keeps one round trip per layer: the card takes
// hidden units [0, f) of the feed-forward block, does gate, up, SiLU and down for
// them and returns a partial result; the CPU does units [f, F) meanwhile.
#include "forge/g5_gpu.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "forge/operators.h"

#define G5GL_LOG stderr
#include "../../../g5/gpu/g5gl.h"
#include "../../../g5/gpu/q8_glsl.h"

namespace forge {
namespace g5gpu {
namespace {

struct Ffn {
    std::weak_ptr<Tensor> owner;  // the gate weight; another model may reuse its address
    size_t bytes = 0;             // card memory
    int D = 0, F = 0, f = 0;
    Q8Mat gate, up, down;
    TensorPtr cpu_gate, cpu_up, cpu_down;  // units [f, F)
};
struct Head {
    std::weak_ptr<Tensor> owner;
    size_t bytes = 0;
    int N = 0, K = 0, n = 0;  // the card has rows [0, n)
    std::vector<Q8Mat> part;
    TensorPtr cpu;
    Tex y;
};

struct Stats {
    double submit = 0, cpu = 0, wait = 0;
    long calls = 0;
};

std::mutex g_mu;  // the GL context and all state below
int g_state = 0;  // 0 not tried, 1 on, -1 off for good
size_t g_budget = 0, g_used = 0;
int g_share = -1, g_head_share = -1;  // percent, -1 = not measured yet
std::map<const void*, std::unique_ptr<Ffn>> g_ffn;
std::map<const void*, std::unique_ptr<Head>> g_head;
std::map<int, Tex> g_col;  // scratch RGBA32F columns: key = role * 65536 + texels
GLuint g_swiglu;
Stats g_sf, g_sh;
// Largest difference from the CPU, in units of the output's rms.
#ifdef _ARCH_PPC
constexpr double kMaxRms = 0.05, kMaxOne = 0.5;
#else  // PC test builds: Forge's AVX2 Q8_0 kernel saturates and is itself up to 30% off
constexpr double kMaxRms = 0.5, kMaxOne = 10;
#endif

size_t row_bytes(int K) { return static_cast<size_t>(K / 32) * Q8_BLOCK; }
const unsigned char* bytes(const TensorPtr& t) { return static_cast<const unsigned char*>(t->data()); }

int env_pct(const char* name) {
    const char* e = std::getenv(name);
    if (!e || !*e || !std::strcmp(e, "auto")) return -1;
    return std::max(0, std::min(100, std::atoi(e)));
}

void report() {
    for (int i = 0; i < 2; i++) {
        const Stats& s = i ? g_sh : g_sf;
        if (s.calls)
            fprintf(stderr, "[g5gpu] %s: %ld calls, per call: submit %.2f ms, cpu share %.2f ms, wait+read %.2f ms\n",
                    i ? "head" : "ffn", s.calls, 1e3 * s.submit / s.calls, 1e3 * s.cpu / s.calls, 1e3 * s.wait / s.calls);
    }
}

// Card memory in MB, 0 if unknown.
int card_mb() {
#ifdef __APPLE__
    CGLRendererInfoObj ri;
    GLint n = 0, best = 0;
    if (CGLQueryRendererInfo(0xffffffff, &ri, &n)) return 0;
    for (int i = 0; i < n; i++) {
        GLint acc = 0, mem = 0;
        CGLDescribeRenderer(ri, i, kCGLRPAccelerated, &acc);
        CGLDescribeRenderer(ri, i, kCGLRPVideoMemory, &mem);
        if (acc) best = std::max(best, static_cast<GLint>(static_cast<unsigned>(mem) >> 20));
    }
    CGLDestroyRendererInfo(ri);
    return best;
#else
    return 512;  // pretend to be a Quadro FX 4500
#endif
}

void turn_off(const char* why);

bool on() {
    if (g_state) {
        if (g_state > 0 && !gl_here()) turn_off("the OpenGL context cannot move to this thread");
        g_gl_bad = 0;
        return g_state > 0;
    }
    g_state = -1;
    const char* e = std::getenv("FORGE_GPU");
    if (!e || std::strcmp(e, "1")) return false;
    const char* err = gl_try_open();
    if (err) {
        fprintf(stderr, "[g5gpu] off: %s\n", err);
        return false;
    }
    g_quiet = 1;
    gl_setup();
    const char* ext = reinterpret_cast<const char*>(glGetString(GL_EXTENSIONS));
    const bool fl = ext && (std::strstr(ext, "GL_ARB_texture_float") || std::strstr(ext, "GL_ATI_texture_float") ||
                            std::strstr(ext, "GL_APPLE_float_pixels"));
    if (!fl || !std::strstr(ext, "GL_EXT_framebuffer_object") || !std::strstr(ext, "GL_ARB_texture_rectangle")) {
        fprintf(stderr, "[g5gpu] off: %s lacks float textures or framebuffer objects\n", glGetString(GL_RENDERER));
        return false;
    }
    g_swiglu = program("swiglu", q8_swiglu_fs);
    if (!g_swiglu) return false;
    glUseProgram(g_swiglu);
    glUniform1i(U(g_swiglu, "G"), 0);
    glUniform1i(U(g_swiglu, "V"), 1);
    const char* mb = std::getenv("FORGE_GPU_MB");
    const int m = mb && *mb ? std::atoi(mb) : card_mb() - 96;  // leave room for the desktop
    if (m <= 0) {
        fprintf(stderr, "[g5gpu] off: no card memory to use\n");
        return false;
    }
    g_budget = static_cast<size_t>(m) << 20;
    g_share = env_pct("FORGE_GPU_SHARE");
    g_head_share = env_pct("FORGE_GPU_HEAD");
    if (std::getenv("FORGE_GPU_LOG")) std::atexit(report);
    fprintf(stderr, "[g5gpu] %s, using up to %d MB\n", glGetString(GL_RENDERER), m);
    g_state = 1;
    return true;
}

Tex& column(int role, int texels) {
    Tex& t = g_col[role * 65536 + texels];
    if (!t.id) t = tex_new(1, texels, GL_RGBA32F_ARB, GL_FLOAT, nullptr);
    return t;
}

// Q8_0 columns [c0, K) of rows [r0, N) as a CPU tensor.
TensorPtr rest_of(const TensorPtr& w, int r0, int c0) {
    const int N = static_cast<int>(w->shape()[0]), K = static_cast<int>(w->shape()[1]);
    if (r0 == N || c0 == K) return nullptr;
    if (c0 == 0)  // whole rows: no copy
        return std::make_shared<Tensor>(Tensor::from_buffer(static_cast<unsigned char*>(w->data()) + r0 * row_bytes(K),
                                                            DataType::Q8_0, {N - r0, K}));
    auto t = std::make_shared<Tensor>(DataType::Q8_0, std::vector<int64_t>{N - r0, K - c0}, DeviceType::CPU);
    const size_t rb = row_bytes(K), nb = row_bytes(K - c0);
    for (int r = r0; r < N; r++)
        std::memcpy(static_cast<unsigned char*>(t->data()) + (r - r0) * nb, bytes(w) + r * rb + row_bytes(c0), nb);
    return t;
}

bool q8_matrix(const TensorPtr& w) {
    return w && w->device() == DeviceType::CPU && w->dtype() == DataType::Q8_0 && w->ndim() == 2;
}

bool fp32_row(const TensorPtr& x, int n) {
    return x && x->device() == DeviceType::CPU && x->dtype() == DataType::FP32 && x->numel() == n;
}

void drop(Ffn& l) {
    q8_free(&l.gate);
    q8_free(&l.up);
    q8_free(&l.down);
}

std::unique_ptr<Ffn> make_ffn(const TensorPtr& gate, const TensorPtr& up, const TensorPtr& down, int f) {
    std::unique_ptr<Ffn> l(new Ffn);
    l->F = static_cast<int>(gate->shape()[0]);
    l->D = static_cast<int>(gate->shape()[1]);
    l->f = f;
    std::memset(&l->gate, 0, sizeof(Q8Mat));
    l->up = l->down = l->gate;
    if (f && !(q8_new(&l->gate, f, l->D, bytes(gate), row_bytes(l->D)) &&
               q8_new(&l->up, f, l->D, bytes(up), row_bytes(l->D)) &&
               q8_new(&l->down, l->D, f, bytes(down), row_bytes(l->F)))) {
        drop(*l);
        return nullptr;
    }
    l->cpu_gate = rest_of(gate, f, 0);
    l->cpu_up = rest_of(up, f, 0);
    l->cpu_down = rest_of(down, 0, f);
    return l;
}
size_t ffn_bytes(int D, int f) { return f ? 2 * q8_size(f, D) + q8_size(D, f) : 0; }

TensorPtr run_ffn(Ffn& l, const TensorPtr& x, Stats& st) {
    const double t0 = now_s();
    Tex* y = nullptr;
    if (l.f) {
        Tex &tx = column(0, l.D / 4), &tg = column(1, l.f / 4), &tu = column(2, l.f / 4), &th = column(3, l.f / 4);
        y = &column(4, l.D / 4);
        tex_put(&tx, GL_FLOAT, x->data());
        q8_mul(&l.gate, &tx, &tg, 0);
        q8_mul(&l.up, &tx, &tu, 0);
        glUseProgram(g_swiglu);
        target(&th);
        bind(0, &tg);
        bind(1, &tu);
        quad(0, 0, 1, l.f / 4, 0, 0);
        q8_look();
        q8_mul(&l.down, &th, y, 0);
        glFlush();
    }
    const double t1 = now_s();
    TensorPtr out;
    if (l.f < l.F)
        out = ops::matmul_transB(ops::silu_multiply(ops::matmul_transB(x, l.cpu_gate), ops::matmul_transB(x, l.cpu_up)),
                                 l.cpu_down);
    else
        out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, l.D}, DeviceType::CPU);
    const double t2 = now_s();
    if (y) {
        static std::vector<float> buf;
        buf.resize(l.D);
        buf[0] = std::numeric_limits<float>::quiet_NaN();  // still there afterwards = nothing was read
        readback(y, 0, 0, 1, l.D / 4, GL_FLOAT, buf.data());
        gl_check("ffn");
        if (g_gl_bad || std::isnan(buf[0])) return nullptr;
        float* o = static_cast<float*>(out->data());
        if (l.f < l.F)
            for (int i = 0; i < l.D; i++) o[i] += buf[i];
        else
            std::memcpy(o, buf.data(), l.D * sizeof(float));
    }
    st.submit += t1 - t0;
    st.cpu += t2 - t1;
    st.wait += now_s() - t2;
    st.calls++;
    return out;
}

constexpr int kSlice = 4 * Q8_MAXTEX;  // head rows per texture

std::unique_ptr<Head> make_head(const TensorPtr& w, int n) {
    std::unique_ptr<Head> h(new Head);
    h->N = static_cast<int>(w->shape()[0]);
    h->K = static_cast<int>(w->shape()[1]);
    h->n = n;
    h->y.id = 0;
    for (int r = 0; r < n; r += kSlice) {
        Q8Mat m;
        if (!q8_new(&m, std::min(kSlice, n - r), h->K, bytes(w) + r * row_bytes(h->K), row_bytes(h->K))) {
            for (auto& p : h->part) q8_free(&p);
            return nullptr;
        }
        h->part.push_back(m);
    }
    if (n) h->y = tex_new(static_cast<int>(h->part.size()), std::min(n, kSlice) / 4, GL_RGBA32F_ARB, GL_FLOAT, nullptr);
    h->cpu = rest_of(w, n, 0);
    return h;
}
void drop(Head& h) {
    for (auto& p : h.part) q8_free(&p);
    if (h.y.id) tex_free(&h.y);
}
size_t head_bytes(int K, int n) { return n ? q8_size(n, K) + static_cast<size_t>(n) * 4 : 0; }

TensorPtr run_head(Head& h, const TensorPtr& x, Stats& st) {
    const double t0 = now_s();
    if (h.n) {
        Tex& tx = column(0, h.K / 4);
        tex_put(&tx, GL_FLOAT, x->data());
        for (size_t i = 0; i < h.part.size(); i++) q8_mul(&h.part[i], &tx, &h.y, static_cast<int>(i));
        glFlush();
    }
    const double t1 = now_s();
    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, h.N}, DeviceType::CPU);
    float* o = static_cast<float*>(out->data());
    if (h.n < h.N) {
        auto c = ops::matmul_transB(x, h.cpu);
        std::memcpy(o + h.n, c->data(), (h.N - h.n) * sizeof(float));
    }
    const double t2 = now_s();
    if (h.n) {
        static std::vector<float> buf;
        const int cols = h.y.w, rows = h.y.h;
        buf.resize(static_cast<size_t>(cols) * rows * 4);
        buf[0] = std::numeric_limits<float>::quiet_NaN();
        readback(&h.y, 0, 0, cols, rows, GL_FLOAT, buf.data());
        gl_check("head");
        if (g_gl_bad || std::isnan(buf[0])) return nullptr;
        for (int s = 0; s < cols; s++) {
            float* d = o + static_cast<size_t>(s) * kSlice;
            const int m = h.part[s].R / 4;
            for (int r = 0; r < m; r++) std::memcpy(d + 4 * r, &buf[(static_cast<size_t>(r) * cols + s) * 4], 16);
        }
    }
    st.submit += t1 - t0;
    st.cpu += t2 - t1;
    st.wait += now_s() - t2;
    st.calls++;
    return out;
}

// Values the CPU path's 8-bit rounding leaves alone, so both sides see the same input.
TensorPtr test_input(int D) {
    auto x = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, D}, DeviceType::CPU);
    float* p = static_cast<float*>(x->data());
    for (int i = 0; i < D; i++) p[i] = i % 32 ? std::floor(rndf() * 127) / 128 : 127.0f / 128;
    return x;
}

// Does the card compute the same thing as the CPU? A driver may compile a shader
// wrongly or run out of memory without saying so.
bool agree(const char* what, const TensorPtr& got, const TensorPtr& want) {
    if (!got) return false;
    const int64_t n = want->numel();
    const float *a = static_cast<const float*>(got->data()), *b = static_cast<const float*>(want->data());
    double e = 0, m = 0, r = 0;
    for (int64_t i = 0; i < n; i++) {
        const double d = std::fabs(static_cast<double>(a[i]) - b[i]);
        e += d * d;
        m = d <= m ? m : d;
        r += static_cast<double>(b[i]) * b[i];
    }
    r = std::sqrt(r / n) + 1e-30;
    e = std::sqrt(e / n) / r;
    m /= r;
    if (std::getenv("FORGE_GPU_LOG")) fprintf(stderr, "[g5gpu] check %s: rms %.4f max %.4f\n", what, e, m);
    return e < kMaxRms && m < kMaxOne;  // false for NaN
}

template <class T>
void drop_all(std::map<const void*, std::unique_ptr<T>>& m, bool only_dead) {
    for (auto i = m.begin(); i != m.end();) {
        if (only_dead && !i->second->owner.expired()) { ++i; continue; }
        g_used -= i->second->bytes;
        drop(*i->second);
        i = m.erase(i);
    }
}
void turn_off(const char* why) {
    fprintf(stderr, "[g5gpu] off: %s, using the CPU alone\n", why);
    drop_all(g_ffn, false);
    drop_all(g_head, false);
    g_state = -1;
}
// The entry for w, if it still belongs to this weight.
template <class T>
T* find(std::map<const void*, std::unique_ptr<T>>& m, const TensorPtr& w) {
    auto i = m.find(w->data());
    if (i == m.end()) return nullptr;
    if (i->second->owner.lock() == w) return i->second.get();
    g_used -= i->second->bytes;
    drop(*i->second);
    m.erase(i);
    return nullptr;
}
bool fits(size_t n) {
    if (g_used + n <= g_budget) return true;
    drop_all(g_head, true);  // memory of an unloaded model
    drop_all(g_ffn, true);
    return g_used + n <= g_budget;
}

template <class T, class Run>
double best_ms(T& unit, const TensorPtr& x, Run run) {
    Stats s;
    double best = 1e9;
    if (!run(unit, x, s)) return -1;  // shader compile, texture upload
    for (int i = 0; i < 7; i++) {
        const double t = now_s();
        if (!run(unit, x, s)) return -1;
        best = std::min(best, 1e3 * (now_s() - t));
    }
    return best;
}

// The nearest multiple of 128 units that fits the textures.
int ffn_units(int F, int pct) {
    int f = std::min(F, static_cast<int>(static_cast<long>(F) * pct / 100 + 64) / 128 * 128);
    while (f > 0 && !(q8_shape_ok(F, f) && q8_shape_ok(f, 64))) f -= 128;
    return f;
}
int head_rows(int N, int pct) { return static_cast<int>(static_cast<long long>(N) * pct / 100) / 4 * 4; }

// Time the work at each share. 0 (CPU alone) has to be beaten by 3%, so a card
// that does not help is left out.
template <class Make, class Run>
int tune(const char* what, const TensorPtr& x, Make make, Run run) {
    int best = 0;
    double best_t = 0;
    fprintf(stderr, "[g5gpu] %s, ms by card share:", what);
    for (int pct : {0, 25, 40, 55, 70, 85, 100}) {
        g_gl_bad = 0;
        auto u = make(pct);
        if (!u) continue;
        const double t = best_ms(*u, x, run);
        if (t < 0) { drop(*u); fprintf(stderr, "  %d%% failed", pct); continue; }
        fprintf(stderr, "  %d%% %.2f", pct, t);
        if (pct == 0) best_t = t * 0.97;
        else if (t < best_t) { best_t = t; best = pct; }
        drop(*u);
    }
    fprintf(stderr, "  -> %d%%\n", best);
    return best;
}

// Room for one more layer? If the driver fails on it, keep what is placed and
// stop there. If its numbers are wrong, use none of them.
template <class T, class Run>
bool accept(const char* what, std::unique_ptr<T>& u, const TensorPtr& t, const TensorPtr& want, Run run) {
    TensorPtr got;
    if (u) {
        Stats s;
        q8_watch = 1;
        got = run(*u, t, s);
        q8_watch = 0;
    }
    if (!got) {
        if (u) drop(*u);
        fprintf(stderr, "[g5gpu] %s: %s, placing no more\n", what, g_gl_bad ? "OpenGL error" : "could not be placed");
        g_budget = g_used;
        g_gl_bad = 0;
        while (glGetError() != GL_NO_ERROR) {}
        return false;
    }
    static bool told;
    if (q8_soft && !told) {
        told = true;
        fprintf(stderr, "[g5gpu] warning: the driver runs a shader in software\n");
    }
    if (agree(what, got, want)) return true;
    drop(*u);
    turn_off("the card's numbers are wrong");
    return false;
}

Head* place_head(const TensorPtr& w) {
    if (!q8_matrix(w) || !on()) return nullptr;
    if (Head* h = find(g_head, w)) return h;
    const int N = static_cast<int>(w->shape()[0]), K = static_cast<int>(w->shape()[1]);
    if (!q8_shape_ok(4, K)) return nullptr;
    if (g_head_share < 0)
        g_head_share = tune("output layer", test_input(K), [&](int p) {
            const int n = head_rows(N, p);
            return fits(head_bytes(K, n)) ? make_head(w, n) : nullptr;
        }, run_head);
    const int n = head_rows(N, g_head_share);
    if (!n || !fits(head_bytes(K, n))) return nullptr;
    g_gl_bad = 0;
    auto u = make_head(w, n);
    const TensorPtr t = test_input(K);
    if (!accept("output layer", u, t, ops::matmul_transB(t, w), run_head)) return nullptr;
    u->owner = w;
    g_used += u->bytes = head_bytes(K, n);
    fprintf(stderr, "[g5gpu] output layer: %d of %d rows on the card, %d MB used\n", n, N, static_cast<int>(g_used >> 20));
    return (g_head[w->data()] = std::move(u)).get();
}

Ffn* place_ffn(const TensorPtr& gate, const TensorPtr& up, const TensorPtr& down) {
    if (!q8_matrix(gate) || !q8_matrix(up) || !q8_matrix(down) || !on()) return nullptr;
    if (Ffn* l = find(g_ffn, gate)) return l;
    const int F = static_cast<int>(gate->shape()[0]), D = static_cast<int>(gate->shape()[1]);
    if (!q8_shape_ok(D, D) || F % 128 || up->shape() != gate->shape() || down->shape()[0] != D || down->shape()[1] != F)
        return nullptr;
    if (g_share < 0)
        g_share = tune("feed-forward layer", test_input(D), [&](int p) {
            const int f = ffn_units(F, p);
            return fits(ffn_bytes(D, f)) ? make_ffn(gate, up, down, f) : nullptr;
        }, run_ffn);
    const int f = ffn_units(F, g_share);
    if (!f || !fits(ffn_bytes(D, f))) return nullptr;
    g_gl_bad = 0;
    auto u = make_ffn(gate, up, down, f);
    const TensorPtr t = test_input(D);
    if (!accept("feed-forward layer", u, t,
                ops::matmul_transB(ops::silu_multiply(ops::matmul_transB(t, gate), ops::matmul_transB(t, up)), down),
                run_ffn))
        return nullptr;
    u->owner = gate;
    g_used += u->bytes = ffn_bytes(D, f);
    Ffn* l = (g_ffn[gate->data()] = std::move(u)).get();
    fprintf(stderr, "[g5gpu] feed-forward layer %d: %d of %d units on the card, %d MB used\n",
            static_cast<int>(g_ffn.size()), f, F, static_cast<int>(g_used >> 20));
    return l;
}

}  // namespace

void prepare_head(const TensorPtr& w) {
    std::lock_guard<std::mutex> lk(g_mu);
    place_head(w);
}
void prepare_ffn(const TensorPtr& gate, const TensorPtr& up, const TensorPtr& down) {
    std::lock_guard<std::mutex> lk(g_mu);
    place_ffn(gate, up, down);
}

TensorPtr head(const TensorPtr& x, const TensorPtr& w) {
    std::lock_guard<std::mutex> lk(g_mu);
    Head* h = place_head(w);
    if (!h || !fp32_row(x, h->K)) return nullptr;
    TensorPtr y = run_head(*h, x, g_sh);
    if (!y) turn_off("the card stopped answering");
    return y;
}

TensorPtr ffn(const TensorPtr& x, const TensorPtr& gate, const TensorPtr& up, const TensorPtr& down) {
    std::lock_guard<std::mutex> lk(g_mu);
    Ffn* l = place_ffn(gate, up, down);
    if (!l || !fp32_row(x, l->D)) return nullptr;
    TensorPtr y = run_ffn(*l, x, g_sf);
    if (!y) turn_off("the card stopped answering");
    return y;
}

}  // namespace g5gpu
}  // namespace forge
