/* gpu_probe.c - can the G5's graphics card help the CPU run neural nets?
 *
 * Reports what the driver exposes, checks each GPU kernel against a CPU
 * reference, then measures it. Kernels:
 *   Q8 matvec  - Q8_0 weights in RGBA8 textures, fp16 block scales, fp32 vector
 *   FFN        - Qwen2.5-0.5B sized gate/up/SiLU/down block, one round trip
 *   conv 3x3   - 64->64 channels, fp16 activations, weights as uniforms
 * It also measures what the GPU costs the CPU when both run at once.
 *
 * Leopard: gcc -O2 -arch ppc64 gpu_probe.c -o gpu_probe -framework OpenGL
 * Linux:   gcc -O2 gpu_probe.c -o gpu_probe -lEGL -lGL -lm -lpthread
 * ./gpu_probe [quick]   quick = correctness only, small speed loops */
#include "g5gl.h"
#include <pthread.h>

static int quick, fails;

/* ---------- Q8 matvec ----------
 * W texel (c, j) = weights of rows 4j..4j+3 at column c, stored as q+128.
 * One fragment = 4 rows x 32*NB columns; a second pass sums the pieces. */
#define NB 2
static char *mv_src(void) {
    Str b = { 0 };
    int k, t;
    sp(&b, "#extension GL_ARB_texture_rectangle : enable\n"
           "uniform sampler2DRect W,S,X;uniform vec2 band;\n"
           "void main(){vec2 p=floor(gl_TexCoord[0].xy);float c=p.x*%d.0;float r=p.y+0.5;\n"
           "vec4 o=vec4(0.0);vec4 a,x;float s;\n", 32 * NB);
    /* band.x: first column of this W tile, so W column = c - band.x */
    sp(&b, "float wc=c-band.x+0.5;float xc=c*0.25+0.5;float wr=r+band.y;\n");
    for (k = 0; k < NB; k++) {
        sp(&b, "a=vec4(0.0);s=0.0;\n");
        for (t = 0; t < 8; t++) {
            int c = k * 32 + t * 4;
            sp(&b, "x=texture2DRect(X,vec2(0.5,xc+%d.0));s+=dot(x,vec4(1.0));\n", k * 8 + t);
            sp(&b, "a+=texture2DRect(W,vec2(wc+%d.0,wr))*x.x;a+=texture2DRect(W,vec2(wc+%d.0,wr))*x.y;\n", c, c + 1);
            sp(&b, "a+=texture2DRect(W,vec2(wc+%d.0,wr))*x.z;a+=texture2DRect(W,vec2(wc+%d.0,wr))*x.w;\n", c + 2, c + 3);
        }
        sp(&b, "o+=(a*255.0-vec4(128.0*s))*texture2DRect(S,vec2(p.x*%d.0+%d.5,r));\n", NB, k);
    }
    sp(&b, "gl_FragColor=o;}\n");
    return b.s;
}
static char *reduce_src(int n) {
    Str b = { 0 };
    int i;
    sp(&b, "#extension GL_ARB_texture_rectangle : enable\n"
           "uniform sampler2DRect P;void main(){float y=gl_TexCoord[0].y;vec4 o=vec4(0.0);\n");
    for (i = 0; i < n; i++) sp(&b, "o+=texture2DRect(P,vec2(%d.5,y));\n", i);
    sp(&b, "gl_FragColor=o;}\n");
    return b.s;
}

typedef struct {
    int R, K, tiles, tilew;
    Tex W[4], S, part;
    signed char *q;
    unsigned short *s; /* fp16 scale per (row, block) */
    GLuint red;
} Mat;
static GLuint p_mv;

static Mat mat_new(int R, int K) {
    Mat m;
    int r, c, i, nb = K / 32;
    char nm[32];
    memset(&m, 0, sizeof m);
    m.R = R; m.K = K;
    m.tilew = K <= 4096 ? K : 2432; /* 4096 = texture size limit on these cards */
    m.tiles = (K + m.tilew - 1) / m.tilew;
    m.q = (signed char *)malloc((size_t)R * K);
    m.s = (unsigned short *)malloc((size_t)R * nb * 2);
    for (i = 0; i < R * K; i++) m.q[i] = (signed char)((int)(rnd() >> 8) % 255 - 127);
    for (i = 0; i < R * nb; i++) m.s[i] = f2h(0.0005f + 0.0004f * rndf());
    for (i = 0; i < m.tiles; i++) {
        unsigned char *t = (unsigned char *)malloc((size_t)m.tilew * R);
        for (r = 0; r < R; r++)
            for (c = 0; c < m.tilew; c++)
                t[((size_t)(r / 4) * m.tilew + c) * 4 + (r & 3)] =
                    (unsigned char)(m.q[(size_t)r * K + i * m.tilew + c] + 128);
        m.W[i] = tex_new(m.tilew, R / 4, GL_RGBA8, GL_UNSIGNED_BYTE, t);
        free(t);
    }
    {
        unsigned short *t = (unsigned short *)malloc((size_t)R * nb * 2);
        for (r = 0; r < R; r++)
            for (c = 0; c < nb; c++) t[((size_t)(r / 4) * nb + c) * 4 + (r & 3)] = m.s[r * nb + c];
        m.S = tex_new(nb, R / 4, GL_RGBA16F_ARB, GL_HALF_FLOAT_ARB, t);
        free(t);
    }
    m.part = tex_new(nb / NB, R / 4, GL_RGBA32F_ARB, GL_FLOAT, NULL);
    sprintf(nm, "reduce%d", nb / NB);
    m.red = program(nm, reduce_src(nb / NB));
    return m;
}
static void mat_free(Mat *m) {
    int i;
    for (i = 0; i < m->tiles; i++) tex_free(&m->W[i]);
    tex_free(&m->S); tex_free(&m->part); free(m->q); free(m->s);
}
/* y = M x, both 1-texel-wide RGBA32F columns */
static void mat_mul(Mat *m, Tex *x, Tex *y) {
    int i;
    glUseProgram(p_mv);
    target(&m->part);
    bind(1, &m->S); bind(2, x);
    glUniform1i(U(p_mv, "W"), 0); glUniform1i(U(p_mv, "S"), 1); glUniform1i(U(p_mv, "X"), 2);
    for (i = 0; i < m->tiles; i++) {
        int f = m->tilew / 32 / NB;
        bind(0, &m->W[i]);
        glUniform2f(U(p_mv, "band"), (float)(i * m->tilew), 0.0f);
        quad(i * f, 0, f, m->R / 4, (float)(i * f), 0);
    }
    glUseProgram(m->red);
    target(y);
    bind(0, &m->part);
    glUniform1i(U(m->red, "P"), 0);
    quad(0, 0, 1, m->R / 4, 0, 0);
}
static void mat_ref(const Mat *m, const float *x, double *y) {
    int r, b, i, nb = m->K / 32;
    for (r = 0; r < m->R; r++) {
        double o = 0;
        for (b = 0; b < nb; b++) {
            double a = 0;
            for (i = 0; i < 32; i++) a += (double)m->q[(size_t)r * m->K + b * 32 + i] * x[b * 32 + i];
            o += a * h2f(m->s[r * nb + b]);
        }
        y[r] = o;
    }
}
static double relerr(const float *a, const double *b, int n) {
    double e = 0, s = 0;
    int i;
    for (i = 0; i < n; i++) { e += (a[i] - b[i]) * (a[i] - b[i]); s += b[i] * b[i]; }
    return sqrt(e / (s + 1e-300));
}
static void verdict(const char *n, double e, double lim) {
    int ok = e < lim; /* NaN fails */
    printf("CHECK %-12s rel err %.2e  %s\n", n, e, ok ? "ok" : "WRONG");
    if (!ok) fails++;
}

static const char *swiglu_fs =
    "#extension GL_ARB_texture_rectangle : enable\n"
    "uniform sampler2DRect G,V;void main(){vec2 p=gl_TexCoord[0].xy;vec4 g=texture2DRect(G,p);\n"
    "gl_FragColor=g/(1.0+exp(-g))*texture2DRect(V,p);}\n";

/* ---------- CPU load for the "team" test: stream memory like decode does */
static volatile int stop_flag;
static double cpu_gbs;
static void *streamer(void *a) {
    size_t n = 64u << 20, i, tot = 0;
    double *p = (double *)a, s = 0, t0 = now_s();
    while (!stop_flag) {
        for (i = 0; i < n / 8; i += 8)
            s += p[i] + p[i + 1] + p[i + 2] + p[i + 3] + p[i + 4] + p[i + 5] + p[i + 6] + p[i + 7];
        tot += n;
    }
    cpu_gbs = tot / (now_s() - t0) / 1e9;
    if (s == 12345.678) printf(" ");
    return NULL;
}

static double ffn_ms(Mat *g, Mat *u, Mat *d, Tex *x, Tex *tg, Tex *tu, Tex *h, Tex *y, GLuint psw, float *xi, float *yo, int it) {
    double t0;
    int i;
    glFinish();
    t0 = now_s();
    for (i = 0; i < it; i++) {
        tex_put(x, GL_FLOAT, xi);
        mat_mul(g, x, tg);
        mat_mul(u, x, tu);
        glUseProgram(psw);
        target(h); bind(0, tg); bind(1, tu);
        glUniform1i(U(psw, "G"), 0); glUniform1i(U(psw, "V"), 1);
        quad(0, 0, 1, g->R / 4, 0, 0);
        mat_mul(d, h, y);
        readback(y, 0, 0, 1, d->R / 4, GL_FLOAT, yo);
    }
    return 1e3 * (now_s() - t0) / it;
}

/* ---------- raw rates */
static void fetch_rate(const char *nm, GLenum ifmt, GLenum type, int bpt) {
    Str b = { 0 };
    int i, it = quick ? 1 : 40, sz = 1024, n = 32;
    char *z = (char *)calloc((size_t)sz * sz, 16);
    Tex t = tex_new(sz, sz, ifmt, type, z), o = tex_new(sz, sz, GL_RGBA8, GL_UNSIGNED_BYTE, NULL);
    GLuint p;
    double dt;
    unsigned char px[4];
    sp(&b, "#extension GL_ARB_texture_rectangle : enable\nuniform sampler2DRect T;\n"
           "void main(){vec2 p=gl_TexCoord[0].xy;vec4 o=vec4(0.0);\n");
    for (i = 0; i < n; i++) sp(&b, "o+=texture2DRect(T,p+vec2(%d.0,0.0));\n", i);
    sp(&b, "gl_FragColor=o;}\n");
    p = program(nm, b.s);
    if (p) {
        glUseProgram(p); target(&o); bind(0, &t); glUniform1i(U(p, "T"), 0);
        quad(0, 0, sz, sz, 0, 0);
        readback(&o, 0, 0, 1, 1, GL_UNSIGNED_BYTE, px);
        dt = now_s();
        for (i = 0; i < it; i++) quad(0, 0, sz, sz, 0, 0);
        readback(&o, 0, 0, 1, 1, GL_UNSIGNED_BYTE, px);
        dt = now_s() - dt;
        printf("RATE %-10s %6.2f Gtexel/s (%5.1f GB/s if uncached), gpu=%d\n", nm,
               (double)it * n * sz * sz / dt / 1e9, (double)it * n * sz * sz * bpt / dt / 1e9, gl_on_gpu());
    }
    tex_free(&t); tex_free(&o); free(z);
}
static void alu_rate(void) {
    Str b = { 0 };
    int i, it = quick ? 1 : 40, sz = 1024, n = 256;
    Tex o = tex_new(sz, sz, GL_RGBA8, GL_UNSIGNED_BYTE, NULL);
    GLuint p;
    double dt;
    unsigned char px[4];
    sp(&b, "uniform vec4 m;void main(){vec4 a=gl_TexCoord[0];vec4 c=a.yxwz;\n");
    for (i = 0; i < n / 2; i++) sp(&b, "a=a*m+c;c=c*m+a;\n");
    sp(&b, "gl_FragColor=a+c;}\n");
    p = program("alu_mad", b.s);
    if (p) {
        glUseProgram(p); target(&o); glUniform4f(U(p, "m"), .5f, .4f, .3f, .2f);
        quad(0, 0, sz, sz, 0, 0);
        readback(&o, 0, 0, 1, 1, GL_UNSIGNED_BYTE, px);
        dt = now_s();
        for (i = 0; i < it; i++) quad(0, 0, sz, sz, 0, 0);
        readback(&o, 0, 0, 1, 1, GL_UNSIGNED_BYTE, px);
        dt = now_s() - dt;
        printf("RATE vec4 MAD   %6.2f GMAC/s, gpu=%d\n", 4.0 * it * n * sz * sz / dt / 1e9, gl_on_gpu());
    }
    tex_free(&o);
}
static void bus_rate(void) {
    int sz = 1024, it = quick ? 1 : 8, i, k;
    static const struct { const char *n; GLenum ifmt, type; int bpt; } f[] = {
        { "RGBA8", GL_RGBA8, GL_UNSIGNED_BYTE, 4 }, { "RGBA16F", GL_RGBA16F_ARB, GL_HALF_FLOAT_ARB, 8 },
        { "RGBA32F", GL_RGBA32F_ARB, GL_FLOAT, 16 } };
    char *buf = (char *)calloc((size_t)sz * sz, 16);
    for (k = 0; k < 3; k++) {
        Tex t = tex_new(sz, sz, f[k].ifmt, f[k].type, buf);
        double a, r;
        char px[16];
        readback(&t, 0, 0, 1, 1, f[k].type, px);
        a = now_s();
        for (i = 0; i < it; i++) { tex_put(&t, f[k].type, buf); readback(&t, 0, 0, 1, 1, f[k].type, px); }
        a = now_s() - a;
        r = now_s();
        for (i = 0; i < it; i++) readback(&t, 0, 0, sz, sz, f[k].type, buf);
        r = now_s() - r;
        printf("BUS  %-8s upload %7.0f MB/s   readback %7.0f MB/s\n", f[k].n,
               (double)it * sz * sz * f[k].bpt / a / 1e6, (double)it * sz * sz * f[k].bpt / r / 1e6);
        gl_check("bus");
        tex_free(&t);
    }
    free(buf);
    {
        Tex t = tex_new(1, 224, GL_RGBA32F_ARB, GL_FLOAT, NULL);
        float v[224 * 4] = { 0 };
        int n = quick ? 5 : 500;
        double a = now_s();
        for (i = 0; i < n; i++) { tex_put(&t, GL_FLOAT, v); readback(&t, 0, 0, 1, 224, GL_FLOAT, v); }
        printf("BUS  896-float round trip %.0f us\n", 1e6 * (now_s() - a) / n);
        tex_free(&t);
    }
}

/* ---------- 3x3 conv, 64->64. 16 RGBA16F tiles in a 4x4 atlas with a 1-texel
 * zero border. G input tiles per pass; passes add up with fp16 blending. */
#include "conv_glsl.h"
static void conv_test(int S, int G) {
    int C = 64, T = S + 2, g, o, x, y, dx, dy, i, it;
    Tex a, r;
    float *in = (float *)calloc((size_t)C * T * T, 4), *w = (float *)malloc(64 * 64 * 9 * 4);
    unsigned short *h = (unsigned short *)calloc((size_t)16 * T * T * 4, 2);
    float *out = (float *)malloc((size_t)16 * T * T * 16);
    char nm[32];
    GLuint p;
    double t0, dt, e = 0, s = 0;
    for (g = 0; g < C; g++)
        for (y = 1; y <= S; y++)
            for (x = 1; x <= S; x++) {
                unsigned short v = f2h(rndf());
                in[((size_t)g * T + y) * T + x] = h2f(v);
                h[((size_t)((g / 16) * T + y) * (4 * T) + (g / 4 % 4) * T + x) * 4 + (g & 3)] = v;
            }
    for (i = 0; i < 64 * 64 * 9; i++) w[i] = 0.1f * rndf();
    a = tex_new(4 * T, 4 * T, GL_RGBA16F_ARB, GL_HALF_FLOAT_ARB, h);
    r = tex_new(4 * T, 4 * T, GL_RGBA16F_ARB, GL_HALF_FLOAT_ARB, NULL);
    sprintf(nm, "conv3x3_G%d", G);
    p = program(nm, conv_src(G, 0, 1));
    if (!p) { printf("CONV G=%d not available on this driver\n", G); goto done; }
    conv_run(p, G, &a, &r, S, S, 16, 16, w, NULL, 0, 1);
    readback(&r, 0, 0, 4 * T, 4 * T, GL_FLOAT, out);
    if (gl_check("conv")) { printf("CONV G=%d not available on this driver\n", G); goto done; }
    for (o = 0; o < C; o += 7)
        for (y = 1; y <= S; y += 5)
            for (x = 1; x <= S; x += 3) {
                double v = 0, d;
                for (g = 0; g < C; g++)
                    for (dy = 0; dy < 3; dy++)
                        for (dx = 0; dx < 3; dx++) {
                            float q = in[((size_t)g * T + y + dy - 1) * T + x + dx - 1];
                            v += (q > 0 ? q : 0) * w[((o * 64 + g) * 3 + dy) * 3 + dx];
                        }
                d = out[((size_t)((o / 16) * T + y) * (4 * T) + (o / 4 % 4) * T + x) * 4 + (o & 3)] - v;
                e += d * d; s += v * v;
            }
    /* fp16 blending rounds once per pass, so more passes = more error */
    printf("conv G=%-2d ", G);
    verdict("conv3x3", sqrt(e / s), 6e-3);
    it = quick ? 1 : (S >= 256 ? 4 : 20);
    glFinish();
    t0 = now_s();
    for (i = 0; i < it; i++) conv_run(p, G, &a, &r, S, S, 16, 16, w, NULL, 0, 1);
    readback(&r, 0, 0, 1, 1, GL_FLOAT, out);
    dt = (now_s() - t0) / it;
    printf("SPEED conv 64x64ch %dx%d G=%d: %.1f ms = %.2f GMAC/s, gpu=%d\n", S, S, G, 1e3 * dt,
           64.0 * 64 * 9 * S * S / dt / 1e9, gl_on_gpu());
done:
    tex_free(&a); tex_free(&r); free(in); free(w); free(h); free(out);
}

static void info(void) {
    GLint v;
    const char *ext = (const char *)glGetString(GL_EXTENSIONS);
    static const char *want[] = { "GL_ARB_texture_rectangle", "GL_EXT_framebuffer_object", "GL_ARB_texture_float",
        "GL_APPLE_float_pixels", "GL_ARB_half_float_pixel", "GL_ARB_color_buffer_float", "GL_ARB_pixel_buffer_object",
        "GL_ARB_draw_buffers", "GL_NV_fragment_program2", "GL_NV_fragment_program_option", "GL_ATI_texture_float",
        "GL_ARB_shader_texture_lod", "GL_APPLE_client_storage", "GL_APPLE_fence", "GL_EXT_gpu_shader4", 0 };
    int i;
    printf("RENDERER %s\nVENDOR   %s\nVERSION  %s\nGLSL     %s\n", glGetString(GL_RENDERER), glGetString(GL_VENDOR),
           glGetString(GL_VERSION), glGetString(GL_SHADING_LANGUAGE_VERSION));
#ifdef __APPLE__
    {
        CGLRendererInfoObj ri;
        GLint n = 0, a, vr, tr;
        if (!CGLQueryRendererInfo(0xffffffff, &ri, &n))
            for (i = 0; i < n; i++) {
                a = vr = tr = 0;
                CGLDescribeRenderer(ri, i, kCGLRPAccelerated, &a);
                CGLDescribeRenderer(ri, i, kCGLRPVideoMemory, &vr);
                CGLDescribeRenderer(ri, i, kCGLRPTextureMemory, &tr);
                printf("renderer %d: accelerated=%d vram=%d MB texture memory=%d MB\n", i, (int)a, (int)(vr >> 20), (int)(tr >> 20));
            }
    }
#endif
    for (i = 0; want[i]; i++) printf("  %-34s %s\n", want[i], ext && strstr(ext, want[i]) ? "yes" : "no");
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &v); printf("  max texture %d", (int)v);
    glGetIntegerv(GL_MAX_RECTANGLE_TEXTURE_SIZE_ARB, &v); printf(", rect %d", (int)v);
    glGetIntegerv(GL_MAX_FRAGMENT_UNIFORM_COMPONENTS, &v); printf(", fragment uniforms %d vec4", (int)v / 4);
    glGetIntegerv(GL_MAX_DRAW_BUFFERS, &v); printf(", draw buffers %d\n", (int)v);
    glGetProgramivARB(GL_FRAGMENT_PROGRAM_ARB, GL_MAX_PROGRAM_NATIVE_INSTRUCTIONS_ARB, &v); printf("  native fragment instr %d", (int)v);
    glGetProgramivARB(GL_FRAGMENT_PROGRAM_ARB, GL_MAX_PROGRAM_NATIVE_TEMPORARIES_ARB, &v); printf(", temps %d", (int)v);
    glGetProgramivARB(GL_FRAGMENT_PROGRAM_ARB, GL_MAX_PROGRAM_NATIVE_PARAMETERS_ARB, &v); printf(", params %d", (int)v);
    glGetProgramivARB(GL_FRAGMENT_PROGRAM_ARB, GL_MAX_PROGRAM_NATIVE_TEX_INDIRECTIONS_ARB, &v); printf(", tex indirections %d\n", (int)v);
    while (glGetError()) {}
    printf("ALL EXTENSIONS: %s\n", ext ? ext : "?");
}

int main(int argc, char **argv) {
    int D = 896, F = 4864, i, r;
    Mat g, u, d;
    Tex x, tg, tu, h, y;
    float *xi = (float *)malloc(D * 4), *yo = (float *)malloc(F * 4);
    double *rg = (double *)malloc(F * 8), *ru = (double *)malloc(F * 8), *ry = (double *)malloc(D * 8);
    GLuint psw;
    quick = argc > 1 && !strcmp(argv[1], "quick");
    setvbuf(stdout, NULL, _IOLBF, 0);
    gl_open();
    info();
    glDisable(GL_DEPTH_TEST); glDisable(GL_DITHER);
#ifdef GL_CLAMP_FRAGMENT_COLOR_ARB
    if (strstr((const char *)glGetString(GL_EXTENSIONS), "GL_ARB_color_buffer_float")) {
        glClampColorARB(GL_CLAMP_FRAGMENT_COLOR_ARB, GL_FALSE);
        glClampColorARB(GL_CLAMP_READ_COLOR_ARB, GL_FALSE);
    }
#endif
    gl_check("setup");
    printf("\n== raw rates\n");
    bus_rate();
    fetch_rate("fetch8", GL_RGBA8, GL_UNSIGNED_BYTE, 4);
    fetch_rate("fetch16f", GL_RGBA16F_ARB, GL_HALF_FLOAT_ARB, 8);
    fetch_rate("fetch32f", GL_RGBA32F_ARB, GL_FLOAT, 16);
    alu_rate();

    printf("\n== Q8_0 matrix kernels (Qwen2.5-0.5B FFN, %dx%d)\n", D, F);
    p_mv = program("q8_matvec", mv_src());
    psw = program("swiglu", swiglu_fs);
    if (!p_mv || !psw) { fails++; goto conv; }
    g = mat_new(F, D); u = mat_new(F, D); d = mat_new(D, F);
    x = tex_new(1, D / 4, GL_RGBA32F_ARB, GL_FLOAT, NULL);
    tg = tex_new(1, F / 4, GL_RGBA32F_ARB, GL_FLOAT, NULL);
    tu = tex_new(1, F / 4, GL_RGBA32F_ARB, GL_FLOAT, NULL);
    h = tex_new(1, F / 4, GL_RGBA32F_ARB, GL_FLOAT, NULL);
    y = tex_new(1, D / 4, GL_RGBA32F_ARB, GL_FLOAT, NULL);
    for (i = 0; i < D; i++) xi[i] = rndf();
    tex_put(&x, GL_FLOAT, xi);
    mat_mul(&g, &x, &tg);
    readback(&tg, 0, 0, 1, F / 4, GL_FLOAT, yo);
    mat_ref(&g, xi, rg);
    verdict("q8 matvec", relerr(yo, rg, F), 1e-5);
    mat_ref(&u, xi, ru);
    {
        float *hf = (float *)malloc(F * 4);
        for (r = 0; r < F; r++) hf[r] = (float)(rg[r] / (1 + exp(-rg[r])) * ru[r]);
        mat_ref(&d, hf, ry);
        free(hf);
    }
    ffn_ms(&g, &u, &d, &x, &tg, &tu, &h, &y, psw, xi, yo, 1);
    verdict("ffn block", relerr(yo, ry, D), 1e-5);
    {
        int it = quick ? 1 : 200;
        double ms = ffn_ms(&g, &u, &d, &x, &tg, &tu, &h, &y, psw, xi, yo, it), t0;
        printf("SPEED ffn round trip %.2f ms = %.2f GMAC/s; 24 layers = %.0f ms/token, gpu=%d\n", ms,
               3.0 * D * F / ms / 1e6, 24 * ms, gl_on_gpu());
        if (!quick) {
            size_t n = 64u << 20;
            double *buf = (double *)calloc(n, 1), solo;
            pthread_t th;
            memset(buf, 1, n);
            stop_flag = 0;
            pthread_create(&th, NULL, streamer, buf);
            t0 = now_s(); while (now_s() - t0 < 2) {}
            stop_flag = 1; pthread_join(th, NULL); solo = cpu_gbs;
            stop_flag = 0;
            pthread_create(&th, NULL, streamer, buf);
            ms = ffn_ms(&g, &u, &d, &x, &tg, &tu, &h, &y, psw, xi, yo, it);
            stop_flag = 1; pthread_join(th, NULL);
            printf("TEAM  cpu stream alone %.2f GB/s; with gpu busy %.2f GB/s; ffn then %.2f ms\n", solo, cpu_gbs, ms);
            free(buf);
        }
    }
    gl_check("ffn");
    mat_free(&g); mat_free(&u); mat_free(&d);
conv:
    printf("\n== 3x3 conv, 64 to 64 channels\n");
    for (i = 1; i <= 16; i *= 2) conv_test(quick ? 32 : 256, i);
    printf("\n%s: %d failed checks\n", fails ? "RESULT BAD" : "RESULT OK", fails);
    return fails != 0;
}
