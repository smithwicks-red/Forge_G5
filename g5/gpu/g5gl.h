/* g5gl.h - small OpenGL 2.x compute helper for the Power Mac G5 (Leopard, CGL)
 * and for Linux/Mesa (EGL surfaceless), so shaders can be checked without a G5.
 * GLSL 1.10/1.20 + EXT_framebuffer_object + ARB_texture_rectangle only. */
#ifndef G5GL_H
#define G5GL_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <math.h>
#include <sys/time.h>
#ifdef __APPLE__
#include <OpenGL/OpenGL.h>
#include <OpenGL/gl.h>
#include <OpenGL/glext.h>
#else
#define GL_GLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>
#endif

#define RECT GL_TEXTURE_RECTANGLE_ARB
#ifndef GL_RGBA32F_ARB
#define GL_RGBA32F_ARB 0x8814
#endif
#ifndef GL_RGBA16F_ARB
#define GL_RGBA16F_ARB 0x881A
#endif
#ifndef GL_HALF_FLOAT_ARB
#define GL_HALF_FLOAT_ARB 0x140B
#endif

static double now_s(void) {
    struct timeval t;
    gettimeofday(&t, NULL);
    return t.tv_sec + 1e-6 * t.tv_usec;
}

static void die(const char *fmt, ...) {
    va_list a;
    va_start(a, fmt);
    fprintf(stderr, "FATAL: ");
    vfprintf(stderr, fmt, a);
    fprintf(stderr, "\n");
    va_end(a);
    exit(1);
}

static int gl_check(const char *what) {
    GLenum e = glGetError();
    if (e) printf("GL ERROR 0x%x at %s\n", (unsigned)e, what);
    return e != 0;
}

#ifdef __APPLE__
static CGLContextObj g_cgl;
static void gl_open(void) {
    /* NoRecovery: never fall back silently to Apple's software renderer. */
    CGLPixelFormatAttribute at[] = { kCGLPFAAccelerated, kCGLPFANoRecovery, kCGLPFAColorSize,
                                     (CGLPixelFormatAttribute)32, (CGLPixelFormatAttribute)0 };
    CGLPixelFormatObj pf = NULL;
    GLint n = 0;
    CGLError e = CGLChoosePixelFormat(at, &pf, &n);
    if (e || !pf)
        die("CGLChoosePixelFormat: %s (log in at the G5's screen first; "
            "a login window or ssh alone may not give GPU access)", CGLErrorString(e));
    e = CGLCreateContext(pf, NULL, &g_cgl);
    if (e) die("CGLCreateContext: %s", CGLErrorString(e));
    CGLSetCurrentContext(g_cgl);
    /* A tiny pbuffer gives the context a drawable; the work goes to FBOs. */
    {
        CGLPBufferObj pb = NULL;
        GLint scr = 0;
        CGLGetVirtualScreen(g_cgl, &scr);
        if (!CGLCreatePBuffer(16, 16, GL_TEXTURE_2D, GL_RGBA, 0, &pb))
            CGLSetPBuffer(g_cgl, pb, 0, 0, scr);
    }
}
/* 1 = the current draw state runs its fragment shader on the GPU. */
static int gl_on_gpu(void) {
    GLint f = -1, v = -1;
    CGLGetParameter(g_cgl, kCGLCPGPUFragmentProcessing, &f);
    CGLGetParameter(g_cgl, kCGLCPGPUVertexProcessing, &v);
    return f == 1;
}
#else
static void gl_open(void) {
    PFNEGLGETPLATFORMDISPLAYEXTPROC gpd =
        (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");
    EGLDisplay d = gpd(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
    EGLint a[] = { EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE };
    EGLConfig c;
    EGLint n;
    EGLContext x;
    if (!eglInitialize(d, NULL, NULL)) die("eglInitialize 0x%x", eglGetError());
    eglBindAPI(EGL_OPENGL_API);
    if (!eglChooseConfig(d, a, &c, 1, &n) || n < 1) c = (EGLConfig)0;
    x = eglCreateContext(d, c, EGL_NO_CONTEXT, NULL);
    if (!x) die("eglCreateContext 0x%x", eglGetError());
    if (!eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, x)) die("eglMakeCurrent 0x%x", eglGetError());
}
static int gl_on_gpu(void) { return 1; }
#endif

/* Shader outputs and readbacks must not be clamped to 0..1. */
static void gl_setup(void) {
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_DITHER);
#ifdef GL_ARB_color_buffer_float
    if (strstr((const char *)glGetString(GL_EXTENSIONS), "GL_ARB_color_buffer_float")) {
        glClampColorARB(GL_CLAMP_FRAGMENT_COLOR_ARB, GL_FALSE);
        glClampColorARB(GL_CLAMP_READ_COLOR_ARB, GL_FALSE);
    }
#endif
}

typedef struct { GLuint id; int w, h; GLenum ifmt; } Tex;

static Tex tex_new(int w, int h, GLenum ifmt, GLenum type, const void *data) {
    Tex t;
    t.w = w; t.h = h; t.ifmt = ifmt;
    glGenTextures(1, &t.id);
    glBindTexture(RECT, t.id);
    glTexParameteri(RECT, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(RECT, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(RECT, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(RECT, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glTexImage2D(RECT, 0, ifmt, w, h, 0, GL_RGBA, type, data);
    gl_check("tex_new");
    return t;
}
static void tex_free(Tex *t) { glDeleteTextures(1, &t->id); t->id = 0; }

static void tex_put(Tex *t, GLenum type, const void *data) {
    glBindTexture(RECT, t->id);
    glTexSubImage2D(RECT, 0, 0, 0, t->w, t->h, GL_RGBA, type, data);
}

static GLuint g_fbo;
static int target(Tex *t) {
    GLenum s;
    if (!g_fbo) glGenFramebuffersEXT(1, &g_fbo);
    glBindFramebufferEXT(GL_FRAMEBUFFER_EXT, g_fbo);
    glFramebufferTexture2DEXT(GL_FRAMEBUFFER_EXT, GL_COLOR_ATTACHMENT0_EXT, RECT, t->id, 0);
    s = glCheckFramebufferStatusEXT(GL_FRAMEBUFFER_EXT);
    if (s != GL_FRAMEBUFFER_COMPLETE_EXT) { printf("FBO incomplete 0x%x\n", (unsigned)s); return 0; }
    return 1;
}
static void readback(Tex *t, int x, int y, int w, int h, GLenum type, void *out) {
    target(t);
    glReadPixels(x, y, w, h, GL_RGBA, type, out);
}
static void bind(int unit, Tex *t) {
    glActiveTexture(GL_TEXTURE0 + unit);
    glBindTexture(RECT, t->id);
    glActiveTexture(GL_TEXTURE0);
}

/* Draw a w x h quad at (x,y) of the target. Texcoord 0 runs over
 * (u0..u0+w, v0..v0+h), so pixel centres land on .5 texel centres. */
static void quad(int x, int y, int w, int h, float u0, float v0) {
    glViewport(x, y, w, h);
    glMatrixMode(GL_PROJECTION); glLoadIdentity();
    glMatrixMode(GL_MODELVIEW); glLoadIdentity();
    glBegin(GL_QUADS);
    glTexCoord2f(u0, v0);         glVertex2f(-1, -1);
    glTexCoord2f(u0 + w, v0);     glVertex2f(1, -1);
    glTexCoord2f(u0 + w, v0 + h); glVertex2f(1, 1);
    glTexCoord2f(u0, v0 + h);     glVertex2f(-1, 1);
    glEnd();
}

typedef struct { char *s; size_t n, cap; } Str;
static void sp(Str *b, const char *fmt, ...) {
    va_list a;
    int k;
    if (b->cap - b->n < 4096) { b->cap = b->cap * 2 + 16384; b->s = (char *)realloc(b->s, b->cap); }
    va_start(a, fmt);
    k = vsnprintf(b->s + b->n, b->cap - b->n, fmt, a);
    va_end(a);
    if (k < 0 || (size_t)k >= b->cap - b->n) die("shader line too long");
    b->n += k;
}

static GLuint program(const char *name, const char *fs) {
    static const char *vs = "void main(){gl_TexCoord[0]=gl_MultiTexCoord0;gl_Position=gl_Vertex;}";
    GLuint v = glCreateShader(GL_VERTEX_SHADER), f = glCreateShader(GL_FRAGMENT_SHADER), p = glCreateProgram();
    GLint ok = 0;
    char log[4096];
    double t0 = now_s();
    glShaderSource(v, 1, &vs, NULL); glCompileShader(v);
    glShaderSource(f, 1, &fs, NULL); glCompileShader(f);
    glGetShaderiv(f, GL_COMPILE_STATUS, &ok);
    if (!ok) { glGetShaderInfoLog(f, sizeof log, NULL, log); printf("COMPILE FAIL %s: %s\n", name, log); return 0; }
    glAttachShader(p, v); glAttachShader(p, f);
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    glGetProgramInfoLog(p, sizeof log, NULL, log);
    if (!ok) { printf("LINK FAIL %s: %s\n", name, log); return 0; }
    printf("  shader %-22s compiled in %.0f ms\n", name, 1e3 * (now_s() - t0));
    gl_check(name);
    return p;
}
static GLint U(GLuint p, const char *n) { return glGetUniformLocation(p, n); }

/* xorshift: same test data on every machine */
static unsigned g_rng = 2463534242u;
static unsigned rnd(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5; return g_rng; }
static float rndf(void) { return (float)((rnd() >> 8) / 8388608.0 - 1.0); }

static unsigned short f2h(float f) {
    union { float f; unsigned u; } v;
    unsigned s, m;
    int e;
    v.f = f;
    s = (v.u >> 16) & 0x8000; e = (int)((v.u >> 23) & 255) - 112; m = v.u & 0x7fffff;
    if (e >= 31) return (unsigned short)(s | 0x7bff);
    if (e <= 0) {
        int sh = 14 - e;
        unsigned r;
        if (e < -10) return (unsigned short)s;
        m |= 0x800000;
        r = m >> sh;
        if ((m >> (sh - 1)) & 1) r++;
        return (unsigned short)(s | r);
    }
    {
        unsigned r = s | ((unsigned)e << 10) | (m >> 13);
        if (m & 0x1000) r++;
        return (unsigned short)r;
    }
}
static float h2f(unsigned short h) {
    int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    double r = e ? ldexp(1.0 + m / 1024.0, e - 15) : ldexp(m / 1024.0, -14);
    return (float)(s ? -r : r);
}
#endif
