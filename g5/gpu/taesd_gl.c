/* taesd_gl.c - Stable Diffusion's tiny image decoder (TAESD / SDXS) on the GPU.
 *
 * ./taesd_gl weights.safetensors latent.raw W H out.ppm [G] [ref.ppm]
 *   latent.raw  4 x H/8 x W/8 float32, big-endian, channel first
 *   G           input tiles per pass: 1, 2 or 4 (default 4)
 *   ref.ppm     optional reference image to compare with
 * Prints GPU time without upload of weights from disk. See gpu_probe.c for
 * build lines. Tensor names: with or without "first_stage_model.decoder.". */
#include "g5gl.h"
#include "conv_glsl.h"
#include <stdint.h>

static FILE *g_file;
static char *g_hdr;
static size_t g_base;

static void st_open(const char *fn) {
    FILE *f = fopen(fn, "rb");
    unsigned char l[8];
    size_t n = 0;
    int i;
    if (!f || fread(l, 1, 8, f) != 8) die("cannot read %s", fn);
    for (i = 7; i >= 0; i--) n = n << 8 | l[i];
    if (n > (64u << 20)) die("bad safetensors header");
    g_hdr = (char *)malloc(n + 1);
    if (fread(g_hdr, 1, n, f) != n) die("short header");
    g_hdr[n] = 0;
    g_base = 8 + n;
    g_file = f; /* kept open; tensors are read on demand */
}
/* returns count floats or NULL if the tensor does not exist */
static float *st_get(const char *name, int count) {
    char key[256];
    const char *p, *q;
    unsigned long a = 0, b = 0;
    int half, i;
    unsigned char *r;
    float *o;
    sprintf(key, "\"first_stage_model.decoder.%s\":", name);
    p = strstr(g_hdr, key);
    if (!p) { sprintf(key, "\"%s\":", name); p = strstr(g_hdr, key); }
    if (!p) return NULL;
    p += strlen(key);
    q = strchr(p, '}');
    half = strstr(p, "\"F16\"") && strstr(p, "\"F16\"") < q;
    if (!half && !(strstr(p, "\"F32\"") && strstr(p, "\"F32\"") < q)) die("%s: need F16 or F32", name);
    p = strstr(p, "\"data_offsets\"");
    if (!p || p > q || sscanf(strchr(p, '['), "[%lu,%lu", &a, &b) != 2) die("%s: no offsets", name);
    if (b - a != (unsigned long)count * (half ? 2 : 4)) die("%s: %lu bytes, expected %d values", name, b - a, count);
    r = (unsigned char *)malloc(b - a);
    o = (float *)malloc(count * 4);
    if (fseek(g_file, (long)(g_base + a), SEEK_SET) || fread(r, 1, b - a, g_file) != b - a) die("%s: short read", name);
    for (i = 0; i < count; i++) { /* safetensors are little-endian on every host */
        if (half) o[i] = h2f((unsigned short)(r[2 * i] | r[2 * i + 1] << 8));
        else {
            union { uint32_t u; float f; } v;
            v.u = r[4 * i] | r[4 * i + 1] << 8 | r[4 * i + 2] << 16 | (uint32_t)r[4 * i + 3] << 24;
            o[i] = v.f;
        }
    }
    free(r);
    return o;
}
static float be_f(const unsigned char *p) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)p[0] << 24 | p[1] << 16 | p[2] << 8 | p[3];
    return v.f;
}

static int G = 4;
static GLuint p_relu, p_raw, p_up, p_add, p_add_raw, p_in;

static Tex atlas(int w, int h) { return tex_new(4 * (w + 2), 4 * (h + 2), GL_RGBA16F_ARB, GL_HALF_FLOAT_ARB, NULL); }

/* one conv layer by tensor name; blending adds its passes into dst */
static void layer(const char *nm, GLuint p, int g, Tex *s, Tex *d, int w, int h, int cin, int cout, int up) {
    char k[64];
    float *wt, *wp = NULL, *b, *bp = NULL;
    int i, co4 = (cout + 3) / 4 * 4;
    sprintf(k, "%s.weight", nm);
    wt = st_get(k, cin * cout * 9);
    if (!wt) die("missing %s", k);
    sprintf(k, "%s.bias", nm);
    b = st_get(k, cout);
    if (co4 != cout) { /* pad 3 output channels to 4 */
        wp = (float *)calloc((size_t)co4 * cin * 9, 4);
        memcpy(wp, wt, (size_t)cout * cin * 36);
    }
    if (b && co4 != cout) { bp = (float *)calloc(co4, 4); for (i = 0; i < cout; i++) bp[i] = b[i]; }
    conv_run(p, g, s, d, w, h, cin / 4, co4 / 4, wp ? wp : wt, bp ? bp : b, up, 1);
    free(wt); free(wp); free(b); free(bp);
}
/* d += s, or max(s, 0) if relu, over the whole atlas; both have zero borders */
static void add_skip(Tex *s, Tex *d, int relu) {
    GLuint p = relu ? p_add : p_add_raw;
    glUseProgram(p);
    target(d); bind(0, s);
    glUniform1i(U(p, "A"), 0);
    glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE);
    quad(0, 0, d->w, d->h, 0, 0);
    glDisable(GL_BLEND);
}
static void swap(Tex *a, Tex *b) { Tex t = *a; *a = *b; *b = t; }

/* x lives in t[0]; ReLU is applied when a layer reads it. The model has no
 * ReLU between an upsample's conv and the next block, hence relu_in. */
static void block(int n, Tex *t, int w, int h, int relu_in) {
    char k[64];
    sprintf(k, "layers.%d.conv.0", n); layer(k, relu_in ? p_relu : p_raw, G, &t[0], &t[1], w, h, 64, 64, 0);
    sprintf(k, "layers.%d.conv.2", n); layer(k, p_relu, G, &t[1], &t[2], w, h, 64, 64, 0);
    sprintf(k, "layers.%d.conv.4", n); layer(k, p_relu, G, &t[2], &t[1], w, h, 64, 64, 0);
    add_skip(&t[0], &t[1], relu_in);
    swap(&t[0], &t[1]);
}

int main(int argc, char **argv) {
    int W, H, w, h, i, x, y, c, n, s;
    unsigned char *raw, *img;
    unsigned short *z;
    float *out;
    Tex in, t[3];
    FILE *f;
    double t0, t1;
    if (argc < 6) die("usage: %s weights latent.raw W H out.ppm [G] [ref.ppm]", argv[0]);
    W = atoi(argv[3]); H = atoi(argv[4]);
    if (argc > 6) G = atoi(argv[6]);
    if (W < 64 || H < 64 || W % 8 || H % 8 || 4 * (W + 2) > 4096 || 4 * (H + 2) > 4096 || (G != 1 && G != 2 && G != 4))
        die("W and H: multiples of 8, 64..1016; G: 1, 2 or 4");
    setvbuf(stdout, NULL, _IOLBF, 0);
    st_open(argv[1]);
    w = W / 8; h = H / 8; n = 4 * w * h;
    raw = (unsigned char *)malloc(n * 4);
    f = fopen(argv[2], "rb");
    if (!f || fread(raw, 4, n, f) != (size_t)n) die("cannot read %d floats from %s", n, argv[2]);
    fclose(f);
    z = (unsigned short *)calloc((size_t)(w + 2) * (h + 2) * 16 * 4, 2);
    for (c = 0; c < 4; c++)
        for (y = 0; y < h; y++)
            for (x = 0; x < w; x++)
                z[((size_t)(y + 1) * 4 * (w + 2) + x + 1) * 4 + c] =
                    f2h((float)(3.0 * tanh(be_f(raw + 4 * ((c * h + y) * w + x)) / 3.0)));
    gl_open();
    printf("%s, %dx%d, G=%d\n", glGetString(GL_RENDERER), W, H, G);
    gl_setup();
    p_in = program("conv in", conv_src(1, 0, 0));
    p_relu = program("conv", conv_src(G, 0, 1));
    p_raw = program("conv no relu", conv_src(G, 0, 0));
    p_up = program("conv up", conv_src(G, 1, 1));
    p_add = program("add", "#extension GL_ARB_texture_rectangle : enable\nuniform sampler2DRect A;"
                           "void main(){gl_FragColor=max(texture2DRect(A,gl_TexCoord[0].xy),0.0);}");
    p_add_raw = program("add raw", "#extension GL_ARB_texture_rectangle : enable\nuniform sampler2DRect A;"
                                   "void main(){gl_FragColor=texture2DRect(A,gl_TexCoord[0].xy);}");
    if (!p_in || !p_relu || !p_raw || !p_up || !p_add || !p_add_raw) return 1;
    t0 = now_s();
    in = tex_new(4 * (w + 2), 4 * (h + 2), GL_RGBA16F_ARB, GL_HALF_FLOAT_ARB, z);
    for (i = 0; i < 3; i++) t[i] = atlas(w, h);
    layer("layers.0", p_in, 1, &in, &t[0], w, h, 4, 64, 0);
    /* 3 blocks, upsample + conv; three times; then 1 block */
    for (s = 0, i = 2; s < 4; s++) {
        int b, nb = s < 3 ? 3 : 1;
        for (b = 0; b < nb; b++) block(i++, t, w, h, s == 0 || b > 0);
        if (s < 3) {
            Tex u;
            char k[32];
            i++; /* the upsample has no weights */
            w *= 2; h *= 2;
            u = atlas(w, h);
            sprintf(k, "layers.%d", i++);
            layer(k, p_up, G, &t[0], &u, w, h, 64, 64, 1);
            tex_free(&t[0]); tex_free(&t[1]); tex_free(&t[2]);
            t[0] = u; t[1] = atlas(w, h); t[2] = atlas(w, h);
        }
        glFinish();
        printf("  stage %d done at %.2f s\n", s, now_s() - t0);
    }
    sprintf((char *)raw, "layers.%d", i);
    layer((char *)raw, p_relu, G, &t[0], &t[1], w, h, 64, 3, 0);
    out = (float *)malloc((size_t)W * H * 16);
    readback(&t[1], 1, 1, W, H, GL_FLOAT, out);
    t1 = now_s();
    gl_check("decode");
    printf("DECODE %.2f s, on gpu: %s\n", t1 - t0, gl_on_gpu() ? "yes" : "NO");
    img = (unsigned char *)malloc((size_t)W * H * 3);
    for (i = 0; i < W * H; i++)
        for (c = 0; c < 3; c++) {
            float v = out[i * 4 + c] * 255.0f + 0.5f;
            img[i * 3 + c] = (unsigned char)(v < 0 ? 0 : v > 255 ? 255 : v);
        }
    f = fopen(argv[5], "wb");
    if (!f) die("cannot write %s", argv[5]);
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    fwrite(img, 3, (size_t)W * H, f);
    fclose(f);
    if (argc > 7) {
        unsigned char *r = (unsigned char *)malloc((size_t)W * H * 3);
        int rw = 0, rh = 0, m = 0;
        double e = 0;
        f = fopen(argv[7], "rb");
        if (!f || fscanf(f, "P6 %d %d 255", &rw, &rh) != 2 || rw != W || rh != H || fgetc(f) == EOF ||
            fread(r, 3, (size_t)W * H, f) != (size_t)W * H)
            die("bad reference %s", argv[7]);
        fclose(f);
        for (i = 0; i < W * H * 3; i++) {
            int d = abs(img[i] - r[i]);
            e += d * d;
            if (d > m) m = d;
        }
        e = e / (W * H * 3.0) + 1e-10;
        e = 10 * log10(255.0 * 255.0 / e);
        printf("CHECK image vs CPU reference: PSNR %.1f dB, max diff %d  %s\n", e, m, e > 42 ? "ok" : "WRONG");
        return e <= 42;
    }
    return 0;
}
