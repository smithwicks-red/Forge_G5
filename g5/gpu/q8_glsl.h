/* q8_glsl.h - y = M x for GGUF Q8_0 matrices as fragment shaders.
 *
 * W texel (c, j) = weights of rows 4j..4j+3 at column c, stored as q+128 in
 * RGBA8. S texel (b, j) = the four fp16 scales of 32-column block b. x and y are
 * RGBA32F columns. Pass 1: one fragment = 4 rows x 32*Q8_NB columns. Pass 2 sums
 * the pieces of each row. Needs K a multiple of 64 and R a multiple of 4.
 * All textures stay within 4096, the limit on GeForce 6/7 and Radeon X1900. */
#ifndef Q8_GLSL_H
#define Q8_GLSL_H
#define Q8_NB 2
#define Q8_MAXTEX 4096
#define Q8_BLOCK 34 /* host-order fp16 scale, then 32 int8 */

static char *q8_src(void) {
    Str b = { 0 };
    int k, t;
    sp(&b, "#extension GL_ARB_texture_rectangle : enable\n"
           "uniform sampler2DRect W,S,X;uniform float band;\n"
           "void main(){vec2 p=floor(gl_TexCoord[0].xy);float c=p.x*%d.0;float r=p.y+0.5;\n"
           "vec4 o=vec4(0.0);vec4 a,x;float s;\n", 32 * Q8_NB);
    /* band = first column held by this W tile */
    sp(&b, "float wc=c-band+0.5;float xc=c*0.25+0.5;\n");
    for (k = 0; k < Q8_NB; k++) {
        sp(&b, "a=vec4(0.0);s=0.0;\n");
        for (t = 0; t < 8; t++) {
            int c = k * 32 + t * 4;
            sp(&b, "x=texture2DRect(X,vec2(0.5,xc+%d.0));s+=dot(x,vec4(1.0));\n", k * 8 + t);
            sp(&b, "a+=texture2DRect(W,vec2(wc+%d.0,r))*x.x;a+=texture2DRect(W,vec2(wc+%d.0,r))*x.y;\n", c, c + 1);
            sp(&b, "a+=texture2DRect(W,vec2(wc+%d.0,r))*x.z;a+=texture2DRect(W,vec2(wc+%d.0,r))*x.w;\n", c + 2, c + 3);
        }
        sp(&b, "o+=(a*255.0-vec4(128.0*s))*texture2DRect(S,vec2(p.x*%d.0+%d.5,r));\n", Q8_NB, k);
    }
    sp(&b, "gl_FragColor=o;}\n");
    return b.s;
}
static char *q8_reduce_src(int n) {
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
    GLuint red;
    size_t bytes; /* card memory */
} Q8Mat;

static GLuint q8_prog, q8_reds[513];
static GLint q8_band;

static GLuint q8_red(int n) {
    if (!q8_reds[n]) {
        char nm[32], *s = q8_reduce_src(n);
        sprintf(nm, "reduce%d", n);
        q8_reds[n] = program(nm, s);
        free(s);
        if (q8_reds[n]) { glUseProgram(q8_reds[n]); glUniform1i(U(q8_reds[n], "P"), 0); }
    }
    return q8_reds[n];
}
static size_t q8_size(int R, int K) { return (size_t)R * K + (size_t)R * (K / 32) * 2 + (size_t)R / 4 * (K / 64) * 16; }

static void q8_free(Q8Mat *m) {
    int i;
    for (i = 0; i < m->tiles; i++) tex_free(&m->W[i]);
    tex_free(&m->S); tex_free(&m->part);
    m->tiles = 0;
}
/* Can this shape be placed? */
static int q8_shape_ok(int R, int K) {
    int t = (K + Q8_MAXTEX - 1) / Q8_MAXTEX;
    return R > 0 && K > 0 && t <= 4 && K % (64 * t) == 0 && R % 4 == 0 && R / 4 <= Q8_MAXTEX;
}
/* blk: first block of row 0; rows are stride bytes apart. 1 = ok; 0 with
 * g_gl_bad set means an OpenGL error, such as no memory. */
static int q8_new(Q8Mat *m, int R, int K, const unsigned char *blk, size_t stride) {
    int r, c, b, i, nb = K / 32;
    unsigned char *t;
    unsigned short *s;
    memset(m, 0, sizeof *m);
    if (!q8_shape_ok(R, K)) return 0;
    m->tiles = (K + Q8_MAXTEX - 1) / Q8_MAXTEX;
    m->R = R; m->K = K; m->tilew = K / m->tiles; m->bytes = q8_size(R, K);
    if (!q8_prog) {
        char *src = q8_src();
        q8_prog = program("q8_matvec", src);
        free(src);
        if (!q8_prog) { m->tiles = 0; return 0; }
        q8_band = U(q8_prog, "band");
        glUseProgram(q8_prog);
        glUniform1i(U(q8_prog, "W"), 0); glUniform1i(U(q8_prog, "S"), 1); glUniform1i(U(q8_prog, "X"), 2);
    }
    m->red = q8_red(nb / Q8_NB);
    if (!m->red) { m->tiles = 0; return 0; }
    t = (unsigned char *)malloc((size_t)m->tilew * R);
    s = (unsigned short *)malloc((size_t)R * nb * 2);
    for (i = 0; i < m->tiles; i++) {
        for (r = 0; r < R; r++) {
            const unsigned char *q = blk + r * stride + (size_t)(i * m->tilew / 32) * Q8_BLOCK;
            unsigned char *d = t + (size_t)(r / 4) * m->tilew * 4 + (r & 3);
            for (b = 0; b < m->tilew / 32; b++, q += Q8_BLOCK)
                for (c = 0; c < 32; c++, d += 4) *d = (unsigned char)(q[2 + c] ^ 0x80);
        }
        m->W[i] = tex_new(m->tilew, R / 4, GL_RGBA8, GL_UNSIGNED_BYTE, t);
    }
    for (r = 0; r < R; r++)
        for (b = 0; b < nb; b++) memcpy(&s[((size_t)(r / 4) * nb + b) * 4 + (r & 3)], blk + r * stride + (size_t)b * Q8_BLOCK, 2);
    m->S = tex_new(nb, R / 4, GL_RGBA16F_ARB, GL_HALF_FLOAT_ARB, s);
    m->part = tex_new(nb / Q8_NB, R / 4, GL_RGBA32F_ARB, GL_FLOAT, NULL);
    free(t); free(s);
    gl_check("q8_new");
    if (g_gl_bad) { q8_free(m); return 0; }
    return 1;
}
/* q8_watch set: note in q8_soft any pass the driver runs in software */
static int q8_watch, q8_soft;
static void q8_look(void) { if (q8_watch && !gl_on_gpu()) q8_soft = 1; }

/* column ycol of y = M x */
static void q8_mul(Q8Mat *m, Tex *x, Tex *y, int ycol) {
    int i, f = m->tilew / 32 / Q8_NB;
    glUseProgram(q8_prog);
    target(&m->part);
    bind(1, &m->S); bind(2, x);
    for (i = 0; i < m->tiles; i++) {
        bind(0, &m->W[i]);
        glUniform1f(q8_band, (float)(i * m->tilew));
        quad(i * f, 0, f, m->R / 4, (float)(i * f), 0);
        q8_look();
    }
    glUseProgram(m->red);
    target(y);
    bind(0, &m->part);
    quad(ycol, 0, 1, m->R / 4, 0, 0);
    q8_look();
}

static const char *q8_swiglu_fs =
    "#extension GL_ARB_texture_rectangle : enable\n"
    "uniform sampler2DRect G,V;void main(){vec2 p=gl_TexCoord[0].xy;vec4 g=texture2DRect(G,p);\n"
    "gl_FragColor=g/(1.0+exp(-g))*texture2DRect(V,p);}\n";
#endif
