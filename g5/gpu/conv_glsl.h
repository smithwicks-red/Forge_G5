/* conv_glsl.h - 3x3 convolution as a fragment shader, for GeForce 6/7 and
 * Radeon X1000 class cards. Activations: RGBA16F atlas, 4 tiles per row, each
 * tile (w+2)x(h+2) with a zero border. Weights: uniforms, 36 vec4 per input tile.
 * G = input tiles handled per pass. Small G keeps within the X1900's 512
 * instructions and 256 constants; G=16 needs the GeForce's longer programs. */
#ifndef CONV_GLSL_H
#define CONV_GLSL_H

/* up: read the input through a 2x nearest upsample. relu: max(x,0) on read. */
static char *conv_src(int G, int up, int relu) {
    Str b = { 0 };
    int g, t, k = 0;
    sp(&b, "#extension GL_ARB_texture_rectangle : enable\n"
           "uniform sampler2DRect A;uniform vec4 W[%d];uniform vec2 O[%d];uniform vec4 B;\n"
           "void main(){vec2 p=gl_TexCoord[0].xy;vec4 s=B;vec4 t;vec2 q;\n", 36 * G, G);
    for (g = 0; g < G; g++)
        for (t = 0; t < 9; t++, k += 4) {
            int dx = t % 3 - 1, dy = t / 3 - 1;
            if (up) sp(&b, "q=floor((p+vec2(%d.0,%d.0))*0.5)+0.5+O[%d];\n", dx, dy, g);
            else    sp(&b, "q=p+vec2(%d.0,%d.0)+O[%d];\n", dx, dy, g);
            sp(&b, relu ? "t=max(texture2DRect(A,q),0.0);" : "t=texture2DRect(A,q);");
            sp(&b, "s+=t.x*W[%d];s+=t.y*W[%d];s+=t.z*W[%d];s+=t.w*W[%d];\n", k, k + 1, k + 2, k + 3);
        }
    sp(&b, "gl_FragColor=s;}\n");
    return b.s;
}

/* dst = conv(src) (+ whatever dst holds if clear == 0). w,h = output size.
 * ng/no = input/output tiles. wt[out][in][3][3] with 4*no x 4*ng channels,
 * bias[4*no] or NULL. up: source tiles are half size (same flag as conv_src). */
static void conv_run(GLuint p, int G, Tex *src, Tex *dst, int w, int h, int ng, int no,
                     const float *wt, const float *bias, int up, int clear) {
    int sw = (up ? w / 2 : w) + 2, sh = (up ? h / 2 : h) + 2;
    int o, g, k, t, c, l;
    static float W[36 * 16 * 4];
    float O[32];
    GLint uW = U(p, "W[0]"), uO = U(p, "O[0]"), uB = U(p, "B");
    if (uW < 0) uW = U(p, "W");
    if (uO < 0) uO = U(p, "O");
    glUseProgram(p);
    target(dst);
    bind(0, src);
    glUniform1i(U(p, "A"), 0);
    if (clear) { glClearColor(0, 0, 0, 0); glClear(GL_COLOR_BUFFER_BIT); }
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    for (o = 0; o < no; o++)
        for (g = 0; g < ng; g += G) {
            for (k = 0; k < G; k++) {
                int gi = g + k;
                O[2 * k] = (float)(gi % 4 * sw + 1);
                O[2 * k + 1] = (float)(gi / 4 * sh + 1);
                for (t = 0; t < 9; t++)
                    for (c = 0; c < 4; c++)
                        for (l = 0; l < 4; l++)
                            W[((k * 9 + t) * 4 + c) * 4 + l] =
                                gi < ng ? wt[((size_t)(o * 4 + l) * (ng * 4) + gi * 4 + c) * 9 + t] : 0.0f;
            }
            glUniform4fv(uW, 36 * G, W);
            glUniform2fv(uO, G, O);
            if (bias && g == 0) glUniform4fv(uB, 1, bias + 4 * o);
            else glUniform4f(uB, 0, 0, 0, 0);
            quad(o % 4 * (w + 2) + 1, o / 4 * (h + 2) + 1, w, h, 0, 0);
        }
    glDisable(GL_BLEND);
}
#endif
