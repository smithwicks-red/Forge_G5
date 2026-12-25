/* chip_check.c - compile every probe shader with Mesa's real GeForce 7 (NV47)
 * and Radeon X1900 (R580) compilers, on a PC with no such card. See README. */
#define main probe_main
#include "gpu_probe.c"
#undef main
static void one(const char *nm, const char *src) {
    int i;
    unsigned char px[4];
    Tex o = tex_new(64, 64, GL_RGBA8, GL_UNSIGNED_BYTE, NULL), t = tex_new(64, 64, GL_RGBA8, GL_UNSIGNED_BYTE, NULL);
    GLuint p;
    fprintf(stderr, "SHADER %s\n", nm);
    p = program(nm, src);
    if (p) {
        glUseProgram(p); target(&o);
        for (i = 0; i < 3; i++) bind(i, &t);
        quad(0, 0, 64, 64, 0, 0);
        if (glGetError()) fprintf(stderr, "DRAW ERROR %s\n", nm);
        readback(&o, 0, 0, 1, 1, GL_UNSIGNED_BYTE, px);
    }
}
int main(void) {
    int g;
    char nm[32];
    gl_open();
    printf("%s\n", glGetString(GL_RENDERER));
    one("q8_matvec", q8_src());
    one("swiglu", q8_swiglu_fs);
    one("reduce14", q8_reduce_src(14));
    one("reduce76", q8_reduce_src(76));
    for (g = 1; g <= 16; g *= 2) {
        sprintf(nm, "conv_G%d", g); one(nm, conv_src(g, 0, 1));
        sprintf(nm, "conv_up_G%d", g); one(nm, conv_src(g, 1, 1));
    }
    one("conv_in", conv_src(1, 0, 0));
    one("conv_raw_G4", conv_src(4, 0, 0));
    return 0;
}
