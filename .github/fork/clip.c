// Writes a Y4M clip with a moving textured background, a moving subject and noise, or a screen-like one with text and
// scrolling: clip FILE WIDTH HEIGHT FRAMES DEPTH SCREEN
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint32_t hash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    return x ^ (x >> 16);
}

static int noise(int x, int y, int seed, int range) {
    return (int)(hash((uint32_t)x * 73856093U ^ (uint32_t)y * 19349663U ^ (uint32_t)seed) % (uint32_t)range);
}

static int camera(int x, int y, int n, int w, int h) {
    const double dx = (x - w * (0.5 + 0.2 * sin(n * 0.1))) / (w * 0.18), dy = (y - h * 0.55) / (h * 0.35);
    const int    in = dx * dx + dy * dy < 1, px = in ? x - n : x + 3 * n, py = in ? y : y + n / 2;
    return 118 + in * 25 + (int)(24 * sin(px * 0.021) + 20 * cos(py * 0.027)) + noise(px >> 3, py >> 3, 5, 9) - 5 +
        noise(x + y * w, n, 9, 3);
}

static int screen(int x, int y, int n) {
    const int line = y + 2 * n;
    return line % 14 < 9 && x % 9 < 6 && noise(x / 9, line / 14, 1, 5) && noise(x, line, 3, 2) ? 25 : 235;
}

int main(int argc, char** argv) {
    if (argc != 7) {
        return 1;
    }
    FILE*     f = fopen(argv[1], "wb");
    const int w = atoi(argv[2]), h = atoi(argv[3]), frames = atoi(argv[4]), depth = atoi(argv[5]), text = atoi(argv[6]);
    if (!f) {
        return 1;
    }
    fprintf(f, "YUV4MPEG2 W%d H%d F30:1 Ip A1:1 C420%s\n", w, h, depth == 10 ? "p10" : "jpeg");
    for (int n = 0; n < frames; n++) {
        fprintf(f, "FRAME\n");
        for (int p = 0; p < 3; p++) {
            for (int y = 0; y < (p ? h / 2 : h); y++) {
                for (int x = 0; x < (p ? w / 2 : w); x++) {
                    int v = p ? 128 + (text ? 0 : (camera(2 * x, 2 * y, n, w, h) - 118) / (p == 1 ? 4 : -3))
                              : text ? screen(x, y, n) : camera(x, y, n, w, h);
                    v     = v < 0 ? 0 : v > 255 ? 255 : v;
                    if (depth == 10) {
                        v = v * 4 + noise(x, y, n + 77, 4);
                        fputc(v & 255, f);
                        v >>= 8;
                    }
                    fputc(v, f);
                }
            }
        }
    }
    return fclose(f) != 0;
}
