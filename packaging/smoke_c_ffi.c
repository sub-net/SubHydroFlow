#include "sub_hydroflow.h"

#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const unsigned int w = 16;
    const unsigned int h = 16;
    const size_t n = (size_t)w * (size_t)h;
    float dem[256];
    double init_h[256];
    for (size_t i = 0; i < n; ++i) {
        dem[i] = 10.0f;
        init_h[i] = 0.5;
    }
    dem[8 * w + 8] = 8.0f;

    SubHydroGridDesc desc;
    desc.width = w;
    desc.height = h;
    desc.origin_x_m = 0.0;
    desc.origin_y_m = 16.0;
    desc.cell_size_x_m = 1.0f;
    desc.cell_size_y_m = 1.0f;
    desc.nodata_bits = 0x7FC00000U;

    const char *ver = sub_hydroflow_version();
    if (!ver || ver[0] == '\0') {
        fprintf(stderr, "invalid version\n");
        return 1;
    }

    SubHydroBuffer out = { NULL, 0 };
    if (sub_hydroflow_drain(&desc, dem, n, 0.0f, &out) != SUB_HYDROFLOW_OK) {
        fprintf(stderr, "drain failed: %s\n", sub_hydroflow_error());
        return 1;
    }
    SubHydroHeaderInfo info;
    if (sub_hydroflow_decode_shf1(out.data, out.len, &info) != SUB_HYDROFLOW_OK) {
        fprintf(stderr, "decode drain failed: %s\n", sub_hydroflow_error());
        sub_hydroflow_free(out);
        return 1;
    }
    if (info.width != w || info.height != h || info.layer_count != 2) {
        fprintf(stderr, "unexpected drain header\n");
        sub_hydroflow_free(out);
        return 1;
    }
    sub_hydroflow_free(out);

    out.data = NULL;
    out.len = 0;
    if (sub_hydroflow_swe(&desc, dem, n, init_h, 1.0, 0.03, 1, &out) != SUB_HYDROFLOW_OK) {
        fprintf(stderr, "swe failed: %s\n", sub_hydroflow_error());
        return 1;
    }
    sub_hydroflow_free(out);

    out.data = NULL;
    out.len = 0;
    if (sub_hydroflow_microclimate(&desc, dem, n, 45.0, 20.0, &out) != SUB_HYDROFLOW_OK) {
        fprintf(stderr, "microclimate failed: %s\n", sub_hydroflow_error());
        return 1;
    }
    sub_hydroflow_free(out);

    out.data = NULL;
    out.len = 0;
    if (sub_hydroflow_river(&desc, dem, n, 1.0f, &out) != SUB_HYDROFLOW_OK) {
        fprintf(stderr, "river failed: %s\n", sub_hydroflow_error());
        return 1;
    }
    sub_hydroflow_free(out);

    out.data = NULL;
    out.len = 0;
    if (sub_hydroflow_eikonal(&desc, dem, n, 12.0f, 26.0f, &out) != SUB_HYDROFLOW_OK) {
        fprintf(stderr, "eikonal failed: %s\n", sub_hydroflow_error());
        return 1;
    }
    sub_hydroflow_free(out);

    printf("smoke_c_ffi: OK (version %s)\n", ver);
    return 0;
}
