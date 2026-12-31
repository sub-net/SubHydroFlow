/*
 * SubHydroFlow C99 FFI header
 * Copyright (c) 2026 Sub-Net e.U. and SubHydroFlow contributors
 * License: MITNC-1.1 (see LICENSE)
 */

#ifndef SUB_HYDROFLOW_H
#define SUB_HYDROFLOW_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_HYDROFLOW_VERSION_MAJOR 0
#define SUB_HYDROFLOW_VERSION_MINOR 1
#define SUB_HYDROFLOW_VERSION_PATCH 0
#define SUB_HYDROFLOW_VERSION_STRING "0.1.0"

#define SUB_HYDROFLOW_OK 0
#define SUB_HYDROFLOW_ERR_NULL -1
#define SUB_HYDROFLOW_ERR_ARG -2
#define SUB_HYDROFLOW_ERR_CODEC -3
#define SUB_HYDROFLOW_ERR_MATH -4
#define SUB_HYDROFLOW_ERR_PANIC -5

typedef struct SubHydroGridDesc {
    uint32_t width;
    uint32_t height;
    double origin_x_m;
    double origin_y_m;
    float cell_size_x_m;
    float cell_size_y_m;
    uint32_t nodata_bits;
} SubHydroGridDesc;

typedef struct SubHydroBuffer {
    uint8_t *data;
    size_t len;
} SubHydroBuffer;

typedef struct SubHydroHeaderInfo {
    uint32_t width;
    uint32_t height;
    uint32_t layer_count;
    uint32_t frame_count;
    uint64_t payload_len;
} SubHydroHeaderInfo;

/* All pointers must be aligned. Inputs remain readable and immutable during
 * the call. Each array occupies one allocation. DEM/bed lengths count floats
 * and must equal width * height. Non-NULL initial_depth_m supplies dem_len
 * doubles. Decode length counts bytes. Output points to one writable object
 * disjoint from inputs. Free each successful buffer exactly once, unchanged,
 * after all readers finish. Version and thread-local error strings are borrowed.
 */
const char *sub_hydroflow_version(void);
int32_t sub_hydroflow_error_code(void);
const char *sub_hydroflow_error(void);
void sub_hydroflow_free(SubHydroBuffer buf);

int32_t sub_hydroflow_drain(
    const SubHydroGridDesc *desc,
    const float *dem,
    size_t dem_len,
    float epsilon_m,
    SubHydroBuffer *out_shf1);

int32_t sub_hydroflow_swe(
    const SubHydroGridDesc *desc,
    const float *dem,
    size_t dem_len,
    const double *initial_depth_m,
    double duration_s,
    double manning_n,
    int32_t closed_walls,
    SubHydroBuffer *out_shf1);

int32_t sub_hydroflow_microclimate(
    const SubHydroGridDesc *desc,
    const float *dem,
    size_t dem_len,
    double latitude_deg,
    double max_horizon_m,
    SubHydroBuffer *out_shf1);

int32_t sub_hydroflow_river(
    const SubHydroGridDesc *desc,
    const float *bed,
    size_t bed_len,
    float discharge_scale,
    SubHydroBuffer *out_shf1);

int32_t sub_hydroflow_eikonal(
    const SubHydroGridDesc *desc,
    const float *bed,
    size_t bed_len,
    float water_level_m,
    float wavelength_m,
    SubHydroBuffer *out_shf1);

int32_t sub_hydroflow_decode_shf1(
    const uint8_t *bytes,
    size_t len,
    SubHydroHeaderInfo *out_info);

#ifdef __cplusplus
}
#endif

#endif /* SUB_HYDROFLOW_H */
