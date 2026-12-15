#ifndef MAIN_H
#define MAIN_H

#include <stdint.h>
#include <stddef.h>

// #define DATA_DOUBLE

#ifdef DATA_DOUBLE
typedef double data_t;
#define MPI_DATA_T MPI_DOUBLE
#define SIN sin
#define COS cos
#define SQRT sqrt
#define FABS fabs
#define C(literal) (literal)
#else
typedef float data_t;
#define MPI_DATA_T MPI_FLOAT
#define SIN sinf
#define COS cosf
#define SQRT sqrtf
#define FABS fabsf
#define C(literal) (literal##f)
#endif

typedef int64_t ind_t;
#define NDIMS 3

// All the source parameters of the task
struct task_spec {
    ind_t N;    // grid size
    data_t L;   // spatial boundary
    // spatial step: h = L / N
    data_t tau; // time step
    ind_t begins[NDIMS], ends[NDIMS], lengths[NDIMS];  // bounds of process' area
    // below is for convenience
    size_t area_size;                       // allocated arrays size (in bytes)
    unsigned block_dims[3], grid_dims[3];   // kernel launch parameters
    unsigned block_dims_2d[2];              // 2d (pack/unpack) kernel launch parameters
};


/*  Data layout (with no MPI):
    X extent: N+1 elems; [0] == [N], [N] is calculated via [N-1] and [1](==[N+1]) (much sad for cache), then [0] <- [N]
    Y extent: N+1 elems; all the same as for X
    Z extent: N+1 elems; [0] and [N] are always 0

    So in X and Y both [0] and [N] use [N-1] and [1] as neighbors.

    MPI exchanges in the beginning; ordinary neighbors exchange border halos;
    for X and Y, 0th sends to last its [1], last sends its [N-1] to 0th
    Then all received data is packed into the working array.
    X extent: (ends[0] - begins[0]) + 2 elems; 0th sets received [N-1] as [-1]; last sets received [0] as [last].
    Y extent: (ends[1] - begins[1]) + 2 elems; all the same as for X
    Z extent: (ends[2] - begins[2]) + 2 elems; just send halos, no pediods
*/
#define OFFSET(x, y, z, stride_y, stride_z) ((z) + (y)*(stride_z) + (x)*(stride_z)*(stride_y))
// Element by "real" array indices
#define ELT_REAL(arr, stride_y, stride_z, x, y, z) (arr)[OFFSET((x), (y), (z), (stride_y), (stride_z))]
// Element by padded indices and strides
#define ELT(arr, lengths, x, y, z) (arr)[OFFSET((x)+1, (y)+1, (z)+1, (lengths)[1]+2, (lengths)[2]+2)]


struct diff_data_t {
    data_t max, mean;
    ind_t i_max, j_max, k_max;
};


struct time_stat {
    float copy_from_device, communication, copy_to_device, kernel, total;
};


#ifdef __cplusplus
#define EXTERN_C extern "C"
#else
#define EXTERN_C
#endif

EXTERN_C
void mpi_abort(int errcode);


// CUDA functions
EXTERN_C
void cuda_pack_x_slice(struct task_spec *task, data_t *unpacked, data_t *packed_host, data_t *packed_device, ind_t x);

EXTERN_C
void cuda_pack_y_slice(struct task_spec *task, data_t *unpacked, data_t *packed_host, data_t *packed_device, ind_t y);

EXTERN_C
void cuda_pack_z_slice(struct task_spec *task, data_t *unpacked, data_t *packed_host, data_t *packed_device, ind_t z);

EXTERN_C
void cuda_unpack_x_slice(struct task_spec *task, data_t *unpacked, data_t *packed_host, data_t *packed_device, ind_t x);

EXTERN_C
void cuda_unpack_y_slice(struct task_spec *task, data_t *unpacked, data_t *packed_host, data_t *packed_device, ind_t y);

EXTERN_C
void cuda_unpack_z_slice(struct task_spec *task, data_t *unpacked, data_t *packed_host, data_t *packed_device, ind_t z);

EXTERN_C
void cuda_compute_generic_layer(struct task_spec *task, data_t *device_cur, data_t *device_prev_next, struct time_stat *timings);

EXTERN_C
void cuda_compute_layer_t_1(struct task_spec *task, data_t *device_t_0, data_t *device_t_1, struct time_stat *timings);

EXTERN_C
void cuda_compute_layer_t_0(struct task_spec *task, data_t *device_t_0, struct time_stat *timings);

EXTERN_C
struct diff_data_t cuda_diff_with_ref(struct task_spec *task, data_t *computed, data_t *diffs_buf, int n);

EXTERN_C
void cuda_device_synchronize();

EXTERN_C
void *cuda_malloc(size_t size);

EXTERN_C
void cuda_free(void *ptr);

EXTERN_C
void *cuda_malloc_host(size_t size);

EXTERN_C
void cuda_free_host(void *ptr);

// Select a GPU on the same NUMA node
EXTERN_C
void select_gpu(int pid);

#endif // MAIN_H
