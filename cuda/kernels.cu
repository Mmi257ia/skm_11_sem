#ifndef _GNU_SOURCE
#define _GNU_SOURCE // for sched_getcpu()
#endif

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <sched.h>
#include <unistd.h>
#include <numa.h>

#include <thrust/device_ptr.h>
#include <thrust/extrema.h>

#include "main.h"

// Compute a point of the reference (analytical) function
__attribute__((always_inline, const))
__device__ static inline data_t reference(data_t Lx, data_t Ly, data_t Lz,
                                          data_t x, data_t y, data_t z, data_t t) {
    data_t pi = (data_t)M_PI;
    data_t at = pi * SQRT(C(4.0) / (Lx*Lx) + C(4.0) / (Ly*Ly) + C(1.0) / (Lz*Lz));
    return -SIN(C(2.0)*pi*x / Lx) * // sin(x + 3pi) == -sin(x)
            SIN(C(2.0)*pi*y / Ly) * // sin(x + 2pi) ==  sin(x)
            SIN(pi*z / Lz) *
           -COS(at*t);              // cos(x + pi)  == -cos(x)
}

// Parameters' notation below corresponds to elements' indices,
// with suffixes "p" and "n" stand for "-1" and "+1" respectively

// Laplace operator approximation multiplied by h^2
__attribute__((always_inline, const))
__device__ static inline data_t laplacian(data_t nijk,
                               data_t nipjk, data_t ninjk,
                               data_t nijpk, data_t nijnk,
                               data_t nijkp, data_t nijkn) {
    return nipjk + ninjk + nijpk + nijnk + nijkp + nijkn - C(6.0) * nijk;
}

// The approximation formula
__attribute__((always_inline, const))
__device__ inline static data_t the_formula(data_t tau, data_t h, data_t nijk,
                                 data_t nipjk, data_t ninjk, data_t nijpk,
                                 data_t nijnk, data_t nijkp, data_t nijkn, data_t npijk) {
    return nijk + nijk - npijk + (tau / h)*(tau / h) *
           laplacian(nijk, nipjk, ninjk, nijpk, nijnk, nijkp, nijkn);
}

// The approximation formula for the first time step
__attribute__((always_inline, const))
__device__ static inline data_t t1_formula(data_t tau, data_t h, data_t nijk,
                                data_t nipjk, data_t ninjk, data_t nijpk,
                                data_t nijnk, data_t nijkp, data_t nijkn) {
    return nijk + (tau / h)*(tau / h)/C(2.0) *
        laplacian(nijk, nipjk, ninjk, nijpk, nijnk, nijkp, nijkn);
}


// Element by padded indices and strides
#define CU_ELT(arr, lengths, xx, yy, zz) (arr)[OFFSET((xx)+1, (yy)+1, (zz)+1, (lengths).y+2, (lengths).z+2)]
// To reduce the amount of copy&paste
#define GENERIC_NEIGHBORS(arr, lengths, x, y, z, xp, yp, zp, xn, yn, zn)        \
CU_ELT((arr), (lengths), (xp), (y), (z)), CU_ELT((arr), (lengths), (xn), (y), (z)),   \
CU_ELT((arr), (lengths), (x), (yp), (z)), CU_ELT((arr), (lengths), (x), (yn), (z)),   \
CU_ELT((arr), (lengths), (x), (y), (zp)), CU_ELT((arr), (lengths), (x), (y), (zn))
#define NEIGHBORS(arr, lengths, x, y, z) \
GENERIC_NEIGHBORS((arr), (lengths), (x), (y), (z), (x)-1, (y)-1, (z)-1, (x)+1, (y)+1, (z)+1)


// CUDA secure call
#define CSC(call)  									                \
do {											                    \
	cudaError_t __res = call;							            \
	if (__res != cudaSuccess) {							            \
		fprintf(stderr, "ERROR in %s:%d. Message: %s\n",			\
				__FILE__, __LINE__, cudaGetErrorString(__res));		\
        cudaDeviceReset();                                          \
		mpi_abort(1);   						                    \
	}										                        \
} while (0)

// Block dims and grid dims that are passed as config for kernel calls are reversed,
// so thread.x corresponds to the axis that elsewhere is called Z and vice versa.
// This mess is here because Z axis is inner everywhere, but for CUDA it is natural
// to have X as the inner axis. 

__global__ void pack_x_slice_kernel(long3 lengths, data_t *unpacked, data_t *packed, ind_t x) {
    int j = blockDim.y * blockIdx.y + threadIdx.y, j_stride = gridDim.y * blockDim.y;
    int k = blockDim.x * blockIdx.x + threadIdx.x, k_stride = gridDim.x * blockDim.x;
    while (j < lengths.y) {
        while (k < lengths.z) {
            ELT_REAL(packed, 0, lengths.z, 0, j, k) = CU_ELT(unpacked, lengths, x, j, k);
            k += k_stride;
        }
        j += j_stride;
    }
}

__global__ void pack_y_slice_kernel(long3 lengths, data_t *unpacked, data_t *packed, ind_t y) {
    int i = blockDim.y * blockIdx.y + threadIdx.y, i_stride = gridDim.y * blockDim.y;
    int k = blockDim.x * blockIdx.x + threadIdx.x, k_stride = gridDim.x * blockDim.x;
    while (i < lengths.x) {
        while (k < lengths.z) {
            ELT_REAL(packed, 0, lengths.z, 0, i, k) = CU_ELT(unpacked, lengths, i, y, k);
            k += k_stride;
        }
        i += i_stride;
    }
}

__global__ void pack_z_slice_kernel(long3 lengths, data_t *unpacked, data_t *packed, ind_t z) {
    int i = blockDim.y * blockIdx.y + threadIdx.y, i_stride = gridDim.y * blockDim.y;
    int j = blockDim.x * blockIdx.x + threadIdx.x, j_stride = gridDim.x * blockDim.x;
    while (i < lengths.x) {
        while (j < lengths.y) {
            ELT_REAL(packed, 0, lengths.y, 0, i, j) = CU_ELT(unpacked, lengths, i, j, z);
            j += j_stride;
        }
        i += i_stride;
    }
}

__global__ void unpack_x_slice_kernel(long3 lengths, data_t *unpacked, data_t *packed, ind_t x) {
    int j = blockDim.y * blockIdx.y + threadIdx.y, j_stride = gridDim.y * blockDim.y;
    int k = blockDim.x * blockIdx.x + threadIdx.x, k_stride = gridDim.x * blockDim.x;
    while (j < lengths.y) {
        while (k < lengths.z) {
            CU_ELT(unpacked, lengths, x, j, k) = ELT_REAL(packed, 0, lengths.z, 0, j, k);
            k += k_stride;
        }
        j += j_stride;
    }
}

__global__ void unpack_y_slice_kernel(long3 lengths, data_t *unpacked, data_t *packed, ind_t y) {
    int i = blockDim.y * blockIdx.y + threadIdx.y, i_stride = gridDim.y * blockDim.y;
    int k = blockDim.x * blockIdx.x + threadIdx.x, k_stride = gridDim.x * blockDim.x;
    while (i < lengths.x) {
        while (k < lengths.z) {
            CU_ELT(unpacked, lengths, i, y, k) = ELT_REAL(packed, 0, lengths.z, 0, i, k);
            k += k_stride;
        }
        i += i_stride;
    }
}

__global__ void unpack_z_slice_kernel(long3 lengths, data_t *unpacked, data_t *packed, ind_t z) {
    int i = blockDim.y * blockIdx.y + threadIdx.y, i_stride = gridDim.y * blockDim.y;
    int j = blockDim.x * blockIdx.x + threadIdx.x, j_stride = gridDim.x * blockDim.x;
    while (i < lengths.x) {
        while (j < lengths.y) {
            CU_ELT(unpacked, lengths, i, j, z) = ELT_REAL(packed, 0, lengths.y, 0, i, j);
            j += j_stride;
        }
        i += i_stride;
    }
}

__global__ void compute_generic_layer_kernel(data_t L, data_t tau, data_t h, ind_t N,
                                             long3 begins, long3 lengths, data_t *cur, data_t *prev_next) {
    int i = blockDim.z * blockIdx.z + threadIdx.z, i_stride = gridDim.z * blockDim.z;
    int j = blockDim.y * blockIdx.y + threadIdx.y, j_stride = gridDim.y * blockDim.y;
    int k = blockDim.x * blockIdx.x + threadIdx.x, k_stride = gridDim.x * blockDim.x;
    while (i < lengths.x) {
        while (j < lengths.y) {
            while (k < lengths.z) {
                ind_t k_coord = begins.z + k;
                data_t value = (k_coord == 0 || k_coord == N) ? C(0.0) :
                    the_formula(
                        tau, h, CU_ELT(cur, lengths, i, j, k),
                        NEIGHBORS(cur, lengths, i, j, k),
                        CU_ELT(prev_next, lengths, i, j, k)
                    );
                CU_ELT(prev_next, lengths, i, j, k) = value;
                k += k_stride;
            }
            j += j_stride;
        }
        i += i_stride;
    }
}

__global__ void compute_layer_t_1_kernel(data_t L, data_t tau, data_t h, ind_t N,
                                         long3 begins, long3 lengths, data_t *t_1, data_t *t_0) {
    int i = blockDim.z * blockIdx.z + threadIdx.z, i_stride = gridDim.z * blockDim.z;
    int j = blockDim.y * blockIdx.y + threadIdx.y, j_stride = gridDim.y * blockDim.y;
    int k = blockDim.x * blockIdx.x + threadIdx.x, k_stride = gridDim.x * blockDim.x;
    while (i < lengths.x) {
        while (j < lengths.y) {
            while (k < lengths.z) {
                ind_t k_coord = begins.z + k;
                data_t value = (k_coord == 0 || k_coord == N) ? C(0.0) :
                    t1_formula(
                        tau, h, CU_ELT(t_0, lengths, i, j, k),
                        NEIGHBORS(t_0, lengths, i, j, k)
                    );
                CU_ELT(t_1, lengths, i, j, k) = value;
                k += k_stride;
            }
            j += j_stride;
        }
        i += i_stride;
    }
}

__global__ void compute_layer_t_0_kernel(data_t L, data_t h, long3 begins, long3 lengths, data_t *t_0) {
    int i = blockDim.z * blockIdx.z + threadIdx.z, i_stride = gridDim.z * blockDim.z;
    int j = blockDim.y * blockIdx.y + threadIdx.y, j_stride = gridDim.y * blockDim.y;
    int k = blockDim.x * blockIdx.x + threadIdx.x, k_stride = gridDim.x * blockDim.x;
    while (i < lengths.x) {
        while (j < lengths.y) {
            while (k < lengths.z) {
                ind_t i_coord = begins.x + i;
                ind_t j_coord = begins.y + j;
                ind_t k_coord = begins.z + k;
                CU_ELT(t_0, lengths, i, j, k) = reference(L, L, L, i_coord*h, j_coord*h, k_coord*h, C(0.0));
                k += k_stride;
            }
            j += j_stride;
        }
        i += i_stride;
    }
}

__global__ void diff_with_ref_kernel(data_t L, data_t tau, data_t h, ind_t N, int n,
                                     long3 begins, long3 lengths, data_t *computed, data_t *diffs) {
    int i = blockDim.z * blockIdx.z + threadIdx.z, i_stride = gridDim.z * blockDim.z;
    int j = blockDim.y * blockIdx.y + threadIdx.y, j_stride = gridDim.y * blockDim.y;
    int k = blockDim.x * blockIdx.x + threadIdx.x, k_stride = gridDim.x * blockDim.x;
    while (i < lengths.x) {
        while (j < lengths.y) {
            while (k < lengths.z) {
                ind_t i_coord = begins.x + i;
                ind_t j_coord = begins.y + j;
                ind_t k_coord = begins.z + k;
                ELT_REAL(diffs, lengths.y, lengths.z, i, j, k) = FABS(
                    CU_ELT(computed, lengths, i, j, k) -
                    reference(L, L, L, i_coord*h, j_coord*h, k_coord*h, tau*n)
                );
                k += k_stride;
            }
            j += j_stride;
        }
        i += i_stride;
    }
}


// Pack a slice along X axis into a contiguous array and copy it to the host. Async!
void cuda_pack_x_slice(struct task_spec *task, data_t *unpacked, data_t *packed_host, data_t *packed_device, ind_t x) {
    long3 lengths = {task->lengths[0], task->lengths[1], task->lengths[2]};
    dim3 block_dims(task->block_dims_2d[1], task->block_dims_2d[0]);
    dim3 grid_dims(unsigned(task->lengths[2] + block_dims.x - 1) / block_dims.x,
                   unsigned(task->lengths[1] + block_dims.y - 1) / block_dims.y);

    pack_x_slice_kernel<<<grid_dims, block_dims>>>(lengths, unpacked, packed_device, x);
    CSC(cudaMemcpyAsync(packed_host, packed_device, task->lengths[1] * task->lengths[2] * sizeof(data_t), cudaMemcpyDeviceToHost));
}

// Pack a slice along Y axis into a contiguous array and copy it to the host. Async!
void cuda_pack_y_slice(struct task_spec *task, data_t *unpacked, data_t *packed_host, data_t *packed_device, ind_t y) {
    long3 lengths = {task->lengths[0], task->lengths[1], task->lengths[2]};
    dim3 block_dims(task->block_dims_2d[1], task->block_dims_2d[0]);
    dim3 grid_dims(unsigned(task->lengths[2] + block_dims.x - 1) / block_dims.x,
                   unsigned(task->lengths[0] + block_dims.y - 1) / block_dims.y);

    pack_y_slice_kernel<<<grid_dims, block_dims>>>(lengths, unpacked, packed_device, y);
    CSC(cudaMemcpyAsync(packed_host, packed_device, task->lengths[0] * task->lengths[2] * sizeof(data_t), cudaMemcpyDeviceToHost));
}

// Pack a slice along Z axis into a contiguous array and copy it to the host. Async!
void cuda_pack_z_slice(struct task_spec *task, data_t *unpacked, data_t *packed_host, data_t *packed_device, ind_t z) {
    long3 lengths = {task->lengths[0], task->lengths[1], task->lengths[2]};
    dim3 block_dims(task->block_dims_2d[1], task->block_dims_2d[0]);
    dim3 grid_dims(unsigned(task->lengths[1] + block_dims.x - 1) / block_dims.x,
                   unsigned(task->lengths[0] + block_dims.y - 1) / block_dims.y);

    pack_z_slice_kernel<<<grid_dims, block_dims>>>(lengths, unpacked, packed_device, z);
    CSC(cudaMemcpyAsync(packed_host, packed_device, task->lengths[0] * task->lengths[1] * sizeof(data_t), cudaMemcpyDeviceToHost));
}

// Unpack a slice along X axis from a contiguous array after copying copy it to the device. Async!
void cuda_unpack_x_slice(struct task_spec *task, data_t *unpacked, data_t *packed_host, data_t *packed_device, ind_t x) {
    long3 lengths = {task->lengths[0], task->lengths[1], task->lengths[2]};
    dim3 block_dims(task->block_dims_2d[1], task->block_dims_2d[0]);
    dim3 grid_dims(unsigned(task->lengths[2] + block_dims.x - 1) / block_dims.x,
                   unsigned(task->lengths[1] + block_dims.y - 1) / block_dims.y);

    CSC(cudaMemcpyAsync(packed_device, packed_host, task->lengths[1] * task->lengths[2] * sizeof(data_t), cudaMemcpyHostToDevice));
    unpack_x_slice_kernel<<<grid_dims, block_dims>>>(lengths, unpacked, packed_device, x);
}

// Unpack a slice along Y axis from a contiguous array after copying copy it to the device. Async!
void cuda_unpack_y_slice(struct task_spec *task, data_t *unpacked, data_t *packed_host, data_t *packed_device, ind_t y) {
    long3 lengths = {task->lengths[0], task->lengths[1], task->lengths[2]};
    dim3 block_dims(task->block_dims_2d[1], task->block_dims_2d[0]);
    dim3 grid_dims(unsigned(task->lengths[2] + block_dims.x - 1) / block_dims.x,
                   unsigned(task->lengths[0] + block_dims.y - 1) / block_dims.y);

    CSC(cudaMemcpyAsync(packed_device, packed_host, task->lengths[0] * task->lengths[2] * sizeof(data_t), cudaMemcpyHostToDevice));
    unpack_y_slice_kernel<<<grid_dims, block_dims>>>(lengths, unpacked, packed_device, y);
}

// Unpack a slice along Z axis from a contiguous array after copying it to the device. Async!
void cuda_unpack_z_slice(struct task_spec *task, data_t *unpacked, data_t *packed_host, data_t *packed_device, ind_t z) {
    long3 lengths = {task->lengths[0], task->lengths[1], task->lengths[2]};
    dim3 block_dims(task->block_dims_2d[1], task->block_dims_2d[0]);
    dim3 grid_dims(unsigned(task->lengths[1] + block_dims.x - 1) / block_dims.x,
                   unsigned(task->lengths[0] + block_dims.y - 1) / block_dims.y);

    CSC(cudaMemcpyAsync(packed_device, packed_host, task->lengths[0] * task->lengths[1] * sizeof(data_t), cudaMemcpyHostToDevice));
    unpack_z_slice_kernel<<<grid_dims, block_dims>>>(lengths, unpacked, packed_device, z);
}

// Compute the second or latter time layer
void cuda_compute_generic_layer(struct task_spec *task,
                                data_t *device_cur, data_t *device_prev_next, struct time_stat *timings) {
    ind_t N = task->N;
    data_t tau = task->tau, L = task->L, h = L / N;
    long3 begins = {task->begins[0], task->begins[1], task->begins[2]},
          lengths = {task->lengths[0], task->lengths[1], task->lengths[2]};
    dim3 grid_dims(task->grid_dims[2], task->grid_dims[1], task->grid_dims[0]);
    dim3 block_dims(task->block_dims[2], task->block_dims[1], task->block_dims[0]);

    cudaEvent_t start, stop;
    CSC(cudaEventCreate(&start));
    CSC(cudaEventCreate(&stop));
    
    CSC(cudaEventRecord(start));
    compute_generic_layer_kernel<<<grid_dims, block_dims>>>(L, tau, h, N, begins, lengths, device_cur, device_prev_next);
    CSC(cudaEventRecord(stop));
    CSC(cudaEventSynchronize(stop));
    CSC(cudaGetLastError());

    CSC(cudaEventElapsedTime(&timings->kernel, start, stop));
    timings->kernel /= 1000;
    CSC(cudaEventDestroy(stop));
    CSC(cudaEventDestroy(start));
}

// Compute the first time layer. Huge copy&paste from compute_generic_layer()
void cuda_compute_layer_t_1(struct task_spec *task,
                            data_t *device_t_0, data_t *device_t_1, struct time_stat *timings) {
    ind_t N = task->N;
    data_t tau = task->tau, L = task->L, h = L / N;
    long3 begins = {task->begins[0], task->begins[1], task->begins[2]},
          lengths = {task->lengths[0], task->lengths[1], task->lengths[2]};
    dim3 grid_dims(task->grid_dims[2], task->grid_dims[1], task->grid_dims[0]);
    dim3 block_dims(task->block_dims[2], task->block_dims[1], task->block_dims[0]);

    cudaEvent_t start, stop;
    CSC(cudaEventCreate(&start));
    CSC(cudaEventCreate(&stop));

    CSC(cudaEventRecord(start));
    compute_layer_t_1_kernel<<<grid_dims, block_dims>>>(L, tau, h, N, begins, lengths, device_t_1, device_t_0);
    CSC(cudaEventRecord(stop));
    CSC(cudaEventSynchronize(stop));
    CSC(cudaGetLastError());

    CSC(cudaEventElapsedTime(&timings->kernel, start, stop));
    timings->kernel /= 1000;
    CSC(cudaEventDestroy(stop));
    CSC(cudaEventDestroy(start));
}

// Compute the zero'th time layer
void cuda_compute_layer_t_0(struct task_spec *task, data_t *device_t_0, struct time_stat *timings) {
    ind_t N = task->N;
    data_t L = task->L, h = L / N;
    long3 begins = {task->begins[0], task->begins[1], task->begins[2]},
          lengths = {task->lengths[0], task->lengths[1], task->lengths[2]};
    dim3 grid_dims(task->grid_dims[2], task->grid_dims[1], task->grid_dims[0]);
    dim3 block_dims(task->block_dims[2], task->block_dims[1], task->block_dims[0]);

    cudaEvent_t start, stop;
    CSC(cudaEventCreate(&start));
    CSC(cudaEventCreate(&stop));

    CSC(cudaEventRecord(start));
    compute_layer_t_0_kernel<<<grid_dims, block_dims>>>(L, h, begins, lengths, device_t_0);
    CSC(cudaEventRecord(stop));
    CSC(cudaEventSynchronize(stop));
    CSC(cudaGetLastError());

    CSC(cudaEventElapsedTime(&timings->kernel, start, stop));
    timings->kernel /= 1000;
    CSC(cudaEventDestroy(stop));
    CSC(cudaEventDestroy(start));
}

// returns sum in place of mean
struct diff_data_t cuda_diff_with_ref(struct task_spec *task, data_t *computed, data_t *diffs_buf, int n) {
    ind_t N = task->N;
    data_t tau = task->tau, L = task->L, h = L / N;
    long3 begins = {task->begins[0], task->begins[1], task->begins[2]},
          lengths = {task->lengths[0], task->lengths[1], task->lengths[2]};
    size_t diffs_size = task->lengths[0] * task->lengths[1] * task->lengths[2];
    dim3 grid_dims(task->grid_dims[2], task->grid_dims[1], task->grid_dims[0]);
    dim3 block_dims(task->block_dims[2], task->block_dims[1], task->block_dims[0]);

    // cudaEvent_t stop;
    // cudaEventCreate(&stop);
    diff_with_ref_kernel<<<grid_dims, block_dims>>>(L, tau, h, N, n, begins, lengths, computed, diffs_buf);
    // cudaEventRecord(stop);
    // cudaEventSynchronize(stop);
    // CSC(cudaGetLastError());

    thrust::device_ptr<data_t> diffs_ptr = thrust::device_pointer_cast(diffs_buf);
    data_t sum = thrust::reduce(diffs_ptr, diffs_ptr + diffs_size, C(0.0), thrust::plus<data_t>());
    data_t max = thrust::reduce(diffs_ptr, diffs_ptr + diffs_size, C(0.0), thrust::maximum<data_t>());

    // return sum in place of mean
    return {max, sum};
}

void cuda_device_synchronize(void) {
    CSC(cudaDeviceSynchronize());
}

void *cuda_malloc(size_t size) {
    void *res;
    CSC(cudaMalloc(&res, size));
    return res;
}

void cuda_free(void *ptr) {
    CSC(cudaFree(ptr));
}

void *cuda_malloc_host(size_t size) {
    void *res;
    CSC(cudaMallocHost(&res, size));
    return res;
}

void cuda_free_host(void *ptr) {
    CSC(cudaFreeHost(ptr));
}


// Assuming that process is pinned to a NUMA node. Returns -1 if can't determine
static int get_cpu_numa_node(void) {
    if (numa_available() < 0) {
        return -1;
    }
    int cpu = sched_getcpu();
    return cpu < 0 ? -1 : numa_node_of_cpu(cpu);
}

// Assuming that the device is pinned to a NUMA node and this is readable
// from sysfs. Returns -1 if can't determine
static int get_gpu_numa_node(int device) {
    char pci_bus_id[13];
    CSC(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), device));

    // sysfs path to GPU's NUMA node
    char path[256];
    snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/numa_node", pci_bus_id);

    FILE *f = fopen(path, "r");
    if (!f)
        return -1;

    int numa_node = -1;
    if (fscanf(f, "%d", &numa_node) != 1)
        numa_node = -1;
    fclose(f);
    return numa_node;
}

void select_gpu(int pid) {
    int cpu_numa = get_cpu_numa_node();
    int num_devices;
    CSC(cudaGetDeviceCount(&num_devices));

    int selected_gpu = -1, gpu_numa = -1;
    for (int i = 0; i < num_devices; ++i) {
        gpu_numa = get_gpu_numa_node(i);
        if (gpu_numa == cpu_numa) {
            selected_gpu = i;
            break;
        }
    }

    // Fallback: just hope that MPI rank parity will help
    if (selected_gpu == -1)
        selected_gpu = pid % num_devices;

    CSC(cudaSetDevice(selected_gpu));
    char hostname[256];
    gethostname(hostname, sizeof(hostname));
    fprintf(stderr, "pid %d, hostname %s, CPU %d, CPU NUMA node %d, GPU NUMA node %d, "
                    "selected device %d\n", pid, hostname, sched_getcpu(), cpu_numa, gpu_numa, selected_gpu);
    
    cudaError_t __res = cudaFree(0);
    if (__res != cudaSuccess) {
        fprintf(stderr, "ERROR in %s:%d. Pid %d. Message: %s\n",
                __FILE__, __LINE__, pid, cudaGetErrorString(__res));
        cudaDeviceReset();
        mpi_abort(1);
    }
}
