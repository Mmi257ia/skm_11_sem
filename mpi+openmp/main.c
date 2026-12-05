#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <omp.h>
#include <mpi.h>

#define DATA_DOUBLE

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
};

// Communication-related data
struct comm_data {
    MPI_Comm cart_comm;                 // Communicator with cartesian mapping
    int pid, processes;
    int dim_pid[NDIMS], dims[NDIMS];    // Coordinates within cart_comm and its dimensions
    data_t *send_bufs[2*NDIMS], *recv_bufs[2*NDIMS];
    int lengths[2*NDIMS];               // ...of send_bufs and recv_bufs
    MPI_Request send_reqs[2*NDIMS], recv_reqs[2*NDIMS];
};

// Do something only if pid == 0 (a variable named `pid` must be visible)
#define ONCE(a) do { if (pid == 0) {a;}; } while (0)


// Compute a point of the reference (analytical) function
__attribute__((always_inline, const))
inline data_t reference(data_t Lx, data_t Ly, data_t Lz,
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
static inline data_t laplacian(data_t nijk,
                               data_t nipjk, data_t ninjk,
                               data_t nijpk, data_t nijnk,
                               data_t nijkp, data_t nijkn) {
    return nipjk + ninjk + nijpk + nijnk + nijkp + nijkn - C(6.0) * nijk;
}

// The approximation formula
__attribute__((always_inline, const))
inline static data_t the_formula(data_t tau, data_t h, data_t nijk,
                                 data_t nipjk, data_t ninjk, data_t nijpk,
                                 data_t nijnk, data_t nijkp, data_t nijkn, data_t npijk) {
    return nijk + nijk - npijk + (tau / h)*(tau / h) *
           laplacian(nijk, nipjk, ninjk, nijpk, nijnk, nijkp, nijkn);
}

// The approximation formula for the first time step
__attribute__((always_inline, const))
static inline data_t t1_formula(data_t tau, data_t h, data_t nijk,
                                data_t nipjk, data_t ninjk, data_t nijpk,
                                data_t nijnk, data_t nijkp, data_t nijkn) {
    return nijk + (tau / h)*(tau / h)/C(2.0) *
        laplacian(nijk, nipjk, ninjk, nijpk, nijnk, nijkp, nijkn);
}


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

// To reduce the amount of copy&paste
#define GENERIC_NEIGHBORS(arr, lengths, x, y, z, xp, yp, zp, xn, yn, zn)        \
ELT((arr), (lengths), (xp), (y), (z)), ELT((arr), (lengths), (xn), (y), (z)),   \
ELT((arr), (lengths), (x), (yp), (z)), ELT((arr), (lengths), (x), (yn), (z)),   \
ELT((arr), (lengths), (x), (y), (zp)), ELT((arr), (lengths), (x), (y), (zn))
#define NEIGHBORS(arr, lengths, x, y, z) \
GENERIC_NEIGHBORS((arr), (lengths), (x), (y), (z), (x)-1, (y)-1, (z)-1, (x)+1, (y)+1, (z)+1)


// Send/receive all the data to/from neighbors
void send_recv_neighbors_data(struct task_spec *task, struct comm_data *comm_data) {
    int neighbors_pids[2*NDIMS];
    for (int i = 0; i < NDIMS; ++i)
        MPI_Cart_shift(comm_data->cart_comm, i, 1, &neighbors_pids[2*i], &neighbors_pids[2*i + 1]);

#ifndef ISENDRECV
    for (int i = 0; i < 2*NDIMS; ++i) {
        MPI_Isend(comm_data->send_bufs[i], comm_data->lengths[i], MPI_DATA_T,
                  neighbors_pids[i], i, comm_data->cart_comm, &comm_data->send_reqs[i]);
        int recv_tag = (i / 2) * 2 + (1 - i % 2); // 012345 -> 103254
        MPI_Irecv(comm_data->recv_bufs[i], comm_data->lengths[i], MPI_DATA_T,
                  neighbors_pids[i], recv_tag, comm_data->cart_comm, &comm_data->recv_reqs[i]);
    }
    MPI_Waitall(2*NDIMS, comm_data->send_reqs, MPI_STATUSES_IGNORE);
    MPI_Waitall(2*NDIMS, comm_data->recv_reqs, MPI_STATUSES_IGNORE);
#else
    // Possible implementation with Isendrecv
    for (int i = 0; i < 2*NDIMS; ++i) {
        int recv_tag = (i / 2)*2 + (1 - i % 2);
#ifdef REPLACE
        // This also needs work with aliasing recv_bufs with send_bufs
        MPI_Isendrecv_replace(comm_data->send_bufs[i], comm_data->lengths[i], MPI_DATA_T,
                              neighbors_pids[i], i, neighbors_pids[i], recv_tag, comm_data->cart_comm, &comm_data->send_reqs[i]);
#else
        MPI_Isendrecv(comm_data->send_bufs[i], comm_data->lengths[i], MPI_DATA_T, neighbors_pids[i], i,
                      comm_data->recv_bufs[i], comm_data->lengths[i], MPI_DATA_T, neighbors_pids[recv_tag], recv_tag,
                      comm_data->cart_comm, &comm_data->send_reqs[i]);
#endif
    }
    MPI_Waitall(2*NDIMS, comm_data->send_reqs, MPI_STATUSES_IGNORE);
#endif
}

// Pack a slice along X axis into a contiguous array
static inline void pack_x_slice(struct task_spec *task, data_t *unpacked, data_t *packed, ind_t x) {
    #pragma omp parallel for
    for (ind_t j = 0; j < task->lengths[1]; ++j) {
        for (ind_t k = 0; k < task->lengths[2]; ++k) {
            ELT_REAL(packed, 0, task->lengths[2], 0, j, k) = ELT(unpacked, task->lengths, x, j, k);
        }
    }
}

// Pack a slice along Y axis into a contiguous array
static inline void pack_y_slice(struct task_spec *task, data_t *unpacked, data_t *packed, ind_t y) {
    #pragma omp parallel for
    for (ind_t i = 0; i < task->lengths[0]; ++i) {
        for (ind_t k = 0; k < task->lengths[2]; ++k) {
            ELT_REAL(packed, 0, task->lengths[2], 0, i, k) = ELT(unpacked, task->lengths, i, y, k);
        }
    }
}

// Pack a slice along Z axis into a contiguous array
static inline void pack_z_slice(struct task_spec *task, data_t *unpacked, data_t *packed, ind_t z) {
    #pragma omp parallel for
    for (ind_t i = 0; i < task->lengths[0]; ++i) {
        for (ind_t j = 0; j < task->lengths[1]; ++j) {
            ELT_REAL(packed, 0, task->lengths[1], 0, i, j) = ELT(unpacked, task->lengths, i, j, z);
        }
    }
}

// Unpack a slice along X axis from a contiguous array
static inline void unpack_x_slice(struct task_spec *task, data_t *unpacked, data_t *packed, ind_t x) {
    #pragma omp parallel for
    for (ind_t j = 0; j < task->lengths[1]; ++j) {
        for (ind_t k = 0; k < task->lengths[2]; ++k) {
            ELT(unpacked, task->lengths, x, j, k) = ELT_REAL(packed, 0, task->lengths[2], 0, j, k);
        }
    }
}

// Unpack a slice along Y axis from a contiguous array
static inline void unpack_y_slice(struct task_spec *task, data_t *unpacked, data_t *packed, ind_t y) {
    #pragma omp parallel for
    for (ind_t i = 0; i < task->lengths[0]; ++i) {
        for (ind_t k = 0; k < task->lengths[2]; ++k) {
            ELT(unpacked, task->lengths, i, y, k) = ELT_REAL(packed, 0, task->lengths[2], 0, i, k);
        }
    }
}

// Unpack a slice along Z axis from a contiguous array
static inline void unpack_z_slice(struct task_spec *task, data_t *unpacked, data_t *packed, ind_t z) {
    #pragma omp parallel for
    for (ind_t i = 0; i < task->lengths[0]; ++i) {
        for (ind_t j = 0; j < task->lengths[1]; ++j) {
            ELT(unpacked, task->lengths, i, j, z) = ELT_REAL(packed, 0, task->lengths[1], 0, i, j);
        }
    }
}

// Pack all the interface slices to contiguous arrays, ready to be sent
void pack_data_to_send(struct task_spec *task, struct comm_data *comm_data, data_t *buf) {
    // Lower X interface: [0, :, :] (or [1, :, :] for 0th)
    pack_x_slice(task, buf, comm_data->send_bufs[0], comm_data->dim_pid[0] == 0 ? 1 : 0);
    // Upper X interface: [N, :, :] (or [N-1, :, :] for last)
    pack_x_slice(task, buf, comm_data->send_bufs[1], task->lengths[0] - (comm_data->dim_pid[0] == comm_data->dims[0] - 1 ? 2 : 1));
    // Lower Y interface: [:, 0, :] (or [:, 1, :] for 0th)
    pack_y_slice(task, buf, comm_data->send_bufs[2], comm_data->dim_pid[1] == 0 ? 1 : 0);
    // Upper Y interface: [:, N, :] (or [:, N-1, :] for last)
    pack_y_slice(task, buf, comm_data->send_bufs[3], task->lengths[1] - (comm_data->dim_pid[1] == comm_data->dims[1] - 1 ? 2 : 1));
    // Lower Z interface: [:, :, 0] (0th won't send)
    if (comm_data->dim_pid[2] != 0)
        pack_z_slice(task, buf, comm_data->send_bufs[4], 0);
    // Upper Z interface: [:, :, N] (last won't send)
    if (comm_data->dim_pid[2] != comm_data->dims[2] - 1)
        pack_z_slice(task, buf, comm_data->send_bufs[5], task->lengths[2] - 1);
}

// Unpack all the received halo slices from contiguous arrays
void unpack_data_from_recv(struct task_spec *task, struct comm_data *comm_data, data_t *buf) {
    // Lower X halo: [-1, :, :]
    unpack_x_slice(task, buf, comm_data->recv_bufs[0], -1);
    // Upper X halo: [N+1, :, :]
    unpack_x_slice(task, buf, comm_data->recv_bufs[1], task->lengths[0]);
    // Lower Y halo: [:, -1, :]
    unpack_y_slice(task, buf, comm_data->recv_bufs[2], -1);
    // Upper Y halo: [:, N+1, :]
    unpack_y_slice(task, buf, comm_data->recv_bufs[3], task->lengths[1]);
    // Lower Z halo: [:, :, -1] (0th didn't recv)
    if (comm_data->dim_pid[2] != 0)
        unpack_z_slice(task, buf, comm_data->recv_bufs[4], -1);
    // Upper Z halo: [:, :, N+1] (last didn't recv)
    if (comm_data->dim_pid[2] != comm_data->dims[2] - 1)
        unpack_z_slice(task, buf, comm_data->recv_bufs[5], task->lengths[2]);
}

// Perform all the communication between neighbors
void do_communication(struct task_spec *task, struct comm_data *comm_data, data_t *buf) {
    pack_data_to_send(task, comm_data, buf);
    send_recv_neighbors_data(task, comm_data);
    unpack_data_from_recv(task, comm_data, buf);
}


// Compute the second or latter time layer
void compute_generic_layer(struct task_spec *task, struct comm_data *comm_data, data_t *next, data_t *cur, data_t *prev) {
    ind_t N = task->N;
    data_t tau = task->tau, L = task->L, h = L / N;
    ind_t *begins = task->begins, *lengths = task->lengths;

    do_communication(task, comm_data, cur);

    #pragma omp parallel for collapse(2)
    for (ind_t i = 0; i < lengths[0]; ++i) {
        for (ind_t j = 0; j < lengths[1]; ++j) {
            for (ind_t k = 0; k < lengths[2]; ++k) {
                ind_t k_coord = begins[2] + k;
                data_t value = (k_coord == 0 || k_coord == N) ? C(0.0) :
                    the_formula(
                        tau, h, ELT(cur, lengths, i, j, k),
                        NEIGHBORS(cur, lengths, i, j, k),
                        ELT(prev, lengths, i, j, k)
                    );
                ELT(next, lengths, i, j, k) = value;
            }
        }
    }
}

// Compute the first time layer. Huge copy&paste from compute_generic_layer()
void compute_layer_t_1(struct task_spec *task, struct comm_data *comm_data, data_t *t_1, data_t *t_0) {
    ind_t N = task->N;
    data_t tau = task->tau, L = task->L, h = L / N;
    ind_t *begins = task->begins, *lengths = task->lengths;

    do_communication(task, comm_data, t_0);

    #pragma omp parallel for collapse(2)
    for (ind_t i = 0; i < lengths[0]; ++i) {
        for (ind_t j = 0; j < lengths[1]; ++j) {
            for (ind_t k = 0; k < lengths[2]; ++k) {
                ind_t k_coord = begins[2] + k;
                data_t value = (k_coord == 0 || k_coord == N) ? C(0.0) :
                    t1_formula(
                        tau, h, ELT(t_0, lengths, i, j, k),
                        NEIGHBORS(t_0, lengths, i, j, k)
                    );
                ELT(t_1, lengths, i, j, k) = value;
            }
        }
    }
}

// Compute the zero'th time layer
void compute_layer_t_0(struct task_spec *task, data_t *t_0) {
    ind_t N = task->N;
    data_t L = task->L, h = L / N;
    ind_t *begins = task->begins, *lengths = task->lengths;

    #pragma omp parallel for collapse(2)
    for (ind_t i = 0; i < lengths[0]; ++i) {
        for (ind_t j = 0; j < lengths[1]; ++j) {
            for (ind_t k = 0; k < lengths[2]; ++k) {
                ind_t i_coord = begins[0] + i;
                ind_t j_coord = begins[1] + j;
                ind_t k_coord = begins[2] + k;
                ELT(t_0, lengths, i, j, k) = reference(L, L, L, i_coord*h, j_coord*h, k_coord*h, C(0.0));
            }
        }
    }
}

// Compute the k'th time layer. Assuming Lx == Ly == Lz == L
void compute_layer(struct task_spec *task, struct comm_data *comm_data, int n, data_t *next, data_t *cur, data_t *prev) {
    if (n == 0)
        compute_layer_t_0(task, next);
    else if (n == 1)
        compute_layer_t_1(task, comm_data, next, cur);
    else
        compute_generic_layer(task, comm_data, next, cur, prev);
    MPI_Barrier(comm_data->cart_comm);
}


struct diff_data_t {
    data_t max, mean;
    ind_t i_max, j_max, k_max;
};

// Compute the difference between a step's results and reference
struct diff_data_t diff_with_ref(struct task_spec *task, struct comm_data *comm_data, data_t *computed, int n) {
    ind_t N = task->N;
    ind_t *begins = task->begins, *lengths = task->lengths;
    data_t L = task->L, tau = task->tau, h = L / N;

    struct diff_data_t res = {.max = 0.0, .mean = 0.0};
    data_t max = 0.0, sum = 0.0;
    #pragma omp parallel for reduction(max:max) reduction(+:sum) collapse(2)
    for (ind_t i = 0; i < lengths[0]; ++i) {
        ind_t i_coord = begins[0] + i;
        for (ind_t j = 0; j < lengths[1]; ++j) {
            ind_t j_coord = begins[1] + j;
            for (ind_t k = 0; k < lengths[2]; ++k) {
                ind_t k_coord = begins[2] + k;
                data_t diff = FABS(
                    ELT(computed, lengths, i, j, k) -
                    reference(L, L, L, i_coord*h, j_coord*h, k_coord*h, tau*n)
                );
                sum += diff;
                if (diff > max)
                    max = diff;
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &max, 1, MPI_DATA_T, MPI_MAX, comm_data->cart_comm);
    MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DATA_T, MPI_SUM, comm_data->cart_comm);
    res.max = max;
    res.mean = sum / ((N+1)*(N+1)*(N+1));
    return res;
}


int parse_argv(struct task_spec *task, int *K, bool *json, int argc, char *argv[], int pid) {
    if (argc != 5 && argc != 6) {
        ONCE(fprintf(stderr, "Usage: %s <N> <L> <tau> <K> [json]\n  L may be a float-point number or \"pi\"\n", argv[0]));
        return 1;
    }
    task->N = atol(argv[1]);
    if (!strcmp(argv[2], "pi"))
        task->L = M_PI;
    else
        task->L = atof(argv[2]);
    task->tau = atof(argv[3]);
    *K = atoi(argv[4]);
    *json = argc >= 6 && !strcmp(argv[5], "json");
    return 0;
}

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);
    int pid, processes;
    // is needed since parse_argv() uses ONCE macro which uses pid
    MPI_Comm_rank(MPI_COMM_WORLD, &pid);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    struct task_spec task;
    int K; // number of time steps (minus 1)
    bool json;
    if (parse_argv(&task, &K, &json, argc, argv, pid)) {
        MPI_Finalize();
        return 1;
    }

    // Prepare the communication-related data
    struct comm_data comm_data;
    for (int i = 0; i < NDIMS; ++i)
        comm_data.dims[i] = 0;
    MPI_Dims_create(processes, NDIMS, comm_data.dims);
    int periods[NDIMS] = {true, true, false};
    MPI_Cart_create(MPI_COMM_WORLD, NDIMS, comm_data.dims, periods, true, &comm_data.cart_comm);
    MPI_Comm_size(comm_data.cart_comm, &comm_data.processes);
    MPI_Comm_rank(comm_data.cart_comm, &comm_data.pid);
    pid = comm_data.pid;
    MPI_Cart_coords(comm_data.cart_comm, comm_data.pid, NDIMS, comm_data.dim_pid);
    for (int i = 0; i < NDIMS; ++i) {
        task.begins[i] = round(((float)(task.N + 1) / (comm_data.dims[i])) * comm_data.dim_pid[i]);
        task.ends[i] = round(((float)(task.N + 1) / (comm_data.dims[i])) * (comm_data.dim_pid[i] + 1));
        task.lengths[i] = task.ends[i] - task.begins[i];
    }
    for (int i = 0; i < NDIMS; ++i) {
        ind_t length = 1;
        for (int j = 0; j < NDIMS; ++j) {
            if (j != i)
                length *= task.lengths[j];
        }
        comm_data.lengths[2*i] = comm_data.lengths[2*i + 1] = length;
        comm_data.send_bufs[2*i + 0] = malloc(length * sizeof(data_t));
        comm_data.send_bufs[2*i + 1] = malloc(length * sizeof(data_t));
        comm_data.recv_bufs[2*i + 0] = malloc(length * sizeof(data_t));
        comm_data.recv_bufs[2*i + 1] = malloc(length * sizeof(data_t));
    }

    // Since calculation of the i,j,k,(t+1) element uses only i,j,k from (t-1)'th layer,
    // we can just write the "next" layer (t+1) in place of "prev" (t-1).
    data_t *arrays[2];
    arrays[0] = malloc((task.lengths[0]+2) * (task.lengths[1]+2) * (task.lengths[2]+2) * sizeof(data_t));
    arrays[1] = malloc((task.lengths[0]+2) * (task.lengths[1]+2) * (task.lengths[2]+2) * sizeof(data_t));

    if (json)
        ONCE(printf("{\"processes\": %d, \"threads\": %d, \"N\": %lu, \"L\": %lf, \"tau\": %lf, \"measurements\": [\n",
                    processes, omp_get_max_threads(), task.N, task.L, task.tau));
    double total_time = 0.0, first_two_steps_time = 0.0;
    for (int n = 0; n <= K; ++n) {
        int next_prev_ind = n % 2;
        double layer_start = omp_get_wtime();
        compute_layer(&task, &comm_data, n, arrays[next_prev_ind], arrays[1 - next_prev_ind], arrays[next_prev_ind]);
        double layer_time = omp_get_wtime() - layer_start;
        struct diff_data_t diff = diff_with_ref(&task, &comm_data, arrays[next_prev_ind], n);
        if (!json) {
            if (n < 2)
                first_two_steps_time += layer_time;
            total_time += layer_time;
            ONCE(printf("step #%d: time = %lf, max diff = %.2le; mean diff = %.2le\n", n, layer_time, diff.max, diff.mean));
        } else
            ONCE(printf("\t{\"time\": %lf, \"diff\": %.2le}%s\n", layer_time, diff.max, n == K ? "" : ","));
    }
    if (json)
        ONCE(printf("]}\n"));
    else
        ONCE(printf("Total time: %lf sec, per time layer: %lf sec, w/out 0'th and 1'st steps: %lf sec\n",
                    total_time, total_time / (K+1), (total_time - first_two_steps_time) / (K > 1 ? K - 1 : 1)));

    free(arrays[1]);
    free(arrays[0]);

    for (int i = 0; i < 2*NDIMS; ++i) {
        free(comm_data.send_bufs[i]);
        free(comm_data.recv_bufs[i]);
    }

    MPI_Comm_free(&comm_data.cart_comm);
    MPI_Finalize();
    return 0;
}
