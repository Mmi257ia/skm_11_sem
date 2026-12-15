#include <stdbool.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <math.h>
#include <mpi.h>

#include "main.h"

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
    for (ind_t j = 0; j < task->lengths[1]; ++j) {
        for (ind_t k = 0; k < task->lengths[2]; ++k) {
            ELT_REAL(packed, 0, task->lengths[2], 0, j, k) = ELT(unpacked, task->lengths, x, j, k);
        }
    }
}

// Pack a slice along Y axis into a contiguous array
static inline void pack_y_slice(struct task_spec *task, data_t *unpacked, data_t *packed, ind_t y) {
    for (ind_t i = 0; i < task->lengths[0]; ++i) {
        for (ind_t k = 0; k < task->lengths[2]; ++k) {
            ELT_REAL(packed, 0, task->lengths[2], 0, i, k) = ELT(unpacked, task->lengths, i, y, k);
        }
    }
}

// Pack a slice along Z axis into a contiguous array
static inline void pack_z_slice(struct task_spec *task, data_t *unpacked, data_t *packed, ind_t z) {
    for (ind_t i = 0; i < task->lengths[0]; ++i) {
        for (ind_t j = 0; j < task->lengths[1]; ++j) {
            ELT_REAL(packed, 0, task->lengths[1], 0, i, j) = ELT(unpacked, task->lengths, i, j, z);
        }
    }
}

// Unpack a slice along X axis from a contiguous array
static inline void unpack_x_slice(struct task_spec *task, data_t *unpacked, data_t *packed, ind_t x) {
    for (ind_t j = 0; j < task->lengths[1]; ++j) {
        for (ind_t k = 0; k < task->lengths[2]; ++k) {
            ELT(unpacked, task->lengths, x, j, k) = ELT_REAL(packed, 0, task->lengths[2], 0, j, k);
        }
    }
}

// Unpack a slice along Y axis from a contiguous array
static inline void unpack_y_slice(struct task_spec *task, data_t *unpacked, data_t *packed, ind_t y) {
    for (ind_t i = 0; i < task->lengths[0]; ++i) {
        for (ind_t k = 0; k < task->lengths[2]; ++k) {
            ELT(unpacked, task->lengths, i, y, k) = ELT_REAL(packed, 0, task->lengths[2], 0, i, k);
        }
    }
}

// Unpack a slice along Z axis from a contiguous array
static inline void unpack_z_slice(struct task_spec *task, data_t *unpacked, data_t *packed, ind_t z) {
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
void compute_generic_layer(struct task_spec *task, struct comm_data *comm_data,
                           data_t *host_cur, data_t *device_cur,
                           data_t *host_prev_next, data_t *device_prev_next,
                           struct time_stat *timings) {
    double start = MPI_Wtime();
    do_communication(task, comm_data, host_cur);
    timings->communication = MPI_Wtime() - start;
    cuda_compute_generic_layer(task, host_cur, device_cur, host_prev_next, device_prev_next, timings);
}

// Compute the first time layer. Huge copy&paste from compute_generic_layer()
void compute_layer_t_1(struct task_spec *task, struct comm_data *comm_data,
                       data_t *host_t_0, data_t *device_t_0, data_t *host_t_1, data_t *device_t_1,
                       struct time_stat *timings) {
    double start = MPI_Wtime();
    do_communication(task, comm_data, host_t_0);
    timings->communication = MPI_Wtime() - start;
    cuda_compute_layer_t_1(task, host_t_0, device_t_0, host_t_1, device_t_1, timings);
}

// Compute the zero'th time layer
void compute_layer_t_0(struct task_spec *task, data_t *host_t_0, data_t *device_t_0, struct time_stat *timings) {
    timings->communication = 0.0f;
    cuda_compute_layer_t_0(task, host_t_0, device_t_0, timings);
}

// Compute the k'th time layer. Assuming Lx == Ly == Lz == L
void compute_layer(struct task_spec *task, struct comm_data *comm_data, int n,
                   data_t *host_cur, data_t *device_cur, data_t *host_prev_next, data_t *device_prev_next,
                   struct time_stat *timings) {
    if (n == 0)
        compute_layer_t_0(task, host_prev_next, device_prev_next, timings);
    else if (n == 1)
        compute_layer_t_1(task, comm_data, host_cur, device_cur, host_prev_next, device_prev_next, timings);
    else
        compute_generic_layer(task, comm_data, host_cur, device_cur, host_prev_next, device_prev_next, timings);
    MPI_Barrier(comm_data->cart_comm);
}

// Compute the difference between a step's results and reference
struct diff_data_t diff_with_ref(struct task_spec *task, struct comm_data *comm_data, data_t *computed, data_t *diffs_buf, int n) {
    ind_t N = task->N;

    struct diff_data_t res = cuda_diff_with_ref(task, computed, diffs_buf, n);
    MPI_Allreduce(MPI_IN_PLACE, &res.max, 1, MPI_DATA_T, MPI_MAX, comm_data->cart_comm);
    MPI_Allreduce(MPI_IN_PLACE, &res.mean, 1, MPI_DATA_T, MPI_SUM, comm_data->cart_comm);
    res.mean /= ((N+1)*(N+1)*(N+1));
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
    double init_start_timestamp = MPI_Wtime();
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
    task.area_size = (task.lengths[0]+2) * (task.lengths[1]+2) * (task.lengths[2]+2) * sizeof(data_t);

    task.block_dims[0] = 4, task.block_dims[1] = 4, task.block_dims[2] = 64;
    for (int i = 0; i < NDIMS; ++i)
        task.grid_dims[i] = (task.lengths[i] + task.block_dims[i] - 1) / task.block_dims[i];

    for (int i = 0; i < NDIMS; ++i) {
        ind_t length = 1;
        for (int j = 0; j < NDIMS; ++j) {
            if (j != i)
                length *= task.lengths[j];
        }
        comm_data.lengths[2*i] = comm_data.lengths[2*i + 1] = length;
        comm_data.send_bufs[2*i + 0] = (data_t *)malloc(length * sizeof(data_t));
        comm_data.send_bufs[2*i + 1] = (data_t *)malloc(length * sizeof(data_t));
        comm_data.recv_bufs[2*i + 0] = (data_t *)malloc(length * sizeof(data_t));
        comm_data.recv_bufs[2*i + 1] = (data_t *)malloc(length * sizeof(data_t));
    }

    select_gpu(pid);
    
    // Initialize context
    int lag = 5; // seconds
    sleep(lag);
    cuda_free(0);

    // Since calculation of the i,j,k,(t+1) element uses only i,j,k from (t-1)'th layer,
    // we can just write the "next" layer (t+1) in place of "prev" (t-1).
    data_t *host_arrays[2];
    host_arrays[0] = (data_t *)cuda_malloc_host(task.area_size);
    host_arrays[1] = (data_t *)cuda_malloc_host(task.area_size);

    data_t *device_arrays[2];
    device_arrays[0] = (data_t *)cuda_malloc(task.area_size);
    device_arrays[1] = (data_t *)cuda_malloc(task.area_size);

    double init_time = MPI_Wtime() - init_start_timestamp - lag;
    if (json)
        ONCE(printf("{\"processes\": %d, \"N\": %lu, \"L\": %lf, \"tau\": %lf, \"init_time\": %lf, \"measurements\": [\n",
                    processes, task.N, task.L, task.tau, init_time));
    else
        ONCE(printf("Init time: %lf sec\n", init_time));
    double total_time = 0.0, first_two_steps_time = 0.0;
    for (int n = 0; n <= K; ++n) {
        int prev_next_ind = n % 2;
        struct time_stat timings;
        double layer_start = MPI_Wtime();
        compute_layer(&task, &comm_data, n,
                      host_arrays[1 - prev_next_ind], device_arrays[1 - prev_next_ind],
                      host_arrays[prev_next_ind], device_arrays[prev_next_ind], &timings);
        timings.total = MPI_Wtime() - layer_start;
        struct diff_data_t diff = diff_with_ref(&task, &comm_data,
                                                device_arrays[prev_next_ind], device_arrays[1 - prev_next_ind], n);
        if (!json) {
            if (n < 2)
                first_two_steps_time += timings.total;
            total_time += timings.total;
            ONCE(printf("step #%d: time = %lf (%lf, %lf, %lf, %lf) sec, max diff = %.2le; mean diff = %.2le\n",
                        n, timings.total, timings.communication, timings.copy_to_device, timings.kernel,
                        timings.copy_to_host, diff.max, diff.mean));
        } else
            ONCE(printf("\t{\"time\": %lf, \"stages_time\": [%lf, %lf, %lf, %lf], \"diff\": %.2le}%s\n",
                        timings.total, timings.communication, timings.copy_to_device, timings.kernel,
                        timings.copy_to_host, diff.max, n == K ? "" : ","));
    }

    double finalize_start_timestamp = MPI_Wtime();
    cuda_free(device_arrays[1]);
    cuda_free(device_arrays[0]);
    cuda_free_host(host_arrays[1]);
    cuda_free_host(host_arrays[0]);

    for (int i = 0; i < 2*NDIMS; ++i) {
        free(comm_data.send_bufs[i]);
        free(comm_data.recv_bufs[i]);
    }

    MPI_Comm_free(&comm_data.cart_comm);
    double finalize_time = MPI_Wtime() - finalize_start_timestamp;

    if (json)
        ONCE(printf("], \"finalize_time\": %lf}\n", finalize_time));
    else
        ONCE(printf("Total time: %lf sec, per time layer: %lf sec, w/out 0'th and 1'st steps: %lf sec, finalize time: %lf sec\n",
                    total_time, total_time / (K+1), (total_time - first_two_steps_time) / (K > 1 ? K - 1 : 1), finalize_time));

    MPI_Finalize();
    return 0;
}

void mpi_abort(int errcode) {
    MPI_Abort(MPI_COMM_WORLD, errcode);
}
