#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <omp.h>

#define DATA_DOUBLE

#ifdef DATA_DOUBLE
typedef double data_t;
#define SIN sin
#define COS cos
#define SQRT sqrt
#define FABS fabs
#define C(literal) (literal)
#else
typedef float data_t;
#define SIN sinf
#define COS cosf
#define SQRT sqrtf
#define FABS fabsf
#define C(literal) (literal##f)
#endif

// All the source parameters of the task
struct task_spec {
    size_t N;   // grid size
    data_t L;   // spatial boundary 
    // spatial step: h = L / N
    data_t tau; // time step
};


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


/*  Data layout:
    X extent: N+1 elems; [0] == [N], [N] is calculated via [N-1] and [1](==[N+1]) (much sad for cache), then [0] <- [N]
    Y extent: N+1 elems; [0] and [N] are always 0
    Z extent: N+1 elems; all the same as for Y
*/
#define OFFSET(x, y, z, stride_y, stride_z) ((z) + (y)*(stride_z) + (x)*(stride_z)*(stride_y))
#define OFFSET_WITH_STRIDES(n, x, y, z) OFFSET((x), (y), (z), (n)+1, (n)+1)
#define ELT(arr, n, x, y, z) (arr)[OFFSET_WITH_STRIDES((n), (x), (y), (z))]

// To reduce the amount of copy&paste
#define GENERIC_NEIGHBORS(arr, n, x, y, z, xp, yp, zp, xn, yn, zn)  \
ELT((arr), (n), (xp), (y), (z)), ELT((arr), (n), (xn), (y), (z)),   \
ELT((arr), (n), (x), (yp), (z)), ELT((arr), (n), (x), (yn), (z)),   \
ELT((arr), (n), (x), (y), (zp)), ELT((arr), (n), (x), (y), (zn))


// Compute the second or latter time layer
void compute_generic_layer(data_t tau, data_t h, size_t N, data_t *next, data_t *cur, data_t *prev) {
    #pragma omp parallel for
    for (size_t i = 1; i <= N; ++i) {
        for (size_t j = 1; j <= N; ++j) {
            for (size_t k = 0; k <= N; ++k) {
                // heavily relying on loop peeling and other -O3 wonders here
                // for i and j: [N+1]==[1]
                size_t i_next = i < N ? i+1 : 1;
                size_t j_next = j < N ? j+1 : 1;
                data_t value = (k == 0 || k == N) ? C(0.0) :
                    the_formula(
                        tau, h, ELT(cur, N, i, j, k),
                        GENERIC_NEIGHBORS(cur, N, i, j, k, i-1, j-1, k-1, i_next, j_next, k+1),
                        ELT(prev, N, i, j, k)
                    );
                ELT(next, N, i, j, k) = value;
                if (j == N) ELT(next, N, i, 0, k) = value;
                if (i == N) ELT(next, N, 0, j, k) = value;
            }
        }
    }
}

// Compute the first time layer. Huge copy&paste from compute_generic_layer()
void compute_layer_t_1(data_t tau, data_t h, size_t N, data_t *t_1, data_t *t_0) {
    #pragma omp parallel for
    for (size_t i = 1; i <= N; ++i) {
        for (size_t j = 1; j <= N; ++j) {
            for (size_t k = 0; k <= N; ++k) {
                // heavily relying on loop peeling and other -O3 wonders here
                // for i and j: [N+1]==[1]
                size_t i_next = i < N ? i+1 : 1;
                size_t j_next = j < N ? j+1 : 1;
                data_t value = (k == 0 || k == N) ? C(0.0) :
                    t1_formula(
                        tau, h, ELT(t_0, N, i, j, k),
                        GENERIC_NEIGHBORS(t_0, N, i, j, k, i-1, j-1, k-1, i_next, j_next, k+1)
                    );
                ELT(t_1, N, i, j, k) = value;
                if (j == N) ELT(t_1, N, i, 0, k) = value;
                if (i == N) ELT(t_1, N, 0, j, k) = value;
            }
        }
    }
}

// Compute the zero'th time layer
void compute_layer_t_0(data_t L, data_t h, size_t N, data_t *t_0) {
    #pragma omp parallel for
    for (size_t i = 0; i <= N; ++i) {
        for (size_t j = 0; j <= N; ++j) {
            for (size_t k = 0; k <= N; ++k) {
                ELT(t_0, N, i, j, k) = reference(L, L, L, i*h, j*h, k*h, C(0.0));
            }
        }
    }
}

// Compute the k'th time layer. Assuming Lx == Ly == Lz == L
void compute_layer(struct task_spec *task, int n, data_t *next, data_t *cur, data_t *prev) {
    size_t N = task->N;
    data_t tau = task->tau, L = task->L, h = L / N;
    if (n == 0)
        compute_layer_t_0(L, h, N, next);
    else if (n == 1)
        compute_layer_t_1(tau, h, N, next, cur);
    else
        compute_generic_layer(tau, h, N, next, cur, prev);
}


struct diff_data_t {
    data_t max, mean;
    size_t i_max, j_max, k_max;
};

// Compute the difference between a step's results and reference
struct diff_data_t diff_with_ref(struct task_spec *task, data_t *computed, int n) {
    size_t N = task->N;
    data_t L = task->L, tau = task->tau, h = L / N;
    struct diff_data_t res = {.max = 0.0, .mean = 0.0};
    data_t max = 0.0, sum = 0.0;
    #pragma omp parallel for reduction(max:max) reduction(+:sum)
    for (size_t i = 0; i <= N; ++i)
        for (size_t j = 0; j <= N; ++j)
            for (size_t k = 0; k <= N; ++k) {
                data_t diff = FABS(ELT(computed, N, i, j, k) - reference(L, L, L, i*h, j*h, k*h, tau*n));
                sum += diff;
                if (diff > max)
                    max = diff;
            }
    res.max = max;
    res.mean = sum / ((N+1)*(N+1)*(N+1));
    return res;
}


int parse_argv(struct task_spec *task, int *K, bool *json, int argc, char *argv[]) {
    if (argc != 5 && argc != 6) {
        fprintf(stderr, "Usage: %s <N> <L> <tau> <K> [json]\n  L may be a float-point number or \"pi\"\n", argv[0]);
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
    struct task_spec task;
    int K; // number of time steps (minus 1)
    bool json;
    if (parse_argv(&task, &K, &json, argc, argv))
        return 1;
    // Since calculation of the i,j,k,(t+1) element uses only i,j,k from (t-1)'th layer,
    // we can just write the "next" layer (t+1) in place of "prev" (t-1).
    data_t *arrays[2];
    arrays[0] = malloc((task.N+1) * (task.N+1) * (task.N+1) * sizeof(data_t));
    arrays[1] = malloc((task.N+1) * (task.N+1) * (task.N+1) * sizeof(data_t));

    if (json)
        printf("{\"threads\": %d, \"N\": %lu, \"L\": %lf, \"tau\": %lf, \"measurements\": [\n",
               omp_get_max_threads(), task.N, task.L, task.tau);
    double total_time = 0.0, first_two_steps_time = 0.0;
    for (int n = 0; n <= K; ++n) {
        int next_prev_ind = n % 2;
        double layer_start = omp_get_wtime();
        compute_layer(&task, n, arrays[next_prev_ind], arrays[1 - next_prev_ind], arrays[next_prev_ind]);
        double layer_time = omp_get_wtime() - layer_start;
        struct diff_data_t diff = diff_with_ref(&task, arrays[next_prev_ind], n);
        if (!json) {
            if (n < 2)
                first_two_steps_time += layer_time;
            total_time += layer_time;
            printf("step #%d: time = %lf, max diff = %.2le; mean diff = %.2le\n", n, layer_time, diff.max, diff.mean);
        } else
            printf("\t{\"time\": %lf, \"diff\": %.2le}%s\n", layer_time, diff.max, n == K ? "" : ",");
    }
    if (json)
        printf("]}\n");
    else
        printf("Total time: %lf sec, per time layer: %lf sec, w/out 0'th and 1'st steps: %lf sec\n",
               total_time, total_time / (K+1), (total_time - first_two_steps_time) / (K > 1 ? K - 1 : 1));

    free(arrays[1]);
    free(arrays[0]);
    return 0;
}
