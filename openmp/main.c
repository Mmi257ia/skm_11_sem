#include <math.h>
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
__attribute__((always_inline))
inline data_t reference(data_t Lx, data_t Ly, data_t Lz,
                        data_t x, data_t y, data_t z, data_t t) {
    data_t pi = (data_t)M_PI;
    data_t at = pi * SQRT((data_t)C(4.0) / (Lx*Lx) +
                          (data_t)C(4.0) / (Ly*Ly) +
                          (data_t)C(1.0) / (Lz*Lz));
    return -SIN(C(2.0)*pi*x / Lx) * // sin(x + 3pi) == -sin(x)
            SIN(C(2.0)*pi*y / Ly) * // sin(x + 2pi) ==  sin(x)
            SIN(pi*z / Lz) *
           -COS(at*t);              // cos(x + pi)  == -cos(x)
}


/*  Data layout:
    X extent: N+1 elems; [0] and [N] are always 0
    Y extent: N+1 elems; all the same as for X
    Z extent: N+1 elems; [0] == [N], [N] is calculated via [N-1] and [1](==[N+1]) (much sad for cache), then [0] <- [N]
*/
#define OFFSET(x, y, z, stride_y, stride_z) ((z) + (y)*(stride_z) + (x)*(stride_z)*(stride_y))
#define OFFSET_WITH_STRIDES(n, x, y, z) OFFSET((x), (y), (z), (n)+1, (n)+1)
#define ELT(arr, n, x, y, z) (arr)[OFFSET_WITH_STRIDES((n), (x), (y), (z))]

// Parameters' notation below corresponds to elements' indices,
// with suffixes "p" and "n" stand for "-1" and "+1" respectively

// Laplace operator approximation multiplied by h^2
__attribute__((always_inline))
static inline data_t laplacian(data_t nijk,
                 data_t nipjk, data_t ninjk,
                 data_t nijpk, data_t nijnk,
                 data_t nijkp, data_t nijkn) {
    return nipjk + ninjk + nijpk + nijnk + nijkp + nijkn - C(6.0) * nijk;
}

typedef data_t (formula_t)(data_t, data_t, data_t, data_t, data_t, data_t, data_t, data_t, data_t, data_t);

// The approximation formula
__attribute__((always_inline))
static inline data_t the_formula(data_t nijk, data_t npijk,
                          data_t nipjk, data_t ninjk,
                          data_t nijpk, data_t nijnk,
                          data_t nijkp, data_t nijkn,
                          data_t tau, data_t h) {
    return nijk + nijk - npijk + (tau / h)*(tau / h) *
        laplacian(nijk, nipjk, ninjk, nijpk, nijnk, nijkp, nijkn);
}

// Fill the edge of a certain i and j with 0.0
__attribute__((always_inline))
static inline void fill_i_j(data_t *arr, size_t N, size_t i, size_t j) {
    for (size_t k = 0; k <= N; ++k)
        ELT(arr, N, i, j, k) = C(0.0);
}

// Fill the edge of a certain i with 0.0
__attribute__((always_inline))
static inline void fill_i(data_t *arr, size_t N, size_t i) {
    for (size_t j = 0; j <= N; ++j)
        fill_i_j(arr, N, i, j);
}

// to reduce the amount of copy&paste
#define LAPLACIAN_PARAMS(arr, n, x, y, z) \
ELT((arr), (N), (x)-1, (y), (z)), ELT((arr), (N), (x)+1, (y), (z)), \
ELT((arr), (N), (x), (y)-1, (z)), ELT((arr), (N), (x), (y)+1, (z)), \
ELT((arr), (N), (x), (y), (z)-1), ELT((arr), (N), (x), (y), (z)+1)

// Compute the inner part of a layer of certain i and j
__attribute__((always_inline))
static inline void compute_i_j(formula_t f,
                        data_t *next, data_t *cur, data_t *prev,
                        size_t N, data_t tau, data_t h,
                        size_t i, size_t j) {
    // k == 1 (as well as N+1)
    data_t k_1_value = f(
        ELT(cur, N, i, j, 1), ELT(prev, N, i, j, 1),
        LAPLACIAN_PARAMS(cur, N, i, j, 1),
        tau, h
    );
    ELT(next, N, i, j, 1) = k_1_value;
    // k in [2, N-1]
    for (size_t k = 2; k <= N-1; ++k) {
        ELT(next, N, i, j, k) = f(
            ELT(cur, N, i, j, k), ELT(prev, N, i, j, k),
            LAPLACIAN_PARAMS(cur, N, i, j, k),
            tau, h
        );
    }
    // k == N (as well as 0)
    // Formula for Z: [N] via [N-1] and [1] (and [0] is the same)
    data_t border_value = f(
        ELT(cur, N, i, j, N),   ELT(prev, N, i, j, N),
        ELT(cur, N, i-1, j, N), ELT(cur, N, i+1, j, N),
        ELT(cur, N, i, j-1, N), ELT(cur, N, i, j+1, N),
        ELT(cur, N, i, j, N-1), k_1_value,
        tau, h
    );
    ELT(next, N, i, j, 0) = ELT(next, N, i, j, N) = border_value;
}

// Compute generic layer. Can be used for both ordinary layers and for t == 1
__attribute__((always_inline))
static inline void compute_generic_layer(formula_t f,
                          data_t *next, data_t *cur, data_t *prev,
                          size_t N, data_t tau, data_t h) {
    // i == 0
    fill_i(next, N, 0);
    // i in [1, N-1]
    for (size_t i = 1; i <= N-1; ++i) {
        // j == 0
        fill_i_j(next, N, i, 0);
        // j in [1, N-1]
        for (size_t j = 1; j <= N-1; ++j) {
            compute_i_j(f, next, cur, prev, N, tau, h, i, j);
        }
        // j == N
        fill_i_j(next, N, i, N);
    }
    // i == N
    fill_i(next, N, N);
}

// Compute the next time layer (t+1). Assuming Lx == Ly == Lz == L
void compute_layer(struct task_spec *task, data_t *next, data_t *cur, data_t *prev) {
    compute_generic_layer(the_formula, next, cur, prev, task->N, task->tau, task->L / task->N);
}


// The approximation formula for t == 1.
// npikj passed for compatibility with the_formula()
__attribute__((always_inline))
static inline data_t t1_formula(data_t nijk, data_t npijk,
                         data_t nipjk, data_t ninjk,
                         data_t nijpk, data_t nijnk,
                         data_t nijkp, data_t nijkn,
                         data_t tau, data_t h) {
    (void)npijk;
    return nijk + (tau / h)*(tau / h)/C(2.0) *
        laplacian(nijk, nipjk, ninjk, nijpk, nijnk, nijkp, nijkn);
}

// Compute layers with t == 0 and t == 1
void compute_first_layers(struct task_spec *task, data_t *t_1, data_t *t_0) {
    size_t N = task->N;
    data_t tau = task->tau, L = task->L, h = L / N;
    // t == 0
    for (size_t i = 0; i <= N; ++i) {
        for (size_t j = 0; j <= N; ++j) {
            for (size_t k = 0; k <= N; ++k) {
                ELT(t_0, N, i, j, k) = reference(L, L, L, i*h, j*h, k*h, C(0.0));
            }
        }
    }
    // t == 1
    compute_generic_layer(t1_formula, t_1, t_0, t_0, N, tau, h);
}


// Compute the difference between a step's results and reference
data_t diff_with_ref(struct task_spec *task, data_t *computed, int k) {
    size_t N = task->N;
    data_t L = task->L, tau = task->tau, h = L / N;
    data_t max_diff = 0.0;
    for (size_t i = 0; i <= N; ++i)
        for (size_t j = 0; j <= N; ++j)
            for (size_t k = 0; k <= N; ++k) {
                data_t diff = FABS(ELT(computed, N, i, j, k) - reference(L, L, L, i*h, j*h, k*h, tau*k));
                if (diff > max_diff)
                    max_diff = diff;
            }
    return max_diff;
}


int parse_argv(struct task_spec *task, int *K, int argc, char *argv[]) {
    if (argc != 5) {
        fprintf(stderr, "Usage: %s <N> <L> <tau> <K>\n  L may be a float-point number or \"pi\"\n", argv[0]);
        return 1;
    }
    task->N = atol(argv[1]);
    if (!strcmp(argv[2], "pi"))
        task->L = M_PI;
    else
        task->L = atof(argv[2]);
    task->tau = atof(argv[3]);
    *K = atoi(argv[4]);
    return 0;
}


int main(int argc, char *argv[]) {
    struct task_spec task;
    int K; // number of time steps (minus 1)
    if (parse_argv(&task, &K, argc, argv))
        return 1;
    // Since calculation of the i,j,k,(t+1) element uses only i,j,k from (t-1)'th layer,
    // we can just write the "next" layer (t+1) in place of "prev" (t-1).
    data_t *arrays[2];
    arrays[0] = malloc((task.N+1) * (task.N+1) * (task.N+1) * sizeof(data_t));
    arrays[1] = malloc((task.N+1) * (task.N+1) * (task.N+1) * sizeof(data_t));

    double start = omp_get_wtime();
    compute_first_layers(&task, arrays[1], arrays[0]);
    for (int k = 2; k <= K; k++) {
        int next_prev_ind = k % 2;
        compute_layer(&task, arrays[next_prev_ind], arrays[1 - next_prev_ind], arrays[next_prev_ind]);
        data_t diff = diff_with_ref(&task, arrays[next_prev_ind], k);
        printf("step #%d: max diff = %lf\n", k, diff);
    }
    double total_time = omp_get_wtime() - start;
    printf("Total time: %lf sec, per time layer: %lf sec\n", total_time, total_time / (K+1));

    free(arrays[1]);
    free(arrays[0]);
    return 0;
}
