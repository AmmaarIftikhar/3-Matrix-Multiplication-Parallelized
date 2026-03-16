#ifndef MATRIX_MULT
#define MATRIX_MULT


/*
  Set the value of DEF_CORE to the number of cores in the computer
 */

#define DEF_CORE 8
#define ALIGNMENT 64
#define EPSILON 0.0001
/*
  A, B, C, D are at indices 0, 1, 2, 3
  of matrices array.
 */

typedef struct args_matrices {
  int dims[3];
  int start[2];
  
  int cpu_core;
} argm;

double** allocate_array_db(int d1, int d2, int mode);
float** allocate_array_fl(int d1, int d2, int mode);
void** allocate_array(int d1, int d2, int mode);
void* matmul_unroll(void* argmul);
void* matmul(void* argmul);
void delete_matrix(void** arr, int d1);
void parallel_mul(argm** arg, int* d, int* tr);
void block2d_matmul();
void serial_matmul();
int compare(void** X, void** Y, int l, int m);
int set_matrix(void** X, int i);
int set_dims(int m, int k, int l, int n);
int set_threads(int j);
int set_type(int i);
int set_total_cores(int i);

int unroll_matmult();

#endif
