

#define _GNU_SOURCE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include <sched.h>
#include <time.h>
#include <sys/time.h>
#include "matrix_mult.h"

void**  matrices[4];
int dims[4];
int num_threads = 1;

int total_cores = DEF_CORE;
int typ = 0, unroll = 0;

float** matrices_fl[3];
double** matrices_db[3];

double** allocate_array_db(int d1, int d2, int mode) {
  double** arr =  (double**) malloc(sizeof(double*) * d1);
  
    for (int i = 0; i < d1; i++) {
      posix_memalign((void**)&arr[i], ALIGNMENT, d2*sizeof(double) );
      // arr[i] = (double*) malloc(sizeof(double) * d2);
      
      for (int k =0; k < d2; k++)
	arr[i][k] = mode * (double) rand() / RAND_MAX;
    }
    
  return arr;
}

float** allocate_array_fl(int d1, int d2, int mode) {
  float** arr =  (float**) malloc(sizeof(float*) * d1);
  
    for (int i = 0; i < d1; i++) {
      posix_memalign((void**)&arr[i], ALIGNMENT, d2*sizeof(float) );
      //arr[i] = (float*) malloc(sizeof(float) * d2);
      
      for (int k =0; k < d2; k++)
	arr[i][k] = mode * (float) rand() / RAND_MAX;

    }
    
  return arr;
}

void** allocate_array(int d1, int d2, int mode) {
  if (typ == 0)
    return (void**) allocate_array_fl(d1, d2, mode);
  else
    return (void**) allocate_array_db(d1, d2, mode);
}

/*

  loop unrolling along j and k
  was the unrolling that gave the highest
  speedup
 */

void* matmul_unroll(void* argmul) {
  argm* t = (argm*) argmul;

  
  // match cores with threads
  if (t->cpu_core != -1) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(t->cpu_core % total_cores, &cpuset);

    
    if (pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset) != 0) {
      printf("Pthread affinity error. Not assigning any pin\n");
      // exit(EXIT_FAILURE);
    }
  }

  // printf("{(%d, %d), (%d, %d)}", t->start[0], t->dims[0], t->start[1], t->dims[2]);

  if (typ == 0)
    for (int i = t->start[0]; i < t->dims[0]; i++) {

      int k = 0;
      while (k < (t->dims[1] - 4)) {

	int j = t->start[1];
	while (j < (t->dims[2] - 4)) {

	  matrices_fl[2][i][j] += matrices_fl[0][i][k] * matrices_fl[1][k][j];
	  matrices_fl[2][i][j] += matrices_fl[0][i][k+1] * matrices_fl[1][k+1][j];
	  matrices_fl[2][i][j] += matrices_fl[0][i][k+2] * matrices_fl[1][k+2][j];
	  matrices_fl[2][i][j] += matrices_fl[0][i][k+3] * matrices_fl[1][k+3][j];
	  j++;
	  
	  matrices_fl[2][i][j] += matrices_fl[0][i][k] * matrices_fl[1][k][j];
	  matrices_fl[2][i][j] += matrices_fl[0][i][k+1] * matrices_fl[1][k+1][j];
	  matrices_fl[2][i][j] += matrices_fl[0][i][k+2] * matrices_fl[1][k+2][j];
	  matrices_fl[2][i][j] += matrices_fl[0][i][k+3] * matrices_fl[1][k+3][j];
	  j++;

	  matrices_fl[2][i][j] += matrices_fl[0][i][k] * matrices_fl[1][k][j];
	  matrices_fl[2][i][j] += matrices_fl[0][i][k+1] * matrices_fl[1][k+1][j];
	  matrices_fl[2][i][j] += matrices_fl[0][i][k+2] * matrices_fl[1][k+2][j];
	  matrices_fl[2][i][j] += matrices_fl[0][i][k+3] * matrices_fl[1][k+3][j];
	  j++;
	  
	  matrices_fl[2][i][j] += matrices_fl[0][i][k] * matrices_fl[1][k][j];
	  matrices_fl[2][i][j] += matrices_fl[0][i][k+1] * matrices_fl[1][k+1][j];
	  matrices_fl[2][i][j] += matrices_fl[0][i][k+2] * matrices_fl[1][k+2][j];
	  matrices_fl[2][i][j] += matrices_fl[0][i][k+3] * matrices_fl[1][k+3][j];
	  j++;
	}

	while (j < t->dims[2]) {
	  matrices_fl[2][i][j] += matrices_fl[0][i][k] * matrices_fl[1][k][j];
	  matrices_fl[2][i][j] += matrices_fl[0][i][k+1] * matrices_fl[1][k+1][j];
          matrices_fl[2][i][j] += matrices_fl[0][i][k+2] * matrices_fl[1][k+2][j];
          matrices_fl[2][i][j] += matrices_fl[0][i][k+3] * matrices_fl[1][k+3][j];
	  j++;
	}

	k+=4;
      }

      while (k < t->dims[1]) {

	int j = t->start[1];
	while (j < (t->dims[2] - 4)) {
          matrices_fl[2][i][j] += matrices_fl[0][i][k] * matrices_fl[1][k][j];
          matrices_fl[2][i][j+1] += matrices_fl[0][i][k] * matrices_fl[1][k][j+1];
          matrices_fl[2][i][j+2] += matrices_fl[0][i][k] * matrices_fl[1][k][j+2];
          matrices_fl[2][i][j+3] += matrices_fl[0][i][k] * matrices_fl[1][k][j+3];
          j+=4;
        }

        while (j < t->dims[2]) {
          matrices_fl[2][i][j] += matrices_fl[0][i][k] * matrices_fl[1][k][j];
          j++;
        }

        k++;
      }
    }
  else
    for (int i = t->start[0]; i < t->dims[0]; i++) {

      int k = 0;
      while (k < (t->dims[1] - 4)) {
	
	int j = t->start[1];
	while (j < (t->dims[2] - 4)) {
          matrices_db[2][i][j] += matrices_db[0][i][k] * matrices_db[1][k][j];
	  matrices_db[2][i][j] += matrices_db[0][i][k+1] * matrices_db[1][k+1][j];
	  matrices_db[2][i][j] += matrices_db[0][i][k+2] * matrices_db[1][k+2][j];
	  matrices_db[2][i][j] += matrices_db[0][i][k+3] * matrices_db[1][k+3][j];
	  j++;

	  matrices_db[2][i][j] += matrices_db[0][i][k] * matrices_db[1][k][j];
	  matrices_db[2][i][j] += matrices_db[0][i][k+1] * matrices_db[1][k+1][j];
	  matrices_db[2][i][j] += matrices_db[0][i][k+2] * matrices_db[1][k+2][j];
	  matrices_db[2][i][j] += matrices_db[0][i][k+3] * matrices_db[1][k+3][j];
	  j++;

          matrices_db[2][i][j] += matrices_db[0][i][k] * matrices_db[1][k][j];
          matrices_db[2][i][j] += matrices_db[0][i][k+1] * matrices_db[1][k+1][j];
          matrices_db[2][i][j] += matrices_db[0][i][k+2] * matrices_db[1][k+2][j];
          matrices_db[2][i][j] += matrices_db[0][i][k+3] * matrices_db[1][k+3][j];
	  j++;

          matrices_db[2][i][j] += matrices_db[0][i][k] * matrices_db[1][k][j];
          matrices_db[2][i][j] += matrices_db[0][i][k+1] * matrices_db[1][k+1][j];
          matrices_db[2][i][j] += matrices_db[0][i][k+2] * matrices_db[1][k+2][j];
          matrices_db[2][i][j] += matrices_db[0][i][k+3] * matrices_db[1][k+3][j];
	  j++;
	}

	while (j < t->dims[2]) {
          matrices_db[2][i][j] += matrices_db[0][i][k] * matrices_db[1][k][j];
          matrices_db[2][i][j] += matrices_db[0][i][k+1] * matrices_db[1][k+1][j];
          matrices_db[2][i][j] += matrices_db[0][i][k+2] * matrices_db[1][k+2][j];
          matrices_db[2][i][j] += matrices_db[0][i][k+3] * matrices_db[1][k+3][j];
          j++;
        }

	k+=4;
      }

      while (k < t->dims[1]) {

	int j = t->start[1];
	while (j < (t->dims[2] - 4)) {
          matrices_db[2][i][j] += matrices_db[0][i][k] * matrices_db[1][k][j];
          matrices_db[2][i][j+1] += matrices_db[0][i][k] * matrices_db[1][k][j+1];
          matrices_db[2][i][j+2] += matrices_db[0][i][k] * matrices_db[1][k][j+2];
          matrices_db[2][i][j+3] += matrices_db[0][i][k] * matrices_db[1][k][j+3];
          j+=4;
        }

	while (j < t->dims[2]) {
          matrices_db[2][i][j] += matrices_db[0][i][k] * matrices_db[1][k][j];
	  j++;
        }

	k++;
      }
    }
  
  return NULL;
}

/*
  loop along ikj to enhance performance
  
 */
void* matmul(void* argmul) {
  argm* t = (argm*) argmul;

  
  // match cores with threads
  if (t->cpu_core != -1) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(t->cpu_core % total_cores, &cpuset);
    
    if (pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset) != 0) {
      printf("Pthread affinity failure. Not assigning any pin.\n");
      
      // exit(EXIT_FAILURE);
     }
  }

  if (typ == 0)
    for (int i = t->start[0]; i < t->dims[0]; i++) {
      for (int k = 0; k < t->dims[1]; k++) {
	for (int j = t->start[1]; j < t->dims[2]; j++) {
	  matrices_fl[2][i][j] += matrices_fl[0][i][k] * matrices_fl[1][k][j];
	}
      }
    }
  else
    for (int i = t->start[0]; i < t->dims[0]; i++) {
      for (int k = 0; k < t->dims[1]; k++) {
	for (int j = t->start[1]; j < t->dims[2]; j++) {
          matrices_db[2][i][j] += matrices_db[0][i][k] * matrices_db[1][k][j];
	}
      }
    }
  
  return NULL;
}


void delete_matrix(void** arr, int d1) {

  if (typ == 0) {
    for (int i = 0; i < d1; i++)
      free((float*)arr[i]);

    free((float**)arr);
  } else {
    for (int i = 0; i < d1; i++)
      free((double*)arr[i]);

    free((double**)arr);
  }    
}

/*
  this creates partitions in the matrix for 2d block multiplication
 */
void parallel_mul(argm** arg, int* d, int* tr) {
  int count[2] = {1, 0}, p[2], t = 0, r = 0;

  int b[2] = {sqrt(num_threads), 0};
  int e[2] = {0, 0};
  
  b[1] = num_threads / b[0];
  float c = (b[1]*b[0]) / (float)num_threads;
  
  p[0] = (c*d[0]) / b[0] > 0? (c*d[0])/ b[0]: 1;
  p[1] = d[2] / b[1] > 0? d[2]/ b[1]: 1;
  
  b[0] = ((c*d[0]) / p[0]) < b[0]? (c*d[0]) / p[0]: b[0];
  b[1] = (d[2] / p[1]) < b[1]? (d[2] / p[1]): b[1];  

  r = num_threads - (b[1]*b[0]);
  
  int k[2] = {d[0], p[1]}, start[2] = {0, 0};
 
  if ((count[0] + 1) <= b[0] && (d[0] - start[0]) > p[0]) {
    k[0] = p[0];
  }

  e[0] = c*d[0];
  
  if (r == 0)
    e[0] = d[0];

  // part of parallel code
  while (start[0] < d[0]) {

    start[1] = 0, count[1] = 0;
    
    while (start[1] < d[2]) {

      if ((d[2] - start[1]) > p[1] && (count[1] < (b[1] - 1))) {
	k[1] = start[1] + p[1];
      } else {
	k[1] = d[2];
      }
      
      count[1]++;
      
      arg[t]->cpu_core = t % total_cores;
      arg[t]->dims[0] = k[0], arg[t]->dims[1] = d[1], arg[t]->dims[2] = k[1] ;
      arg[t]->start[0] = start[0], arg[t]->start[1] = start[1];

      t++;
      
      start[1] = k[1];
    }

    start[0] = k[0];

    if ((e[0] - start[0]) > p[0] && count[0] < (b[0] - 1)) {
      k[0] = start[0] + p[0];
    } else if (count[0] == (b[0]  - 1)) {
      k[0] = e[0];
    } else if (r > 0 && (d[0] - start[0]) > 0) {
      
      // logic for recalculation of p, b ...
      b[1] = sqrt(r);
      b[0] = r / b[1];
      c = b[1]*b[0] / (float)r;
            
      p[0] = ((c*(d[0] - start[0])) / b[0]) > 0? (c*(d[0] - start[0]))/ b[0]: 1;
      p[1] = d[2] / b[1] > 0? d[2]/ b[1]: 1;
      
      b[0] = (c*(d[0] - start[0])) / p[0] < b[0]? (c*(d[0] - start[0])) / p[0]: b[0];
      b[1] = (d[2] / p[1]) < b[1]? (d[2] / p[1]): b[1];

      r = r - b[1]*b[0];
      e[0] = start[0] + ((c*(d[0] - start[0]))/ b[0]);
      
      if (r == 0) {
	e[0] = d[0];
      }
      
      k[0] = b[0] <= 1? e[0]: start[0] + p[0];

      count[0] = 0;
    }
     
    count[0]++;
  }
  
  *tr = t;
}

/*
  The functin responsible for 2d block multiplication
  checks the least computationally expensive amongst
  (AXB)XC and AX(BXC)
 */

void block2d_matmul() {
  
  void **T;
  int j[3], l = 0, t;
  
  pthread_t* tids = (pthread_t*) malloc(sizeof(pthread_t) * num_threads);
  argm** arg = (argm**) malloc(sizeof(argm*) * num_threads);

  for (int i = 0; i < num_threads; i++)
    arg[i] = (argm*) malloc(sizeof(argm));
    
  if (((double)dims[1]*dims[2] + dims[2]*dims[3])/dims[3] < ((double)dims[0]*dims[1] + dims[1]*dims[2])/dims[0]) {
    
    T =  (void**) allocate_array(dims[0], dims[2], 0);
    parallel_mul(arg, dims, &t);

    j[0] = dims[0], j[1] = dims[2], j[2] = dims[3];

  } else {
  
    T = (void**) allocate_array(dims[1], dims[3], 0);    
    parallel_mul(arg, dims+1, &t);
    
    j[0] = dims[0], j[1] = dims[1], j[2] = dims[3], l = 1;
  }

  
  if (typ == 0)
    matrices_fl[0] = (float**)matrices[l], matrices_fl[1] = (float**)matrices[l+1], matrices_fl[2] = (float**)T;
  else 
    matrices_db[0] = (double**)matrices[l], matrices_db[1] = (double**)matrices[l+1], matrices_db[2] = (double**)T;

  void* (*func_mat)(void*);

  if (unroll == 0)
    func_mat = matmul;
  else
    func_mat = matmul_unroll;

  
  for (int i = 0; i < t; i++) {
    
    if (pthread_create( tids+i, NULL, func_mat, arg[i]) != 0)
      perror("new thread could not be created\n");
  }

  // func_mat(arg[(t-1)]);
  
  for (int i = 0; i < t ; i++) {
    pthread_join(tids[i], NULL);
  }

  
  if (l == 0) {
    parallel_mul(arg, j, &t);
    
    if (typ == 0)
      matrices_fl[0] = (float**)T, matrices_fl[1] = (float**)matrices[2], matrices_fl[2] = (float**)matrices[3];
    else
      matrices_db[0] = (double**)T, matrices_db[1] = (double**)matrices[2], matrices_db[2] = (double**)matrices[3];
    
  }
  else {
    parallel_mul(arg, j, &t);
    if (typ == 0)
      matrices_fl[0] = (float**)matrices[0], matrices_fl[1] = (float**)T, matrices_fl[2] = (float**)matrices[3];
    else
      matrices_db[0] = (double**)matrices[0], matrices_db[1] = (double**)T, matrices_db[2] = (double**)matrices[3];
    
  }
  
  for (int i = 0; i < t; i++)
    if (pthread_create( tids+i, NULL, func_mat, arg[i]) != 0)
	perror("new thread could not be created\n");

  // func_mat(arg[t-1]);
  
  for (int i = 0; i < t ; i++) {
    pthread_join(tids[i], NULL);
  }

  delete_matrix(T, j[l]);

  for (int i  = 0; i < num_threads; i++)
    free(arg[i]);

  free(arg);
  free(tids);
}

/*
  Almost similar to the 2d block except that it assigns the
  entire matrices as the block to make it serial.
 */

void serial_matmul() {
  
  void **T;
  int j[3], l = 0;
  argm arg;
  arg.cpu_core = -1;
  // printf("%lf\n", ((double)dims[0]*dims[1]*dims[2] + dims[0]*dims[2]*dims[3]));
  // printf("%lf\n",  ((double)dims[1]*dims[2]*dims[3]) + dims[0]*dims[1]*dims[3]);
  
  if (((double)dims[1]*dims[2] + dims[2]*dims[3])/dims[3] < ((double)dims[0]*dims[1] + dims[1]*dims[2])/dims[0]) {
   
    j[0] = dims[0], j[1] = dims[1], j[2] = dims[2];
    T =  (void**) allocate_array(dims[0], dims[2], 0);

    if (typ == 0)
      matrices_fl[0] = (float**)matrices[l], matrices_fl[1] = (float**)matrices[l+1], matrices_fl[2] = (float**)T;
    else 
      matrices_db[0] = (double**)matrices[l], matrices_db[1] = (double**)matrices[l+1], matrices_db[2] = (double**)T;

    arg.dims[0] = j[0], arg.dims[1] = j[1], arg.dims[2] = j[2] ;
    arg.start[0] = 0, arg.start[1] = 0;
    arg.cpu_core = -1;

    j[0] = dims[0], j[1] = dims[2], j[2] = dims[3];

  } else {
    
    j[0] = dims[1], j[1] = dims[2], j[2] = dims[3];  
    T = (void**)allocate_array(dims[1], dims[3], 0), l = 1;
    
    if (typ == 0)
      matrices_fl[0] = (float**)matrices[l], matrices_fl[1] = (float**)matrices[l+1], matrices_fl[2] = (float**)T;
    else
      matrices_db[0] = (double**)matrices[l], matrices_db[1] = (double**)matrices[l+1], matrices_db[2] = (double**)T;    

    arg.dims[0] = j[0], arg.dims[1] = j[1], arg.dims[2] = j[2] ;
    arg.start[0] = 0, arg.start[1] = 0;

    j[0] = dims[0], j[1] = dims[1], j[2] = dims[3];
  }
  
  matmul(&arg);
  
  if (l == 0) {
    arg.dims[0] = j[0], arg.dims[1] = j[1], arg.dims[2] = j[2] ;
    arg.start[0] = 0, arg.start[1] = 0;

    if (typ == 0)
      matrices_fl[0] = (float**)T, matrices_fl[1] = (float**)matrices[2], matrices_fl[2] = (float**)matrices[3];
    else
      matrices_db[0] = (double**)T, matrices_db[1] = (double**)matrices[2], matrices_db[2] = (double**)matrices[3];

    matmul(&arg);
  }
  else {
    arg.dims[0] = j[0], arg.dims[1] = j[1], arg.dims[2] = j[2] ;
    arg.start[0] = 0, arg.start[1] = 0;
    
    if (typ == 0)
      matrices_fl[0] = (float**)matrices[0], matrices_fl[1] = (float**)T, matrices_fl[2] = (float**)matrices[3];
    else
      matrices_db[0] = (double**)matrices[0], matrices_db[1] = (double**)T, matrices_db[2] = (double**)matrices[3];

    matmul(&arg);
  }

   delete_matrix(T, j[l]);
}


int compare(void** X, void** Y, int l, int m) {

  if (typ == 0) {
    for (int i = 0; i < l; i++)
      for (int j = 0; j < m; j++)
	if (fabs(((float**)X)[i][j] - ((float**)Y)[i][j]) > EPSILON)
	  return -1;
  }
  else { 
    for (int i = 0; i < l; i++)
      for (int j = 0; j < m; j++)
        if (fabs(((double**)X)[i][j] - ((double**)Y)[i][j]) > EPSILON)
          return -1;
  }

  return 0;
}

int set_matrix(void** X, int i) {

  if (i < 4 && i > -1) {
    matrices[i] = X;
    return 0;
   }

  return -1;
}

int set_dims(int m, int k, int l, int n) {
  if (m > 0 && l > 0 && k > 0 && n > 0) {
    dims[0] = m, dims[1] = k, dims[2] = l, dims[3] = n;
    return 0;
  }

  return - 1;
}


int set_threads(int j) {
  if (j > 0) {
    num_threads = j;
    return 0;
  }

  return -1;
}

int set_type(int i) {
  if (i > -1 && i <= 1) {
    typ = i;
    return 0;
  }

  return -1;
}


int unroll_matmult() {
 
  unroll = 1;
  block2d_matmul();
  unroll = 0;

  return 0;
}


int set_total_cores(int i) {

  if (i > 0) {
    total_cores = i;
    return 0;
  }

  return -1;
}
