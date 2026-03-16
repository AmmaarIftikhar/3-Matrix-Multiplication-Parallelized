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

int main(int argc, char** argv) {
  if (argc != 7) {
    perror("arg count not satisfied");
    return -1;
  }

  void** matrices[4];
  
  // terminal args reads & var decl
  int dims[4], tot_threads = 1;
  
  int m = atoi(argv[1]), k = atoi(argv[2]);
  int l = atoi(argv[3]), n = atoi(argv[4]);
  char* type = argv[5];
  struct timeval tval_before, tval_after, tval_result[3];
  
  if (set_dims(m, k, l, n) < 0) {
    perror("Non-positive value for matrix size.\n");
    return 2;
  }

  tot_threads = atoi(argv[6]);
  
  if (set_threads(atoi(argv[6])) == -1) {
    perror("Not valid argument for thread count.\n");
    return 2;
  }

  if (strcmp(type, "double") == 0) {
      set_type(1);
  } else if (strcmp(type, "float") == 0) {
      set_type(0);
  } else {
    perror("Not valid argument for type (float or double).\n");
    return 2;
  }
  
  set_dims(m, k, l, n);
  dims[0] = m, dims[1] = k, dims[2] = l, dims[3] = n;
  srand(1558); // 540351558

  
  for (int i = 0; i < 3; i++) {
    matrices[i] = (void**) allocate_array(dims[i], dims[i+1], 1);
    set_matrix(matrices[i], i);
  }
  

  void** R2 =  (void**) allocate_array(dims[0], dims[3], 0);
    
  set_matrix(R2, 3);
  
  gettimeofday(&tval_before, NULL);
  if (tot_threads > 1) {
    block2d_matmul();
  } else {
    serial_matmul();
  }
  gettimeofday(&tval_after, NULL);
  timersub(&tval_after, &tval_before, &tval_result[1]);

  printf("Time elapsed: %ld.%06ld\n", (long int)tval_result[1].tv_sec, (long int)tval_result[1].tv_usec);
  
  for (int i =0; i < 3; i++)
    delete_matrix(matrices[i], dims[i]);

  delete_matrix(R2, dims[0]);
  
  return 0;
}
