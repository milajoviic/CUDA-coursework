%%cuda
#include <stdio.h>
#include <stdlib.h>
#define PASSWORD_LEN 32
#define N 2
#define THREADS_PER_BLOCK 32
__constant__ char L[PASSWORD_LEN];

__global__ void nadjiSifru(const char* B, int dim, int* found)
{
    int thread_index = blockIdx.x*blockDim.x+threadIdx.x;
    int stride =  gridDim.x*blockDim.x;
    for(int i=thread_index; i<dim; i++)
    {
       const char* temp = B+i*PASSWORD_LEN;
       bool f = true;
       for(int k=0; k<PASSWORD_LEN; k++)
       {
           if(temp[k]!=L[k])
           {
               f = false;
               break;
           }
       }
       if(f)
          atomicExch(found, 1);
    }
}

int main()
{
    char* h_b = (char*)malloc(N*PASSWORD_LEN);
    char h_l[PASSWORD_LEN];
    int h_found = 0;
    int* d_found;
    char* d_b;
    int size = N*PASSWORD_LEN;

    for(int i=0; i<N; i++)
    {
      char buff[PASSWORD_LEN];
      snprintf(buff, PASSWORD_LEN, "lozinka%d", i);   // npr. "lozinka0", "lozinka1"...
      memset(h_b+i*PASSWORD_LEN, 0, PASSWORD_LEN);
      memcpy(h_b+i*PASSWORD_LEN, buff, strlen(buff));  // memcpy, ne strncpy (izbegava upozorenja, isti efekat)
    }

    char unos[PASSWORD_LEN] = "lozinka1";
    memset(h_l, 0, PASSWORD_LEN);
    memcpy(h_l, unos, strlen(unos));

    cudaMalloc((void**)&d_b, size);
    cudaMalloc((void**)&d_found, sizeof(int));
    cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_found, &h_found, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(L, h_l, PASSWORD_LEN);

    //poziv kernela;
    int threads = N;
    int blocks = (threads + THREADS_PER_BLOCK - 1)/THREADS_PER_BLOCK;
    nadjiSifru<<<blocks, threads>>>(d_b, N, d_found);
    cudaMemcpy(&h_found, d_found, sizeof(int), cudaMemcpyDeviceToHost);
    if(h_found == 1)
        printf("Postoji bezbedonosni rizik, poklapa se Vasa lozinka sa nekom iz baze\n");
    else
        printf("sve ok\n");

    cudaFree(d_b);
    cudaFree(d_found);
    free(h_b);
    return 0;
}
