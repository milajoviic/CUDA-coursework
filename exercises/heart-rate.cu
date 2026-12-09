%%cuda
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define ALFA 10.0
#define TILE_DIM 32
#define N 64
#define THREADS_PER_BLOCK 32
#define R 1

__global__ void otkucajiSrca(const float* a, int n, int *rezultat, float alfa)
{
    __shared__ float sniz[TILE_DIM+2*R];
    int global_idx = blockIdx.x*TILE_DIM+threadIdx.x-R;
    int thread_idx = threadIdx.x;

    sniz[thread_idx] = (global_idx>=0 && global_idx<n) ? a[global_idx] : 0;
    __syncthreads();

    if(thread_idx>=R && thread_idx<TILE_DIM+R && global_idx>=0 && global_idx<n)
    {
        float levi = sniz[thread_idx-1];
        float desni = sniz[thread_idx+1];
        float trenutni = sniz[thread_idx];
        if(trenutni>levi && trenutni>desni && trenutni>alfa)
            atomicAdd(rezultat, 1);
    }
}

int main()
{
    float *h_a, *d_a;
    int h_rez = 0;
    int *d_rez;
    srand(time(NULL));

    h_a = (float*)malloc(N*sizeof(float));
    for(int i=0; i<N; i++)
        h_a[i] = (float)(rand()%100);

    cudaMalloc((void**)&d_a, N*sizeof(float));
    cudaMalloc((void**)&d_rez, sizeof(int));
    cudaMemcpy(d_a, h_a, N*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rez, &h_rez, sizeof(int), cudaMemcpyHostToDevice);

    int threads = (TILE_DIM+2*R);
    int blocks = ((N+THREADS_PER_BLOCK-1)/THREADS_PER_BLOCK);
    otkucajiSrca<<<blocks, threads>>>(d_a, N, d_rez, ALFA);
    cudaMemcpy(&h_rez, d_rez, sizeof(int), cudaMemcpyDeviceToHost);

    printf("EKG signal:\n");
    for(int i=0; i<N; i++) printf("%.1f\t", h_a[i]);

    printf("\n");

    printf("broj otkucaja srca: %d\n", h_rez);

    cudaFree(d_a);
    cudaFree(d_rez);
    free(h_a);
    return 0;
}
