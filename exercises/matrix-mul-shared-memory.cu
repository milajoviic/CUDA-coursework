%%cuda
#include <stdio.h>
#include <stdlib.h>
#define N 4
#define TILE_WIDTH (N/2)

__global__ void MatMulKernel(int* a, int* b, int* c, int n)
{
    __shared__ int ash[TILE_WIDTH][TILE_WIDTH];
    _shared__ int bsh[TILE_WIDTH][TILE_WIDTH];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int Row = by * TILE_WIDTH + ty;
    int Col = bx * TILE_WIDTH + tx;
    int Pvalue = 0;

    for(int phase=0; phase<n/TILE_WIDTH; phase++)
    {
        ash[ty][tx]=a[Row*n+(phase*TILE_WIDTH+tx)];
        bsh[ty][tx]=b[(phase*TILE_WIDTH+ty)*n+Col];
        syncthreads();
        for(int k=0; k<TILE_WIDTH; ++k)
          Pvalue+=ash[ty][k]*bsh[k][tx];
        syncthreads();
    }
    c[Row*n+Col] = Pvalue;
}

int main()
{
    int h_a[N * N], h_b[N * N], h_c[N * N];
    for (int i = 0; i < N * N; i++) {
        h_a[i] = i;
        h_b[i] = 1;
    }

    int *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, N * N * sizeof(int));
    cudaMalloc(&d_b, N * N * sizeof(int));
    cudaMalloc(&d_c, N * N * sizeof(int));

    cudaMemcpy(d_a, h_a, N * N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, N * N * sizeof(int), cudaMemcpyHostToDevice);

    dim3 block(TILE_WIDTH, TILE_WIDTH);
    dim3 grid(N / (TILE_WIDTH), N / (TILE_WIDTH));
    MatMulKernel<<<grid, block>>>(d_a, d_b, d_c, N);

    cudaMemcpy(h_c, d_c, N * N * sizeof(int), cudaMemcpyDeviceToHost);

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++)
            printf("%d ", h_c[i * N + j]);
        printf("\n");
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    return 0;
}
