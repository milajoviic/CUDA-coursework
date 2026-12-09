%%cuda
#include <stdio.h>
#include <stdlib.h>
#define N 4
#define TILE_WIDTH N/2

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
    return 0;
}
