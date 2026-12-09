%%cuda
#include <stdio.h>
#include <stdlib.h>
#define BLOCK_SIZE 32
#define N 64

__global__ void suma(int* a, int* b, int* c, int n)
{
    int index = threadIdx.x + blockDim.x*blockIdx.x;
    int stride = blockDim.x*gridDim.x;
    for(int i=index; i<n; i+=stride){
        c[i]=a[i]+b[i];
        printf("thread: %d, element:[%d]\n", index, i);
    }
}

int main()
{
    int* h_a, *h_b, *h_c;
    int* d_a, *d_b, *d_c;
    int size = N*sizeof(int);
    h_a=(int*)malloc(size);
    h_b=(int*)malloc(size);
    h_c=(int*)malloc(size);
    for(int i=0; i<N; i++)
    {
        h_a[i] = i+1;
        h_b[i] = 1;
        h_c[i] = 0;
    }
    cudaMalloc((void**)&d_a, size);
    cudaMalloc((void**)&d_b, size);
    cudaMalloc((void**)&d_c, size);
    cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_c, h_c, size, cudaMemcpyHostToDevice);

    dim3 blocks(1,1,1);
    dim3 threads(BLOCK_SIZE, 1, 1);
    suma<<<blocks, threads>>>(d_a, d_b, d_c, N);

    cudaMemcpy(h_c, d_c, size, cudaMemcpyDeviceToHost);

    for(int i=0; i<N; i++)
    {
        printf("%d\t", h_c[i]);
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_a);
    free(h_b);
    free(h_c);
    return 0;
}
