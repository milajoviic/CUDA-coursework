%%cuda
#include <stdio.h>
#include <stdlib.h>
#define M 32
#define N 5
#define PRAG 0.5
#define THREADS_PER_BLOCK 32

__global__ void zalivanjeBiljaka(float *biljka, int n, int m, float prag, int *period) //biljka je zapravo jedna vrsta matrice a.
{
    int idx = blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=m) return;
    int brojac = 0;
    for(int i=n; i>0; i--)
    {
        float trenutni = biljka[idx*n+i];
        float predhodni = biljka[(idx*n+i)-1];
        bool nedovoljno = false;
        nedovoljno = (trenutni<predhodni && trenutni<prag) ? true : false;
        if(nedovoljno) brojac++;
    }
    period[idx] = brojac;
}

int main()
{
    float *h_a, *d_a;
    int *h_rez, *d_rez;
    int size = N*M*sizeof(float);
    int size_niz = M*sizeof(int);

    h_a = (float*)malloc(size);
    h_rez = (int*)malloc(size);
    for(int i=0; i<M; i++)
        for(int j=0; j<N; j++)
            h_a[i*N+j] = 3*i+j+0.09;
    cudaMalloc((void**)&d_a, size);
    cudaMalloc((void**)&d_rez, size_niz);
    cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);

    int threads = M;
    int blocks = (threads+THREADS_PER_BLOCK-1)/THREADS_PER_BLOCK;
    zalivanjeBiljaka<<<blocks, threads>>>(d_a, N, M, PRAG, d_rez);
    cudaMemcpy(h_rez, d_rez, size_niz, cudaMemcpyDeviceToHost);

    for(int i=0; i<M; i++)
        printf("%d\t", h_rez[i]);
    printf("\n");

    cudaFree(d_a);
    cudaFree(d_rez);
    free(h_a);
    free(h_rez);
    return 0;
}
