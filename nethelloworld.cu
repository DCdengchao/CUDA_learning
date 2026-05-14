#include<cuda_runtime.h>
#include<cuda.h>
#include<stdio.h>
#include<sys/time.h>

__global__ void nethello(int const size,int depth){
    int tid = threadIdx.x;
    printf("Recursion=%d:Hello World from thread %d block %d\n",depth,tid,blockIdx.x);
    if(size==1) return;
    int nt = size>>1;
    if(tid==0 && nt>0){
        nethello<<<1,nt>>>(nt,++depth);
        printf("-------> nested execution depth:%d\n",depth);
    }
}

int main(int agrc,char **argv){
    int dev = 0;
    cudaDeviceProp deviceprop;
    cudaGetDeviceProperties(&deviceprop,dev);
    cudaSetDevice(dev);
    int size = 1<<10;
    int blocksize = 8;
    dim3 block(blocksize,1);
    dim3 grid(1,2);

    size_t bytes = size*sizeof(int);
    int *hi = (int *)malloc(bytes);
    int *ho = (int *)malloc(bytes);

    int *di;
    int *dod;
    cudaMalloc((void**)&di,bytes);
    cudaMalloc((void**)&dod,bytes);

    cudaMemcpy(di,hi,bytes,cudaMemcpyHostToDevice);
    nethello<<<grid,block>>>(8,0);
    cudaMemcpy(ho,dod,bytes,cudaMemcpyDeviceToHost);
    
    cudaFree(di);
    cudaFree(dod);

    free(hi);
    free(ho);

    return 0;

}