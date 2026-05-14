#include<stdio.h>
#include<cuda_runtime.h>
#include<cuda.h>
#include<sys/time.h>

#define CHECK(call)                                                             \
{                                                                               \
    const cudaError_t error = call;                                             \
    if(error != cudaSuccess)                                                    \
    {                                                                           \
        printf("Error:%s:%d, ",__FILE__,__LINE__);                              \
        printf("code:%d,reason:%s\n",error,cudaGetErrorString(error));          \
        exit(-10*error);                                                        \
    }                                                                           \
} 

double seconds(){
    struct timeval tp;
    gettimeofday(&tp,NULL);
    return ((double)tp.tv_sec+(double)tp.tv_usec*1.e-6);
}

void checkResult(float *hostref,float *gpuref,const int N){
    double e =  1.0E-8;
    bool match = 1;

    for(int i=0;i<N;i++){
        if(abs(hostref[i]-gpuref[i])>e){
            match = 0;
            printf("different on %dth element:host %f gpu %f\n",i
                ,hostref[i],gpuref[i]);
            break;
        }
    }
    if(!match) printf("Arrays do not match.\n\n");
}

void initialData(float *ip ,int size){
    for(int i=0;i<size;i++){
        ip[i] = (float)(rand() & 0xFF)/100.0f;
    }
    return;
}

void sumArraysOnHost(float *a,float *b,float *c,const int n,int offset){
    for(int i=offset,k=0;i<n;i++,k++){
        c[k] = a[i]+b[i];
    }
}

__global__ void warmup(float *a,float *b,float *c,const int n,int offset){
    unsigned int i = blockIdx.x*blockDim.x+threadIdx.x;
    unsigned int k = i+offset;
    
    if(k<n) c[i] = a[k]+b[k];
}

__global__ void readOffset(float *a,float *b,float *c,const int n,int offset){
    unsigned int i = blockDim.x*blockIdx.x+threadIdx.x;
    unsigned int k = i+offset;

    if(k<n) c[i] = a[k]+b[k];
}

int main(int argc,char **argv){
    int dev = 0;
    cudaDeviceProp deviceprop;
    cudaGetDeviceProperties(&deviceprop,dev);
    printf("%s starting reduction at ",argv[0]);
    printf("device %d: %s ",dev,deviceprop.name);
    cudaSetDevice(dev);

    int nElem = 1<<20;
    printf(" with array size %d\n",nElem);
    size_t nBytes = nElem *sizeof(float);

    int blocksize = 512;
    int offset = 0;
    if(argc>1) offset = atoi(argv[1]);
    if(argc>2) blocksize = atoi(argv[2]);

    dim3 block(blocksize,1);
    dim3 grid((nElem+block.x-1)/block.x,1);

    float *h_A = (float *)malloc(nBytes);
    float *h_B = (float *)malloc(nBytes);
    float *hostRef = (float *)malloc(nBytes);
    float *gpuRef  = (float *)malloc(nBytes);

    initialData(h_A, nElem);
    memcpy(h_B, h_A, nBytes);

    sumArraysOnHost(h_A, h_B, hostRef, nElem, offset);

    float *d_A, *d_B, *d_C;
    CHECK(cudaMalloc((float**)&d_A, nBytes));
    CHECK(cudaMalloc((float**)&d_B, nBytes));
    CHECK(cudaMalloc((float**)&d_C, nBytes));

    CHECK(cudaMemcpy(d_A, h_A, nBytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B, h_A, nBytes, cudaMemcpyHostToDevice));
    
    double iStart = seconds();
    warmup<<<grid, block>>>(d_A, d_B, d_C, nElem, offset);
    CHECK(cudaDeviceSynchronize());
    double iElaps = seconds() - iStart;
    printf("warmup     <<< %4d, %4d >>> offset %4d elapsed %f sec\n", grid.x,
           block.x, offset, iElaps);
    CHECK(cudaGetLastError());

    iStart = seconds();
    readOffset<<<grid, block>>>(d_A, d_B, d_C, nElem, offset);
    CHECK(cudaDeviceSynchronize());
    iElaps = seconds() - iStart;
    printf("readOffset <<< %4d, %4d >>> offset %4d elapsed %f sec\n", grid.x,
           block.x, offset, iElaps);
    CHECK(cudaGetLastError());

    CHECK(cudaMemcpy(gpuRef, d_C, nBytes, cudaMemcpyDeviceToHost));
    checkResult(hostRef, gpuRef, nElem - offset);

    CHECK(cudaFree(d_A));
    CHECK(cudaFree(d_B));
    CHECK(cudaFree(d_C));
    free(h_A);
    free(h_B);

    CHECK(cudaDeviceReset());
    return EXIT_SUCCESS;
}