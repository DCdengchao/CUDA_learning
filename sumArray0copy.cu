#include<cuda_runtime.h>
#include<stdio.h>

void checkResult(float *href,float *gpuref,const int N){
    double ep = 1.0E-8;
    for(int i=0;i<N;i++){
        if(abs(href[i]-gpuref[i])>ep){
            printf("Arrays do not match!\n");
            printf("host %5.2f gpu %5.2f at current %d\n", href[i],
                    gpuref[i], i);
            break;
        }
    }
    return;
}

void initialData(float *ip,int size){
    int i;
    for(i=0;i<size;i++){
        ip[i] = (float)(rand()&0xFF)/10.0f;
    }
    return;
}

void sumArraysOnHost(float *a,float *b,float *c,const int N){
    for(int i =0;i<N;i++){
        c[i] = a[i] + b[i];
    }
}

__global__ void sumArrays(float *a,float *b,float *c,const int N){
    int idx = blockDim.x*blockIdx.x + threadIdx.x;
    if(idx<N) c[idx] = a[idx]+b[idx];
}

__global__ void sumArrays0copy(float *a,float *b,float *c,const int N){
    int idx = blockDim.x*blockIdx.x + threadIdx.x;
    if(idx<N) c[idx] = a[idx]+b[idx];
}

int main(int argc,char ** argv){
    int dev = 0;
    cudaSetDevice(dev);


    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp,dev);
  
    if(!deviceProp.canMapHostMemory){
        printf("Device %d does not support mapping CPU host memory!\n",dev);

    cudaDeviceReset();
    exit(EXIT_SUCCESS);
    }
    printf("Using Device %d: %s ", dev, deviceProp.name);

    int ipower = 10;
    if(argc > 1) ipower = atoi(argv[1]);
    int nElem = 1<<ipower;
    size_t nBytes = nElem*sizeof(float);
    if (ipower < 18)
    {
        printf("Vector size %d power %d  nbytes  %3.0f KB\n", nElem, ipower,
               (float)nBytes / (1024.0f));
    }
    else
    {
        printf("Vector size %d power %d  nbytes  %3.0f MB\n", nElem, ipower,
               (float)nBytes / (1024.0f * 1024.0f));
    }


    float *h_a,*h_b,*href,*gpuref;
    h_a = (float *)malloc(nBytes);
    h_b = (float *)malloc(nBytes);
    href = (float *)malloc(nBytes);
    gpuref = (float *)malloc(nBytes);

    initialData(h_a,nElem);
    initialData(h_b,nElem);
    memset(href,0,nBytes);
    memset(gpuref,0,nBytes);

    sumArraysOnHost(h_a,h_b,href,nElem);

    float *d_a,*d_b,*d_c;
    cudaMalloc((void **)&d_a,nBytes);
    cudaMalloc((void **)&d_b,nBytes);
    cudaMalloc((void **)&d_c,nBytes);

    cudaMemcpy(d_a,h_a,nBytes,cudaMemcpyHostToDevice);
    cudaMemcpy(d_b,h_b,nBytes,cudaMemcpyHostToDevice);

    int iLen = 512;
    dim3 block(iLen);
    dim3 grid((nElem+block.x-1)/block.x);

    sumArrays<<<grid,block>>>(d_a,d_b,d_c,nElem);

    cudaMemcpy(gpuref,d_c,nBytes,cudaMemcpyDeviceToHost);

    checkResult(href,gpuref,nElem);

    cudaFree(d_a);
    cudaFree(d_b);
    free(h_a);
    free(h_b);

    cudaHostAlloc((void **)&h_a,nBytes,cudaHostAllocMapped);
    cudaHostAlloc((void **)&h_b,nBytes,cudaHostAllocMapped);

    initialData(h_a,nElem);
    initialData(h_b,nElem);
    memset(href,0,nBytes);
    memset(gpuref,0,nBytes);

    cudaHostGetDevicePointer((void **)&d_a,(void *)h_a,0);
    cudaHostGetDevicePointer((void **)&d_b,(void *)h_b,0);

    sumArraysOnHost(h_a,h_b,href,nElem);
    sumArrays0copy<<<grid,block>>>(d_a,d_b,d_c,nElem);

    cudaMemcpy(gpuref,d_c,nBytes,cudaMemcpyDeviceToHost);

    checkResult(href,gpuref,nElem);

    cudaFree(d_c);
    cudaFreeHost(h_a);
    cudaFreeHost(h_b);

    free(href);
    free(gpuref);

    cudaDeviceReset();
    return EXIT_SUCCESS;

}