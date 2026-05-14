#include<cuda_runtime.h>
#include<stdio.h>
#include<sys/time.h> //测试向量加法的核函数

//CUDA内置变量：
//一个线程需要两个内置的坐标变量来唯一标识(threadIdx,blockIdx)
//gridDim 1个grid中有多少个block
//blockDim 1个block中有多少个线程
//blockIdx 当前线程所属block序号
//threadIdx 当前线程在当前block中的序号
//kernel_name<<<4,8>>>(argument list) 每8个元素一个块，有4个块，共32个元素

#define CHECK(call)                                                          \
{                                                                            \
    const cudaError_t error = call;                                          \
    if(error != cudaSuccess)                                                 \
    {                                                                        \
        printf("Error: %s:%d, ",__FILE__,__LINE__);                          \
        printf("code:%d, reason: %s\n",error,cudaGetErrorString(error));     \
        exit(1);                                                             \
    }                                                                        \
}                  

void checkResult(float *hostRef,float *gpuref,const int n){
    double epsilon = 1.0E-8;
    bool match = 1;
    for(int i = 0;i < n;i++){
        if(abs(hostRef[i]-gpuref[i])>epsilon){
            match = 0;
            printf("Array do not match!\n");
            printf("host %5.2f gpu %5.2f at current %d\n",hostRef[i],gpuref[i],i);
            break;
        }
    }
    if(match) printf("Arrays match!\n\n");
}

void initialData(float *ip,int size){
    //为随机数生成不同的种子
    time_t t;
    srand((unsigned) time(&t));
    for(int i = 0;i < size;i++){
        ip[i] = (float) ( rand() & 0xFF) / 10.0f;
    }
}

void sumArrayOnHost(float *A,float *B,float *C,const int n){
    for(int i = 0;i<n;i++){
        C[i] = A[i]+B[i];
    }
}

// __global__ void sumArrayOnGPU(float *A,float *B,float *C){
//     int i = threadIdx.x;
//     C[i] = A[i]+B[i];
// }

// int main(int argc ,char **argv){
//     printf("%s Starting...\n",argv[0]);
//     int dev = 0;
//     cudaSetDevice(dev);

//     int nElem = 1023;
//     printf("Vector size %d\n",nElem);
//     size_t nBytes = nElem * sizeof(float);//开辟主机内存

//     float *h_A,*h_B,*hostRef,*gpuRef;
//     h_A = (float *)malloc(nBytes);
//     h_B = (float *)malloc(nBytes);
//     hostRef = (float *)malloc(nBytes);
//     gpuRef = (float *)malloc(nBytes);

//     //在主机端初始化数据
//     initialData(h_A,nElem);
//     initialData(h_B,nElem);

//     memset(hostRef,0,nBytes);
//     memset(gpuRef,0,nBytes);

//     //开辟设备全局内存
//     float *d_A,*d_B,*d_C;
//     cudaMalloc((float **)&d_A,nBytes);
//     cudaMalloc((float **)&d_B,nBytes);
//     cudaMalloc((float **)&d_C,nBytes);

//     //从主机到设备转移数据
//     cudaMemcpy(d_A,h_A,nBytes,cudaMemcpyHostToDevice);
//     cudaMemcpy(d_B,h_B,nBytes,cudaMemcpyHostToDevice);

//     //调用在主机端的内核
//     dim3 block(nElem);
//     dim3 grid(nElem/block.x);

//     sumArrayOnGPU<<<grid,block>>>(d_A,d_B,d_C);
//     printf("Execution configuration <<<%d,%d>>>\n",grid.x,block.x);

//     //复制内核的结果到主机端
//     cudaMemcpy(gpuRef,d_C,nBytes,cudaMemcpyDeviceToHost);

//     //在主机端为结果检查添加张量
//     sumArrayOnHost(h_A,h_B,hostRef,nElem);

//     //检查设备结果
//     checkResult(hostRef,gpuRef,nElem);

//     cudaFree(d_A);
//     cudaFree(d_B);
//     cudaFree(d_C);

//     free(h_A);
//     free(h_B);
//     free(hostRef);
//     free(gpuRef);

//     return 0;
// }

// __global__ void sumArrayOnGPU(float *A,float *B,float *C,const int n){
//     int i = blockIdx.x*blockDim.x+threadIdx.x;
//     if(i<n) C[i] = A[i]+B[i];
// }

double cpuSecond(){
    struct timeval tp;
    gettimeofday(&tp,NULL);
    return ((double)tp.tv_sec+(double)tp.tv_usec*1.e-6);
}

__global__ void sumArrayOnGPU(float *A,float *B,float *C,int nx,int ny){
    unsigned int ix = threadIdx.x + blockDim.x*blockIdx.x;
    if(ix<nx){
        for(int iy=0;iy<ny;iy++){
            int idx = iy*nx+ix;
            C[idx] = A[idx]+B[idx];
        }
    }
}

int main(int argc ,char **argv){
    printf("%s Starting...\n",argv[0]);
    int dev = 0;
    cudaDeviceProp deviceProp;
    CHECK(cudaGetDeviceProperties(&deviceProp,dev));
    printf("Using Device %d:%s\n",dev,deviceProp.name);
    CHECK(cudaSetDevice(dev));


    int nElem = 1<<24;
    printf("Vector size %d\n",nElem);
    size_t nBytes = nElem * sizeof(float);//开辟主机内存

    float *h_A,*h_B,*hostRef,*gpuRef;
    h_A = (float *)malloc(nBytes);
    h_B = (float *)malloc(nBytes);
    hostRef = (float *)malloc(nBytes);
    gpuRef = (float *)malloc(nBytes);

    double iStart,iElaps;

    //在主机端初始化数据
    iStart = cpuSecond();
    initialData(h_A,nElem);
    initialData(h_B,nElem);
    iElaps = cpuSecond() - iStart;

    memset(hostRef,0,nBytes);
    memset(gpuRef,0,nBytes);

    iStart = cpuSecond();
    sumArrayOnHost(h_A,h_B,hostRef,nElem);
    iElaps = cpuSecond() - iStart;

    //开辟设备全局内存
    float *d_A,*d_B,*d_C;
    cudaMalloc((float **)&d_A,nBytes);
    cudaMalloc((float **)&d_B,nBytes);
    cudaMalloc((float **)&d_C,nBytes);

    //从主机到设备转移数据
    cudaMemcpy(d_A,h_A,nBytes,cudaMemcpyHostToDevice);
    cudaMemcpy(d_B,h_B,nBytes,cudaMemcpyHostToDevice);

    //调用在主机端的内核
    int iLen = 256;
    dim3 block(iLen,1);
    dim3 grid((nElem+block.x-1)/block.x,1);

    iStart = cpuSecond();
    sumArrayOnGPU<<<grid,block>>>(d_A,d_B,d_C,nElem,2);
    cudaDeviceSynchronize();
    iElaps = cpuSecond() - iStart;
    printf("sumArrayOnGPU <<<(%d,%d),(%d,%d)>>> Time elapsed %f sec\n",
            grid.x,grid.y,block.x,block.y,iElaps);

    //复制内核的结果到主机端
    cudaMemcpy(gpuRef,d_C,nBytes,cudaMemcpyDeviceToHost);

    //检查设备结果
    checkResult(hostRef,gpuRef,nElem);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    free(h_A);
    free(h_B);
    free(hostRef);
    free(gpuRef);

    return 0;
}