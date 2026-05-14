//组织并行进程
//对于一个二维示例来说，需要管理三种索引
//线程和块索引；矩阵中给定点的坐标；全局线性内存中的偏移量
//对于一个给定的线程，首先可以通过把线程和块索引映射到矩阵坐标上来获取线程块
//和线程索引的全局内存偏移量，然后把这些矩阵坐标映射到全局内存的存储单元中。
//第一步，用以下公式把线程和块索引映射到矩阵坐标上：
//ix = threadIdx.x + blockIdx.x * blockDim.x
//iy = threadIdx.y + blockIdx.y * blockDim.y
//第二步，用以下公式把矩阵坐标映射到全局内存中的索引/存储单元上：
//idx = iy * nx + ix
#include<cuda_runtime.h>
#include<stdio.h>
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

void initialInt(int *ip,int size){
    for(int i=0;i<size;i++){
        ip[i]=i;
    }
}

void printMatrix(int *C,const int nx,const int ny){
    int *ic = C;
    printf("\nMatrix:(%d.%d)\n",nx,ny);
    for(int iy=0;iy<ny;iy++){
        for(int ix=0;ix<nx;ix++){
            printf("%3d",ic[ix]);
        }
        ic += nx;
        printf("\n");
    }
    printf("\n");
}

__global__ void printThreadIndex(int *A,const int nx,const int ny){
    int ix = threadIdx.x + blockIdx.x * blockDim.x;
    int iy = threadIdx.y + blockIdx.y * blockDim.y;
    unsigned int idx = iy*nx + ix;
    printf("thread_id(%d,%d) block_id(%d,%d) coordinate(%d,%d) "
    "global index %2d ival %2d\n",threadIdx.x,threadIdx.y,blockIdx.x
    ,blockIdx.y,ix,iy,idx,A[idx]);
}

// int main(int argc,char **argv){
//     printf("%s Starting...\n",argv[0]);

//     //获取设备信息
//     int dev = 0;
//     cudaDeviceProp deviceProp;
//     CHECK(cudaGetDeviceProperties(&deviceProp,dev));
//     printf("Using Device %d:%s\n",dev,deviceProp.name);
//     CHECK(cudaSetDevice(dev));

//     //设置矩阵维度
//     int nx = 8;
//     int ny = 6;
//     int nxy =  nx*ny;
//     int nBytes = nxy * sizeof(float);

//     //开辟主机内存
//     int *h_A;
//     h_A = (int *)malloc(nBytes);

//     //用整形初始化主机矩阵
//     initialInt(h_A,nxy);
//     printMatrix(h_A,nx,ny);

//     //开辟设备内存
//     int *d_MatA;
//     cudaMalloc((void **)&d_MatA,nBytes);

//     //从主机到内存转移数据
//     cudaMemcpy(d_MatA,h_A,nBytes,cudaMemcpyHostToDevice);

//     //设置执行配置
//     dim3 block(4,2);
//     dim3 grid((nx+block.x-1)/block.x,(ny+block.y-1)/block.y);

//     //调用内核
//     printThreadIndex<<<grid,block>>>(d_MatA,nx,ny);
//     cudaDeviceSynchronize();

//     //释放主机和设备的内存
//     cudaFree(d_MatA);
//     free(h_A);

//     //重置设备
//     cudaDeviceReset();

//     return 0;
// }

double cpuSecond(){
    struct timeval tp;
    gettimeofday(&tp,NULL);
    return ((double)tp.tv_sec+(double)tp.tv_usec*1.e-6);
}

void initialData(float *ip,int size){
    //为随机数生成不同的种子
    time_t t;
    srand((unsigned) time(&t));
    for(int i = 0;i < size;i++){
        ip[i] = (float) ( rand() & 0xFF) / 10.0f;
    }
}

void initialDataInt(int *ip,int size){
    time_t t;
    srand((unsigned) time(&t));
    for(int i=0;i<size;i++){
        ip[i] = (int)( rand() & 0xFF);
    }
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

void checkResultInt(int *hostRef,int *gpuref,const int n){
    double epsilon = 1.0E-8;
    bool match = 1;
    for(int i = 0;i < n;i++){
        if(abs(hostRef[i]-gpuref[i])>epsilon){
            match = 0;
            printf("Array do not match!\n");
            printf("host %d gpu %d at current %d\n",hostRef[i],gpuref[i],i);
            break;
        }
    }
    if(match) printf("Arrays match!\n\n");
}

void sumMatrixOnHost(float *A,float *B,float *C,const int nx,const int ny){
    //分别指向矩阵的起始位置
    float *ia=A;
    float *ib=B;
    float *ic=C;

    for(int iy=0;iy<ny;iy++){
        for(int ix=0;ix<nx;ix++){
            ic[ix] = ia[ix]+ib[ix];            
        }
        ia += nx;ib += nx; ic += nx;//指针移到下一行
    }
}

void sumMatrixOnHostInt(int *A,int *B,int *C,const int nx,const int ny){
    int *ia=A;
    int *ib=B;
    int *ic=C;

    for(int iy=0;iy<ny;iy++){
        for(int ix=0;ix<nx;ix++){
            ic[ix] = ia[ix]+ib[ix];            
        }
        ia += nx;ib += nx; ic += nx;
    }
}

////使用一个二维网格和二维块的矩阵加法
__global__ void sumMatrixOnGPU2D(float *MatA,float *MatB,float *MatC,
    int nx,int ny){
        unsigned int ix = threadIdx.x+blockIdx.x*blockDim.x;
        unsigned int iy = threadIdx.y+blockIdx.y*blockDim.y;
        unsigned int idx = iy*nx+ix;
        if(ix<nx && iy<ny){
            MatC[idx] = MatA[idx]+MatB[idx];
        }
    }

//应用于整型
__global__ void sumMatrixOnGPU2DInt(int *a,int *b,int *c,int nx,int ny){
    unsigned int ix = threadIdx.x +blockDim.x*blockIdx.x;
    unsigned int iy = threadIdx.y +blockDim.y*blockIdx.y;
    unsigned int idx = iy*ny+ix;
    if(ix<nx && iy<ny){
        c[idx] =a[idx]+b[idx];
    }
}

//使用一个一维网格和一维块的矩阵加法
//每个线程处理ny个元素
__global__ void sumMatrixOnGPU1D(float *MatA,float *MatB,float *MatC,
    int nx,int ny){
        unsigned int ix = threadIdx.x + blockIdx.x*blockDim.x;
        if(ix<nx){
            for(int iy=0;iy<ny;iy++){
                int idx = iy*nx + ix;
                MatC[idx] = MatA[idx]+MatB[idx];
            }
        }
    }


//使用二维网格和一维块对矩阵求和
//每个线程只关注一个元素
__global__ void sumMatrixOnGPUMix(float *MatA,float *MatB,float *MatC,
    int nx,int ny){
        unsigned int ix = threadIdx.x + blockDim.x*blockIdx.x;
        unsigned int iy = blockIdx.y;
        unsigned int idx = iy*nx + ix;

        if(ix<nx && iy<ny){
            MatC[idx] = MatA[idx]+MatB[idx];
        }
    }

__global__ void sumMatrixOnGPUMixInt(int *a,int *b,int *c,int nx,int ny){
    unsigned int ix_s = (threadIdx.x + blockDim.x*blockIdx.x)*2;
    unsigned int iy = blockIdx.y;

    for(int i=0;i<2;i++){
        unsigned int ix = ix_s+i;
        if(ix<nx && iy<ny){
            unsigned int idx = iy*nx + ix;
            c[idx] = a[idx]+b[idx];
        }
    }
}


int main(int argc,char **argv){
    printf("%s Starting...\n",argv[0]);
    int dev = 0;
    cudaDeviceProp deviceprop;
    CHECK(cudaGetDeviceProperties(&deviceprop,dev));
    printf("Using Device %d:%s\n",dev,deviceprop.name);
    CHECK(cudaSetDevice(dev));

    int nx = 1<<14;
    int ny = 1<<14;
    int nxy = nx*ny;
    int nBytes = nxy * sizeof(int);
    printf("Matrix size:nx %d ny %d\n",nx,ny);

    int *ha,*hb,*host,*gpu; 
    ha = (int *)malloc(nBytes);
    hb = (int *)malloc(nBytes);
    host = (int *)malloc(nBytes);
    gpu = (int *)malloc(nBytes);

    double start = cpuSecond();
    initialDataInt(ha,nxy);
    initialDataInt(hb,nxy);
    double end = cpuSecond() - start;

    memset(host,0,nBytes);
    memset(gpu,0,nBytes);

    start = cpuSecond();
    sumMatrixOnHostInt(ha,hb,host,nx,ny);
    end = cpuSecond() - start;

    int *da,*db,*dc;
    cudaMalloc((void **)&da,nBytes);
    cudaMalloc((void **)&db,nBytes);
    cudaMalloc((void **)&dc,nBytes);

    cudaMemcpy(da,ha,nBytes,cudaMemcpyHostToDevice);
    cudaMemcpy(db,hb,nBytes,cudaMemcpyHostToDevice);

    dim3 block(32);
    dim3 grid((nx+2*block.x-1)/(2*block.x),ny);

    // start = cpuSecond();
    // sumMatrixOnGPU2DInt<<<grid,block>>>(da,db,dc,nx,ny);
    // end = cpuSecond() - start;

    // printf("sumMatrixOnGPU2DInt<<<(%d,%d),(%d,%d)>>>)elapsed %f sec\n",grid.x,
    //          grid.y,block.x,block.y,end);

    start = cpuSecond();
    sumMatrixOnGPUMixInt<<<grid,block>>>(da,db,dc,nx,ny);
    end = cpuSecond() - start;
    printf("sumMatrixOnGPU1DInt<<<(%d,%d),(%d,%d)>>>)elapsed %f sec\n",grid.x,
             grid.y,block.x,block.y,end);

    cudaMemcpy(gpu,dc,nBytes,cudaMemcpyDeviceToHost);

    checkResultInt(host,gpu,nxy);

    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);

    free(ha);
    free(hb);
    free(host);
    free(gpu);

    cudaDeviceReset();

    return 0;

}

// int main(int argc,char **argv){
//     printf("%s Starting...\n",argv[0]);

//     //设置设备
//     int dev = 0;
//     cudaDeviceProp deviceprop;//结构体 包含了一些设备的信息
//     CHECK(cudaGetDeviceProperties(&deviceprop,dev));//取得支持GPU计算装置的相关属性
//     printf("Using Device %d:%s\n",dev,deviceprop.name);
//     CHECK(cudaSetDevice(dev));//用来设置在哪个GPU上执行，只有一个GPU，则设置为0

//     //设置矩阵的大小
//     int nx = 1<<14;
//     int ny = 1<<14;
//     int nxy = nx*ny;
//     int nBytes = nxy * sizeof(float);
//     printf("Matrix size:nx %d ny %d\n",nx,ny);

//     //开辟主机内存
//     float *h_A,*h_B,*hostRef,*gpuRef;
//     h_A = (float *)malloc(nBytes);
//     h_B = (float *)malloc(nBytes);
//     hostRef = (float *)malloc(nBytes);//存储主机端结果
//     gpuRef = (float *)malloc(nBytes);//存储GPU结果

//     //在主机端初始化数据
//     double iStart = cpuSecond();
//     initialData(h_A,nxy);
//     initialData(h_B,nxy);
//     double iElaps = cpuSecond()- iStart;

//     memset(hostRef,0,nBytes);
//     memset(gpuRef,0,nBytes);//memset函数介绍
//                             //void *memset(void *str, int c, size_t n)
//                             //复制字符 c（一个无符号字符）到参数 str 所指向的字符串的前 n 个字符
//                             //对较大的结构体或数组进行清零操作的一种最快方法

//     //在主机端为结果检查添加矩阵
//     iStart = cpuSecond();
//     sumMatrixOnHost(h_A,h_B,hostRef,nx,ny);
//     iElaps = cpuSecond()-iStart;

//     //开辟设备全局内存
//     float *d_MatA,*d_MatB,*d_MatC;
//     cudaMalloc((void **) &d_MatA,nBytes);//在显存中分配(申请)一块大小为size的显存空间
//                                          //d_MatA:指向设备指针的指针(二级指针)，用于接收分配的内存地址
//                                          //nBytes:需分配的字节数
//     cudaMalloc((void **) &d_MatB,nBytes);
//     cudaMalloc((void **) &d_MatC,nBytes);

//     //从主机到设备转移数据
//     cudaMemcpy(d_MatA,h_A,nBytes,cudaMemcpyHostToDevice);//d_MatA:目标内存地址(主机或设备指针)
//                                                          //h_A：原内存地址(主机或设备指针)
//                                                          //nBytes：复制的字节数
//                                                          //传输方向枚举值
//     cudaMemcpy(d_MatB,h_B,nBytes,cudaMemcpyHostToDevice);
    
//     //在主机端调用内核
//     //二维网格二维块
//     // int dimx = 32;
//     // int dimy = 32;
//     // dim3 block(dimx,dimy);
//     // dim3 grid((nx+block.x-1)/block.x,(ny+block.y-1)/block.y);
//     //一维网格一维块
//     // dim3 block(32,1);
//     // dim3 grid((nx+block.x-1)/block.x,1);
//     //二维网格二维块
//     dim3 block(32);
//     dim3 grid((nx+block.x-1)/block.x,ny);

//     iStart = cpuSecond();
//     // sumMatrixOnGPU2D<<<grid,block>>>(d_MatA,d_MatB,d_MatC,nx,ny);
//     // sumMatrixOnGPU1D<<<grid,block>>>(d_MatA,d_MatB,d_MatC,nx,ny);
//     sumMatrixOnGPUMix<<<grid,block>>>(d_MatA,d_MatB,d_MatC,nx,ny);
//     cudaDeviceSynchronize();//确保所有之前发出的
//                             //与当前设备（GPU）关联的主机（CPU）线程中的 CUDA API 调用都已完成执行
//                             //我们需要确保在继续执行主机代码之前，之前的核函数或数据传输操作已经完成
//     iElaps = cpuSecond()-iStart;
//     // printf("sumMatrixOn2DGPU<<<(%d,%d),(%d,%d)>>>)elapsed %f sec\n",grid.x,
//     //         grid.y,block.x,block.y,iElaps);
//     // printf("sumMatrixOnGPU1D<<<(%d,%d),(%d,%d)>>>)elapsed %f sec\n",grid.x,
//     //         grid.y,block.x,block.y,iElaps);
//     printf("sumMatrixOnGPUMix<<<(%d,%d),(%d,%d)>>>)elapsed %f sec\n",grid.x,
//             grid.y,block.x,block.y,iElaps);
    
//     //复制内核结果返回主机端
//     cudaMemcpy(gpuRef,d_MatC,nBytes,cudaMemcpyDeviceToHost);

//     //检查设备结果
//     checkResult(hostRef,gpuRef,nxy);

//     cudaFree(d_MatA);
//     cudaFree(d_MatB);
//     cudaFree(d_MatC);

//     free(h_A);
//     free(h_B);
//     free(hostRef);
//     free(gpuRef);

//     //重新设置设备
//     //显式销毁并清理当前进程中与当前设备关联的所有资源 对此设备的任何后续 API 调用都将重新初始化设备
//     cudaDeviceReset();

//     return 0;

// }


