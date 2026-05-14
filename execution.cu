//GPU架构是围绕一个流式多处理器(SM)的可扩展阵列搭建的
//CUDA采用单指令多线程(SIMT)架构来管理和执行线程，每32个线程为一组，被称为线程束(warp)
//SIMT模型 每个线程都有自己的指令地址计数器；寄存器状态；可以有一个独立的执行路径
//一个线程块只能在一个SM上被调度
//一旦线程块在一个SM上被调度，就会保存在该SM上直到执行完成
//在同一时间，一个SM可以容纳多个线程块

//Feimi架构
//512个CUDA core    16个SM  64位的内存系统
//GigaThread来进行全局的调度给不同的SM
//Host interface（CPU与GPU的传输接口）是PCIE

//                                SM
//1个icache(instruction cache):存储指令
//2个warp调度器（可以切换不同的warp生成以及切换不同的warp在同一个SM上）和2个指令发射单元
//32768个32bit的register file存储thread local memory
//2*16个CUDA core   16个LD/ST单元   4个SFU单元
//L1 cache 和Shared Memory共用一块物理缓存 64KB
//uniform cache
//SM中的运算单元：
//每个CUDA core内有ALU(整形运算)和FPU(浮点运算)     FPU：MAD指令->更加精准的FMA指令
//load/store单元，支持统一地址空间。thread local memory,shared memory,global memory的统一
//SFU：支持复杂函数运算。只支持部分复杂函数，其余均通过拟合得到
//SM中的warp调度器和发射单元：
//每组16个CUDA core 
//每个warp schedule可以独立调度一组，每组花费2个周期（因此warpsize=32）
//总体上2个warp schedule，花费2个周期运行2个warp。latency是2个cycle，throughput是1warp每个cycle
//双发射来提升不同指令的并行度。浮点，整型，LD/ST，SFU可以并行；但双精度浮点不支持

//。。。。。。

//一个线程块中的线程束的数量=向上取整（一个线程块中线程的数量/线程束的大小）
//线程束分化：同一线程束中的线程执行不同的指令


//                       资源分配
//线程束的本地执行上下文主要由以下资源组成：程序计数器  寄存器  共享内存
//对于一个给定的内核，同时存在于同一个SM中的线程块和线程束的数量取决于
//在SM中可用的且内核所需的寄存器和共同内存的数量
//若每个线程消耗的寄存器越多，则可以放在一个SM中的线程束就越少
//如果可以减少内核消耗寄存器的数量，就可以同时处理更多的线程束
//若一个线程块消耗的共享内存越多，则在一个SM中可以被同时处理的线程块就会变少
//如果每个线程块使用的共享内存数量变少，则可以同时处理更多的线程块

//当计算资源(如寄存器和共享内存)已分配给线程块时，线程块被称为活跃的块 它所包含的线程束为活跃的线程束
//活跃的线程束进一步划分：选定的线程束  阻塞的线程束    符合条件的线程束
//一个SM上的线程束调度器在每个周期都选择活跃的线程束，然后把它们调度到执行单元
//活跃执行的线程束被成为选定的线程束
//如果一个活跃的线程束准备执行但尚未执行，它是一个符合条件的线程束
//如果一个线程束没有做好执行准备，它是一个阻塞的线程束
//如果同时满足(1)32个CUDA核心可用于执行(2)当前指令中所有的参数都已就绪


//                  延迟隐藏
//估算隐藏延迟所需的活跃线程束数量=延迟×吞吐量

//                  归约
//相邻(分化) 相邻(无分化) 交错 展开8块 展开8块+最后的线程束 展开8块+循环+最后的线程束 模板化内核



#include<cuda_runtime.h>
#include<cuda.h>
#include<stdio.h>
#include<sys/time.h>

double cpuSecond(){
    struct timeval tp;
    gettimeofday(&tp,NULL);
    return ((double)tp.tv_sec+(double)tp.tv_usec*1.e-6);
}

__global__ void mathKernel1(float *c){
    int tid = threadIdx.x + blockIdx.x*blockDim.x;
    float a,b;
    a = b = 0.0f;
    if(tid%2==0){
        a = 100.0f;
    }
    else{
        b = 200.0f;
    }
    c[tid] = a+b;
}

__global__ void mathKernel2(float *c){
    int tid = threadIdx.x + blockIdx.x*blockDim.x;
    float a,b;
    a = b = 0.0f;
    if((tid/warpSize)%2==0){
        a = 100.0f;
    }
    else{
        b = 200.0f;
    }
    c[tid] = a+b;
}

__global__ void warmingup(float *c){
    int tid = threadIdx.x + blockIdx.x*blockDim.x;
    float a,b;
    a = b = 0.0f;
    if((tid/warpSize)%2==0){
        a = 100.0f;
    }
    else{
        b = 200.0f;
    }
    c[tid] = a+b;
}

int main(int argc,char **argv){
    //设置设备
    int dev = 0;
    cudaDeviceProp deviceprop;
    cudaGetDeviceProperties(&deviceprop,dev);
    printf("%s Using Device %d:%s\n",argv[0],dev,deviceprop.name);

    //设置数据大小
    int size = 64;
    int blocksize = 64;
    if(argc>1) blocksize = atoi(argv[1]);
    if(argc>2) blocksize = atoi(argv[2]);
    printf("Data Size:%d",size);

    //设置执行配置
    dim3 block(blocksize,1);
    dim3 grid((size+block.x-1)/block.x,1);
    printf("Execution Configure (block %d grid %d)\n",block.x,grid.x);

    //分配GPU内存
    float *c;
    size_t n = size*sizeof(float);
    cudaMalloc((float **)&c,n);

    //运行一个预热内核来移除开销
    double s,e;
    cudaDeviceSynchronize();
    s = cpuSecond();
    warmingup<<<grid,block>>>(c);
    cudaDeviceSynchronize();
    e = cpuSecond() - s;
    printf("warmup      <<<%4d %4d>>>elapsed %f sec\n",grid.x,block.x,e);

    //运行内核1
    s = cpuSecond();
    mathKernel1<<<grid,block>>>(c);
    cudaDeviceSynchronize();
    e = cpuSecond() - s;
    printf("mathKernel1 <<<%4d %4d>>>elapsed %f sec\n",grid.x,block.x,e);

    //运行内核2
    s = cpuSecond();
    mathKernel2<<<grid,block>>>(c);
    cudaDeviceSynchronize();
    e = cpuSecond() - s;
    printf("mathKernel2 <<<%4d %4d>>>elapsed %f sec\n",grid.x,block.x,e);

    cudaFree(c);
    cudaDeviceReset();
    return EXIT_SUCCESS;


}

