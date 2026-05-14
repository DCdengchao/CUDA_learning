//CUDA程序执行流程
//分配host内存，并进行数据初始化
//分配device内存，并从host将数据拷贝到device上
//调用CUDA的核函数在device上完成指定的运算
//将device上的运算结果拷贝到host上
//释放host和device上分配的内存

//kernel是在device上线程中并行执行的函数
//核函数用__global__符号声明，在调用时需要用<<<grid,block>>>来指定kernel要执行的线程数量
//grid和block都是定义为dim3
//__global__:在device上执行，从host中调用，返回类型必须是void，不支持可变参数参数，不能成为类成员函数
//__device__:在device上执行，但仅可以从device中调用，不可以和__global__同时调用
//__host__:在host上执行，仅可以从host上调用，一般省略不用，不可以和__global__同时使用(__device__可)


#include<stdio.h>
__global__ void helloFromGPU(){
    printf("Hello from GPU\n");
}
int main(){
    printf("Hello from CPU\n");
    helloFromGPU<<<1,10>>>();
    cudaDeviceReset();
    // cudaDeviceSynchronize();
    return 0;
}