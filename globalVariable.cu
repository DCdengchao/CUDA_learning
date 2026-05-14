#include<cuda_runtime.h>
#include<stdio.h>
#include<cuda.h>

__device__ float devData;

__global__ void checkGlobalVariable(){
    printf("Device:the value of the global variable is %f\n",devData);
    devData += 2.0f;
}

int main(){
    float value = 3.14f;

    float *dp = NULL;

    cudaGetSymbolAddress((void **)&dp,devData);
    cudaMemcpy(dp,&value,sizeof(float),cudaMemcpyHostToDevice);

    // cudaMemcpyToSymbol(devData,&value,sizeof(float));
    printf("Host:copied %f to the global variable\n",value);

    checkGlobalVariable<<<1,1>>>();


    cudaMemcpy(&value,dp,sizeof(float),cudaMemcpyDeviceToHost);
    // cudaMemcpyFromSymbol(&value,devData,sizeof(float));
    printf("Host:the value changed by the kernel to %f\n",value);

    cudaDeviceReset();
    return EXIT_SUCCESS;
}