#include<stdio.h>
#include<stdlib.h>
#include<string.h>
#include<time.h>

void sumArraysonHost(float *A,float *B,float *C,const int n){
    for(int i=0;i<n;i++){
        C[i] = A[i] + B[i];
    }
}

void initialData(float *ip,int size){
    time_t t;
    srand((unsigned int) time(&t));
    for(int i = 0;i < size;i++){
        ip[i]=(float)( rand() & 0xFF ) / 10.0f;
    }
}

int main(){
    int nElem = 1024;
    size_t nBytes = nElem * sizeof(float);
    float *h_A,*h_B,*h_C;
    h_A = (float *)malloc(nBytes);
    h_B = (float *)malloc(nBytes);
    h_C = (float *)malloc(nBytes);

    initialData(h_A,nElem);
    initialData(h_B,nElem);

    sumArraysonHost(h_A,h_B,h_C,nElem);


    free(h_A);
    free(h_B);
    free(h_C);

    return 0;
}