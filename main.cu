#include <cuda_runtime.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
#include <string>
#include <cstdlib>

void Check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::cerr << cudaGetErrorString(status) << '\n';
    std::exit(1);
  }
}
__host__ __device__ unsigned char Transform(const unsigned char* p, int mode, int c) {
  if (mode == 0) return (77*p[0]+150*p[1]+29*p[2])/256;
  if (mode == 1) return p[c] > 205 ? 255 : p[c]+50;
  return 255-p[c];
}
__global__ void Process(const unsigned char* input, unsigned char* output,
                        int pixels, int mode) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < pixels) for (int c=0;c<3;++c)
    output[3*i+c] = Transform(input+3*i,mode,c);
}
void Save(const std::string& path, const unsigned char* data, int w, int h) {
  std::ofstream file(path, std::ios::binary);
  file << "P6\n" << w << ' ' << h << "\n255\n";
  file.write(reinterpret_cast<const char*>(data), 3*w*h);
  if (!file) std::exit(2);
}
int main(int argc, char** argv) {
  int count=argc>1?std::atoi(argv[1]):100;
  int w=argc>2?std::atoi(argv[2]):256;
  int h=argc>3?std::atoi(argv[3]):256;
  if(count<1 || count>1000 || w<1 || w>2048 || h<1 || h>2048 || 1LL*count*w*h>30000000) return 2;
  int pixels=count*w*h, bytes=3*pixels;
  std::vector<unsigned char> input(bytes), cpu(bytes), gpu(bytes);
  for(int i=0;i<pixels;++i) {
    int x=i%w, y=(i/w)%h, image=i/(w*h);
    input[3*i]=(x+image*7)%256;
    input[3*i+1]=(y+image*11)%256;
    input[3*i+2]=((x/16+y/16)%2)*180+image%70;
  }
  cudaDeviceProp prop; Check(cudaGetDeviceProperties(&prop,0));
  std::cout << "GPU: " << prop.name << "\nImages: " << count << " Size: " << w << 'x' << h << '\n';
  unsigned char *d_input, *d_output;
  Check(cudaMalloc(&d_input,bytes)); Check(cudaMalloc(&d_output,bytes));
  Check(cudaMemcpy(d_input,input.data(),bytes,cudaMemcpyHostToDevice));
  const char* names[]={"grayscale","brightness","inversion"};
  std::ofstream csv("artifacts/timings.csv");
  csv << "operation,images,pixels,cpu_ms,gpu_kernel_ms,match\n";
  for(int j=0;j<count;++j) Save("artifacts/input_"+std::to_string(j)+".ppm",input.data()+j*w*h*3,w,h);
  for(int mode=0;mode<3;++mode) {
    auto start=std::chrono::steady_clock::now();
    for(int i=0;i<pixels;++i) for(int c=0;c<3;++c) cpu[3*i+c]=Transform(input.data()+3*i,mode,c);
    double cpu_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    cudaEvent_t a,b; Check(cudaEventCreate(&a)); Check(cudaEventCreate(&b));
    Check(cudaEventRecord(a)); Process<<<(pixels+255)/256,256>>>(d_input,d_output,pixels,mode);
    Check(cudaGetLastError()); Check(cudaEventRecord(b)); Check(cudaEventSynchronize(b));
    float ms; Check(cudaEventElapsedTime(&ms,a,b));
    Check(cudaMemcpy(gpu.data(),d_output,bytes,cudaMemcpyDeviceToHost));
    bool match=cpu==gpu;
    csv<<names[mode]<<','<<count<<','<<pixels<<','<<cpu_ms<<','<<ms<<','<<match<<'\n';
    std::cout<<names[mode]<<": CPU "<<cpu_ms<<" ms, GPU kernel "<<ms<<" ms, match="<<match<<'\n';
    if(!match) return 3;
    for(int j=0;j<count;++j) Save("artifacts/"+std::string(names[mode])+"_"+std::to_string(j)+".ppm",gpu.data()+j*w*h*3,w,h);
    Check(cudaEventDestroy(a)); Check(cudaEventDestroy(b));
  }
  Check(cudaFree(d_input)); Check(cudaFree(d_output));
  return 0;
}
