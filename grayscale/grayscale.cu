#include <opencv2/opencv.hpp>

#include <vector>
#include <chrono>

using namespace std;

__global__ void grayscale( unsigned char* mat, unsigned char*rgb)
{
  auto tid = threadIdx.x;
  auto tbdim = blockDim.x;
  auto tbid = blockIdx.x;

  int x = tbdim * tbid + tid;

  mat[x] = (307*rgb[3*x]
  +604*rgb[3*x+1]
  +113*rgb[3*x+2]
  )/1024;
}

// Compil : nvcc grayscale.cu -o grayscale-cu `pkg-config --cflags --libs opencv4`


int main()
{
  cv::Mat m_in = cv::imread("../in.jpg", cv::IMREAD_UNCHANGED );
  unsigned char* rgb = m_in.data;
  unsigned char* rgb_c = nullptr;

  
  size_t const rows = m_in.rows;
  size_t const cols = m_in.cols;
  size_t const size = rows * cols;

  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);

  std::vector< unsigned char > g( size );
  unsigned char* mat = nullptr;
  cudaMalloc( &mat, g.size() * sizeof( unsigned char ) );
  cudaMalloc( &rgb_c, 3 * g.size() * sizeof( unsigned char ) );
  cudaMemcpy(mat, g.data(), g.size() * sizeof( unsigned char ), cudaMemcpyHostToDevice );
  cudaMemcpy(rgb_c, rgb, 3 * g.size() * sizeof( unsigned char ), cudaMemcpyHostToDevice );

  cv::Mat m_out( rows, cols, CV_8UC1, g.data() );

  float grid = 0;
  float block = size;
  while (block > prop.maxThreadsPerBlock)
  {
    block -= prop.maxThreadsPerBlock;
    grid++;
  }
  
  grayscale<<<grid,block>>>(mat,rgb_c);
  
  cudaMemcpy(g.data(), mat, g.size() * sizeof( unsigned char ), cudaMemcpyDeviceToHost );
  
  cv::imwrite( "out_cu.jpg", m_out );
  
  return 0;
}