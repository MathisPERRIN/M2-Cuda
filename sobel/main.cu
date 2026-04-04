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

__global__ void sobel_x( unsigned char* mat, int*mat_out, int row_size)
{
  auto tid = threadIdx.x;
  auto tbdim = blockDim.x;
  auto tbid = blockIdx.x;

  int x = tbdim * tbid + tid;
  int x_u  = x - row_size;
  int x_d  = x + row_size;

  // KERNEL
  // -1,-2,-1,
  // 0,0,0,
  // 1,2,1
  mat_out[x] = mat[x_d - 1] + 2*mat[x_d] + mat[x_d + 1] - mat[x_u - 1] - 2*mat[x_u] - mat[x_u + 1];
}

__global__ void sobel_y( unsigned char* mat, int*mat_out, int row_size)
{
  auto tid = threadIdx.x;
  auto tbdim = blockDim.x;
  auto tbid = blockIdx.x;

  int x = tbdim * tbid + tid;
  int x_u  = x - row_size;
  int x_d  = x + row_size;

  // KERNEL
  // -1,-2,-1,
  // 0,0,0,
  // 1,2,1
  mat_out[x] = mat[x_d - 1] + 2*mat[x_d] + mat[x_d + 1] - mat[x_u - 1] - 2*mat[x_u] - mat[x_u + 1];
}

int main()
{
  cv::Mat m_in = cv::imread("../in.jpg", cv::IMREAD_UNCHANGED );
  unsigned char* rgb = m_in.data;
  unsigned char* rgb_c = nullptr;

  
  size_t const rows = m_in.rows;
  size_t const cols = m_in.cols;
  cout << "m_in.rows" << m_in.rows << endl;
  cout << "m_in.cols" << m_in.cols << endl;
  size_t const size = rows * cols;

  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);

  std::vector< unsigned char > g( size );
  unsigned char* mat = nullptr;
  unsigned char* mat_out = nullptr;
  cudaMalloc( &mat, g.size() * sizeof( unsigned char ) );
  cudaMalloc( &rgb_c, 3 * g.size() * sizeof( unsigned char ) );
  cudaMalloc( &mat_out, g.size() * sizeof( unsigned char ) );
  cudaMemcpy(mat, g.data(), g.size() * sizeof( unsigned char ), cudaMemcpyHostToDevice );
  cudaMemcpy(mat_out, g.data(), g.size() * sizeof( unsigned char ), cudaMemcpyHostToDevice );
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



  emboss<<<grid,block>>>(mat,mat_out, m_in.cols);

  cudaMemcpy(g.data(), mat_out, g.size() * sizeof( unsigned char ), cudaMemcpyDeviceToHost );
  
  cv::imwrite( "out_cu.jpg", m_out );
  
  return 0;
}