using namespace std;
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
  // -1,0,1,
  // -2,0,2,
  // -1,0,1
  mat_out[x] = mat[x_u + 1] + 2*mat[x + 1] + mat[x_d + 1] - mat[x_u - 1] - 2*mat[x - 1] - mat[x_d - 1];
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

__global__ void final_op( int* mat_x, int* mat_y, unsigned char*mat_out, int row_size)
{
  auto tid = threadIdx.x;
  auto tbdim = blockDim.x;
  auto tbid = blockIdx.x;

  int x = tbdim * tbid + tid;

  int sum = sqrtf(powf(mat_x[x],2) + powf(mat_y[x],2));
  mat_out[x] = (unsigned char)fminf(sum, 255);;
}

int main(int argc, char *argv[])
{
  cv::Mat m_in = cv::imread(argv[1], cv::IMREAD_UNCHANGED );
  unsigned char* rgb = m_in.data;
  unsigned char* rgb_c = nullptr;

  
  size_t const rows = m_in.rows;
  size_t const cols = m_in.cols;
  size_t const size = rows * cols;

  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);

  std::vector< unsigned char > g( size );
  std::vector< int  > g_int( size );
  unsigned char* mat = nullptr;
  unsigned char* mat_out = nullptr;
  int* mat_temp_x = nullptr;
  int* mat_temp_y = nullptr;
  cudaMalloc( &mat, g.size() * sizeof( unsigned char ) );
  cudaMalloc( &rgb_c, 3 * g.size() * sizeof( unsigned char ) );
  cudaMalloc( &mat_temp_x, g.size() * sizeof( int ) );
  cudaMalloc( &mat_temp_y, g.size() * sizeof( int ) );
  cudaMalloc( &mat_out, g.size() * sizeof( unsigned char ) );
  
  cudaMemcpy(mat, g.data(), g.size() * sizeof( unsigned char ), cudaMemcpyHostToDevice );
  cudaMemcpy(rgb_c, rgb, 3 * g.size() * sizeof( unsigned char ), cudaMemcpyHostToDevice );

  cv::Mat m_out( rows, cols, CV_8UC1, g.data() );

  int block = prop.maxThreadsPerBlock;  // ex: 1024
  int grid  = (size + block - 1) / block;

  // Init chrono
  cudaEvent_t start, stop;
  float elapsed_time;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  
  // Debut chrono
  cudaEventRecord(start, 0);


  cudaMalloc( &mat, g.size() * sizeof( unsigned char ) );
  cudaMalloc( &rgb_c, 3 * g.size() * sizeof( unsigned char ) );
  cudaMalloc( &mat_temp_x, g.size() * sizeof( int ) );
  cudaMalloc( &mat_temp_y, g.size() * sizeof( int ) );
  cudaMalloc( &mat_out, g.size() * sizeof( unsigned char ) );
  
  cudaMemcpy(mat, g.data(), g.size() * sizeof( unsigned char ), cudaMemcpyHostToDevice );
  cudaMemcpy(rgb_c, rgb, 3 * g.size() * sizeof( unsigned char ), cudaMemcpyHostToDevice );

  

  
  grayscale<<<grid,block>>>(mat,rgb_c);

  sobel_x<<<grid,block>>>(mat,mat_temp_x, m_in.cols);
  sobel_y<<<grid,block>>>(mat,mat_temp_y, m_in.cols);
  final_op<<<grid,block>>>(mat_temp_x, mat_temp_y, mat_out, m_in.cols);
  
  cudaMemcpy(g.data(), mat_out, g.size() * sizeof( unsigned char ), cudaMemcpyDeviceToHost );

  // Fin chrono
  cudaEventRecord(stop, 0);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&elapsed_time, start, stop);
  std::cout << elapsed_time << std::endl;
  
  cv::imwrite( "out_cu.jpg", m_out );
  
  return 0;
}