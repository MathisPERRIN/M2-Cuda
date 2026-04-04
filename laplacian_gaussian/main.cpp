#include <opencv2/opencv.hpp>

#include <vector>
#include <chrono>

uchar grayscale(cv::Mat m_in, int x, int y) {
  uchar R = m_in.at<cv::Vec3b>(y,x)[0];
  uchar G = m_in.at<cv::Vec3b>(y,x)[1];
  uchar B = m_in.at<cv::Vec3b>(y,x)[2];

  uchar value = (307*R + 604*G + 113*B)/1024;
  return value;
}

int main()
{
  cv::Mat m_in = cv::imread("../in.jpg", cv::IMREAD_UNCHANGED );
  auto rgb = m_in.data;
  
  std::vector< unsigned char > g( m_in.rows * m_in.cols );
  cv::Mat m_out( m_in.rows, m_in.cols, CV_8UC1, g.data() );

  // Grayscale
  for(int y = 0; y < m_in.rows; y++)
    {

        for(int x = 0; x < m_in.cols; x++)
        {
            uchar value    = grayscale(m_in, x,   y);
            m_out.at<uchar>(y,x) = value;

        }
    }

  // LoG
  for(int y = 0; y < m_in.rows; y++)
    {

        for(int x = 0; x < m_in.cols; x++)
        {
            
            uchar value_ul = m_in.at<cv::Vec3b>(m_in, x-1, y-1);
            uchar value_u  = m_in.at<cv::Vec3b>(m_in, x,   y-1);
            uchar value_ur = m_in.at<cv::Vec3b>(m_in, x+1, y-1);
            uchar value_l  = m_in.at<cv::Vec3b>(m_in, x-1, y);
            uchar value    = m_in.at<cv::Vec3b>(m_in, x,   y);
            uchar value_r  = m_in.at<cv::Vec3b>(m_in, x+1, y);
            uchar value_dl = m_in.at<cv::Vec3b>(m_in, x-1, y+1);
            uchar value_d  = m_in.at<cv::Vec3b>(m_in, x,   y+1);
            uchar value_dr = m_in.at<cv::Vec3b>(m_in, x+1, y+1);


            // KERNEL
            float k[9] = {
              0,-1,0,
              -1,4.5,-1,
              0,-1,0
            };

            uchar value_out = k[0]*value_ul +  k[1]*value_u + k[2]*value_ur + 
                              k[3]*value_l  +  k[4]*value   + k[5]*value_r +
                              k[6]*value_dl +  k[7]*value_d + k[8]*value_dr;
            value_out += 128;
            m_out.at<uchar>(y,x) = value_out;

        }
    }

  
  cv::imwrite( "out.jpg", m_out );
  
  return 0;
}
