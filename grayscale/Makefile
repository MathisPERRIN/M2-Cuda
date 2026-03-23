CXX=g++
CXXFLAGS=-O3 -march=native -I/usr/include/opencv4/
NVFLAGS=-O3 -I/usr/include/opencv4/ -ccbin g++
LDLIBS=`pkg-config --libs opencv4`

grayscale: grayscale.cpp
	$(CXX) $(CXXFLAGS) -o out $< $(LDLIBS)

grayscale-cu: grayscale.cu
	nvcc $(NVFLAGS) -o out-cu $< $(LDLIBS)

all: grayscale grayscale-cu

.PHONY: clean

clean:
	rm grayscale grayscale-cus