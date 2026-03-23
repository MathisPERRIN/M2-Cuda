CXX=g++
CXXFLAGS=-O3 -march=native -I/usr/include/opencv4/
NVFLAGS=-O3 -I/usr/include/opencv4/ -ccbin g++
LDLIBS=`pkg-config --libs opencv4`

emb: emb.cpp
	$(CXX) $(CXXFLAGS) -o out $< $(LDLIBS)

emb-cu: emb.cu
	nvcc $(NVFLAGS) -o out-cu $< $(LDLIBS)

all: emb emb-cu

.PHONY: clean

clean:
	rm out out-cu