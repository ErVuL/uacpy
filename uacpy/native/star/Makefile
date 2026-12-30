# star: needs a C++17 compiler and the Eigen headers.
# make OPENMP=  builds it for a compiler without OpenMP: one thread, the same
# field.
# make NVCC=nvcc  adds the part that runs on a CUDA device. The program still
# runs where there is none.
CXXFLAGS     ?= -O3
EIGEN_CFLAGS ?= -I/usr/include/eigen3
OPENMP       ?= -fopenmp
NVCC         ?=

# Where nvcc has its libraries, by its own account.
CUDA_LIBS     = $(shell $(NVCC) --dryrun star_cuda.cu 2>&1 | sed -n 's/^\#$$ LIBRARIES= *//p')

ifeq ($(strip $(NVCC)),)
star: star.cpp star_cuda.h
	$(CXX) -std=c++17 $(CXXFLAGS) $(EIGEN_CFLAGS) $(OPENMP) -o $@ $<
else
star: star.o star_cuda.o
	$(CXX) $(OPENMP) -o $@ $^ $(CUDA_LIBS) -lcudart_static -ldl -lrt -lpthread

star.o: star.cpp star_cuda.h
	$(CXX) -std=c++17 $(CXXFLAGS) $(EIGEN_CFLAGS) $(OPENMP) -DSTAR_CUDA -c -o $@ $<

star_cuda.o: star_cuda.cu star_cuda.h
	$(NVCC) -std=c++17 -O3 -DSTAR_CUDA -c -o $@ $<
endif

clean:
	rm -f star star.o star_cuda.o

.PHONY: clean
