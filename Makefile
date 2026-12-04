NVCC ?= nvcc
all: image_batch
image_batch: main.cu
	$(NVCC) -O2 -std=c++17 main.cu -o image_batch
clean:
	rm -f image_batch
