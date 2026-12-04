# GPU-Accelerated Image Processing Using CUDA Parallel Computing

This project generates a batch of distinct synthetic RGB images and applies grayscale conversion, saturating brightness adjustment and inversion using CUDA. Each GPU thread processes one pixel. A CPU reference verifies every output byte. No external dataset is needed.

## Requirements
Linux or Coursera CUDA lab, NVIDIA CUDA-capable GPU, compatible driver, CUDA toolkit (nvcc), make, bash and zip.

## Build and run
```bash
make
bash run.sh 100 256 256
```
Arguments are image count, width and height. Defaults are 100, 256, 256. The script builds the executable, creates the artifacts directory, runs the program and archives the results. Use a fresh artifacts directory when changing parameters to avoid stale images.

## Results
The artifacts directory contains original and transformed PPM images, execution.log and timings.csv. PPM is a standard RGB image format. Open with a compatible viewer or convert using ImageMagick if installed. CPU timing measures the reference loop; GPU timing measures kernel execution only, excluding memory transfers and file I/O. A match value of 1 indicates exact CPU/GPU agreement. No performance claim is made until measured on actual hardware.

## Design and limitations
All images are stored in contiguous memory and processed in a single kernel launch per operation, with 256 threads per block and a bounds check. Synthetic images make tests reproducible but do not represent real-world photographs. Future work could add real image loading, convolution filters and end-to-end transfer timing.
