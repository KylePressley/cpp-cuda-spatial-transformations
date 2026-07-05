# cpp-cuda-spatial-transformations

A small CUDA program that takes a list of 2D points and rotates + shifts every one of them using the GPU, so all 1,024 points get transformed at the same time instead of one at a time in a normal CPU loop.

Think of it like this: if you have a sensor (radar, camera, whatever) reporting detections in its own local coordinates, you usually need to convert those into a shared map coordinate system before you can combine them with anything else. That conversion is just a rotation and a shift, this project does that math on the GPU so it can keep up if you had thousands of points coming in per second instead of a handful.

## Why I built this

I wanted something in my portfolio that shows I can write actual GPU code (CUDA C++), not just call a library that already does GPU work for me. This is intentionally simple (one kernel, one transform) so it's easy to read end to end.

## What's in this repo

- `kernel.cu` - the CUDA program: builds a rotation matrix, sends points to the GPU, transforms them, brings the results back
- `CMakeLists.txt` - build config
- `Dockerfile` - builds and runs it inside an NVIDIA CUDA container
- `.github/workflows/ci.yml` - checks that the Docker build succeeds on every push

## Running it

You need an NVIDIA GPU and the CUDA toolkit installed.

```bash
mkdir build && cd build
cmake ..
make
./spatial_transform
```

Or with Docker (still needs an NVIDIA GPU on the host):

```bash
docker build -t spatial-transform:latest .
docker run --gpus all --rm spatial-transform:latest
```
