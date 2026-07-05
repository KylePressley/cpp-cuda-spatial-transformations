FROM nvidia/cuda:12.2.0-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY CMakeLists.txt kernel.cu ./
RUN mkdir build && cd build && cmake .. && make
ENTRYPOINT ["./build/spatial_transform"]
