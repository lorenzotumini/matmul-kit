FROM python:3.12-slim-bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev libopenblas-pthread-dev cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /kit
COPY CMakeLists.txt ./
COPY cmake/ cmake/
COPY native/ native/
COPY kernels/cpu/ kernels/cpu/
RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DKIT_REQUIRE_LIBRARIES=ON && cmake --build build

FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libopenblas0-pthread libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /kit
COPY --from=build /kit/build/bin build/bin
COPY kit.py report.template.html LICENSE ./
COPY kernels/cpu/ kernels/cpu/
COPY vendor/ vendor/
ENV MATMUL_CONTAINER=1
RUN mkdir /out
CMD ["sh", "-c", "python kit.py --device cpu --no-open --output /out/report.html && chmod a+r /out/report.html"]
