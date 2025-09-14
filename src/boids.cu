#include "boids.cuh"
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdio>
#include <algorithm>
#include <random>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Error handling
void gpuAssert(cudaError_t code, const char *file, int line, bool abort) {
    if (code != cudaSuccess) {
        fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort) exit(code);
    }
}

// RNG init kernel (simple)
__global__ void initVelKernel(float2 *vel, int n, unsigned int seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // simple LCG
    unsigned int x = seed ^ (i * 747796405u + 2891336453u);
    x ^= x >> 17; x *= 0xed5ad4bbu; x ^= x >> 11; x *= 0xac4c1b51u; x ^= x >> 15; x *= 0x31848babu; x ^= x >> 14;
    float angle = (x / (float)UINT_MAX) * 2.f * (float)M_PI;
    float speed = 5.f + 5.f * ((x>>8) / (float)UINT_MAX);
    vel[i].x = cosf(angle) * speed;
    vel[i].y = sinf(angle) * speed;
}

#ifdef USE_UNIFORM_GRID
__device__ __forceinline__ int cellHash(int cx, int cy, const GridMeta &g) {
    if (cx < 0 || cy < 0 || cx >= g.cellsPerDim || cy >= g.cellsPerDim) return -1;
    return cy * g.cellsPerDim + cx;
}

__device__ __forceinline__ int positionToCell(const float2 &p, const GridMeta &g, const BoidParams &params) {
    float inv = 1.0f / g.cellSize;
    int cx = (int)floorf(p.x * inv);
    int cy = (int)floorf(p.y * inv);
    if (cx < 0) cx = 0; if (cy < 0) cy = 0; if (cx >= g.cellsPerDim) cx = g.cellsPerDim -1; if (cy >= g.cellsPerDim) cy = g.cellsPerDim -1;
    return cy * g.cellsPerDim + cx;
}

__global__ void buildGridKernel(int n, const float2 *pos, int *cellIndices, int *boidIndices, GridMeta grid, BoidParams params) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = positionToCell(pos[i], grid, params);
    cellIndices[i] = c;
    boidIndices[i] = i;
}

// Mark cell boundaries after sorting
__global__ void markCellBounds(int n, const int *cellIndices, int *cellStart, int *cellEnd, GridMeta grid) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int curr = cellIndices[idx];
    int prev = (idx > 0) ? cellIndices[idx - 1] : -1;
    if (curr != prev) {
        if (curr >= 0) cellStart[curr] = idx;
        if (prev >= 0) cellEnd[prev] = idx;
    }
    if (idx == n - 1 && curr >= 0) {
        cellEnd[curr] = n;
    }
}
#endif

__device__ __forceinline__ float2 limitVec(float2 v, float maxMag) {
    float mag2 = v.x*v.x + v.y*v.y;
    if (mag2 > maxMag*maxMag) {
        float inv = rsqrtf(mag2) * maxMag;
        v.x *= inv; v.y *= inv;
    }
    return v;
}

__device__ __forceinline__ float2 operator+(const float2 &a, const float2 &b){ return {a.x + b.x, a.y + b.y}; }
__device__ __forceinline__ float2 operator-(const float2 &a, const float2 &b){ return {a.x - b.x, a.y - b.y}; }
__device__ __forceinline__ float2 operator*(const float2 &a, float s){ return {a.x * s, a.y * s}; }
__device__ __forceinline__ float2 &operator+=(float2 &a, const float2 &b){ a.x += b.x; a.y += b.y; return a; }

__global__ void integrateNaive(int n, float2 *pos, float2 *vel, BoidParams params) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float2 position = pos[i];
    float2 velocity = vel[i];

    float2 align{0,0};
    float2 coh{0,0};
    float2 sep{0,0};
    int countAlign=0, countCoh=0, countSep=0;

    for (int j=0;j<n;++j){
        if (j==i) continue;
        float2 p2 = pos[j];
        float2 diff = p2 - position;
        float dist2 = diff.x*diff.x + diff.y*diff.y;
        if (dist2 < params.perceptionRadius * params.perceptionRadius) {
            float dist = sqrtf(dist2 + 1e-6f);
            // alignment
            align += vel[j]; countAlign++;
            // cohesion
            coh += p2; countCoh++;
            // separation
            if (dist2 < params.separationRadius * params.separationRadius) {
                sep += (position - p2) * (1.0f / (dist + 1e-5f));
                countSep++;
            }
        }
    }

    float2 acc{0,0};
    if (countAlign>0){ align = align * (1.0f / countAlign); align = limitVec(align, params.maxSpeed); align = align - velocity; align = limitVec(align, params.maxForce); acc += align * params.alignWeight; }
    if (countCoh>0){ coh = coh * (1.0f / countCoh); float2 desired = coh - position; desired = limitVec(desired, params.maxSpeed); float2 steer = desired - velocity; steer = limitVec(steer, params.maxForce); acc += steer * params.cohesionWeight; }
    if (countSep>0){ sep = sep * (1.0f / countSep); sep = limitVec(sep, params.maxSpeed); float2 steer = sep - velocity; steer = limitVec(steer, params.maxForce); acc += steer * params.separationWeight; }

    velocity += acc * params.dt;
    velocity = limitVec(velocity, params.maxSpeed);
    position += velocity * params.dt;

    // wrap boundaries
    if (position.x < 0) position.x += params.worldSize; else if (position.x >= params.worldSize) position.x -= params.worldSize;
    if (position.y < 0) position.y += params.worldSize; else if (position.y >= params.worldSize) position.y -= params.worldSize;

    pos[i] = position;
    vel[i] = velocity;
}

#ifdef USE_UNIFORM_GRID
// Unified kernel using grid to reduce neighbor checks
__global__ void integrateGrid(int n, float2 *pos, float2 *vel, BoidParams params, GridMeta grid, const int *cellStart, const int *cellEnd, const int *boidIndices, const int *cellIndices) {
    int sortedIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sortedIdx >= n) return;
    int i = boidIndices[sortedIdx];
    float2 position = pos[i];
    float2 velocity = vel[i];

    float2 align{0,0};
    float2 coh{0,0};
    float2 sep{0,0};
    int countAlign=0, countCoh=0, countSep=0;

    // Identify cell
    int cell = cellIndices[sortedIdx];
    int cellsPerDim = grid.cellsPerDim;
    int cy = cell / cellsPerDim;
    int cx = cell - cy * cellsPerDim;

    // iterate neighbor cells (3x3 region)
    for (int dy=-1; dy<=1; ++dy) {
        for (int dx=-1; dx<=1; ++dx) {
            int ncx = cx + dx;
            int ncy = cy + dy;
            if (ncx < 0 || ncy < 0 || ncx >= cellsPerDim || ncy >= cellsPerDim) continue;
            int ncell = ncy * cellsPerDim + ncx;
            int start = cellStart[ncell];
            if (start == -1) continue; // empty
            int end = cellEnd[ncell];
            for (int idx2 = start; idx2 < end; ++idx2) {
                int j = boidIndices[idx2];
                if (j == i) continue;
                float2 p2 = pos[j];
                float2 diff = p2 - position;
                float dist2 = diff.x*diff.x + diff.y*diff.y;
                if (dist2 < params.perceptionRadius * params.perceptionRadius) {
                    float dist = sqrtf(dist2 + 1e-6f);
                    align += vel[j]; countAlign++;
                    coh += p2; countCoh++;
                    if (dist2 < params.separationRadius * params.separationRadius) {
                        sep += (position - p2) * (1.0f / (dist + 1e-5f));
                        countSep++;
                    }
                }
            }
        }
    }

    float2 acc{0,0};
    if (countAlign>0){ align = align * (1.0f / countAlign); align = limitVec(align, params.maxSpeed); align = align - velocity; align = limitVec(align, params.maxForce); acc += align * params.alignWeight; }
    if (countCoh>0){ coh = coh * (1.0f / countCoh); float2 desired = coh - position; desired = limitVec(desired, params.maxSpeed); float2 steer = desired - velocity; steer = limitVec(steer, params.maxForce); acc += steer * params.cohesionWeight; }
    if (countSep>0){ sep = sep * (1.0f / countSep); sep = limitVec(sep, params.maxSpeed); float2 steer = sep - velocity; steer = limitVec(steer, params.maxForce); acc += steer * params.separationWeight; }

    velocity += acc * params.dt;
    velocity = limitVec(velocity, params.maxSpeed);
    position += velocity * params.dt;

    if (position.x < 0) position.x += params.worldSize; else if (position.x >= params.worldSize) position.x -= params.worldSize;
    if (position.y < 0) position.y += params.worldSize; else if (position.y >= params.worldSize) position.y -= params.worldSize;

    pos[i] = position;
    vel[i] = velocity;
}
#endif

void launchIntegrateKernel(BoidDeviceState &state, const BoidParams &params, const GridMeta *grid, bool useGrid) {
    int threads = 256;
    int blocks = (state.count + threads - 1) / threads;
#ifndef USE_UNIFORM_GRID
    integrateNaive<<<blocks, threads>>>(state.count, state.positions, state.velocities, params);
#else
    if (useGrid) {
        integrateGrid<<<blocks, threads>>>(state.count, state.positions, state.velocities, params, *grid, state.cellStart, state.cellEnd, state.boidIndices, state.cellIndices);
    } else {
        integrateNaive<<<blocks, threads>>>(state.count, state.positions, state.velocities, params);
    }
#endif
    gpuCheck(cudaGetLastError());
}

#ifdef USE_UNIFORM_GRID
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/fill.h>

void launchBuildGrid(BoidDeviceState &state, const BoidParams &params, const GridMeta &grid) {
    int n = state.count;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    buildGridKernel<<<blocks, threads>>>(n, state.positions, state.cellIndices, state.boidIndices, grid, params);
    gpuCheck(cudaGetLastError());

    // Sort by cellIndices
    thrust::device_ptr<int> cellPtr(state.cellIndices);
    thrust::device_ptr<int> boidPtr(state.boidIndices);
    thrust::sort_by_key(cellPtr, cellPtr + n, boidPtr);

    // Reset cellStart/End
    thrust::fill(thrust::device_pointer_cast(state.cellStart), thrust::device_pointer_cast(state.cellStart + grid.totalCells), -1);
    thrust::fill(thrust::device_pointer_cast(state.cellEnd), thrust::device_pointer_cast(state.cellEnd + grid.totalCells), -1);

    // Mark boundaries
    markCellBounds<<<blocks, threads>>>(n, state.cellIndices, state.cellStart, state.cellEnd, grid);
    gpuCheck(cudaGetLastError());
}
#endif

BoidsSimulation::BoidsSimulation(int numBoids, const BoidParams &params, bool useGrid) : params_(params), useGrid_(useGrid) {
    state_.count = numBoids;
#ifdef USE_UNIFORM_GRID
    if (useGrid_) {
        // heuristic: cell size ~ perceptionRadius
        grid_.cellSize = params_.perceptionRadius;
        grid_.cellsPerDim = std::max(1, (int)ceil(params_.worldSize / grid_.cellSize));
        grid_.totalCells = grid_.cellsPerDim * grid_.cellsPerDim;
    }
#endif
    allocate();
    initBoids();
}

BoidsSimulation::~BoidsSimulation() {
    deallocate();
}

void BoidsSimulation::allocate() {
    gpuCheck(cudaMalloc(&state_.positions, sizeof(float2) * state_.count));
    gpuCheck(cudaMalloc(&state_.velocities, sizeof(float2) * state_.count));
#ifdef USE_UNIFORM_GRID
    if (useGrid_) {
        gpuCheck(cudaMalloc(&state_.cellIndices, sizeof(int) * state_.count));
        gpuCheck(cudaMalloc(&state_.boidIndices, sizeof(int) * state_.count));
        gpuCheck(cudaMalloc(&state_.cellStart, sizeof(int) * grid_.totalCells));
        gpuCheck(cudaMalloc(&state_.cellEnd, sizeof(int) * grid_.totalCells));
    }
#endif
}

void BoidsSimulation::deallocate() {
    if (state_.positions) cudaFree(state_.positions);
    if (state_.velocities) cudaFree(state_.velocities);
#ifdef USE_UNIFORM_GRID
    if (state_.cellIndices) cudaFree(state_.cellIndices);
    if (state_.boidIndices) cudaFree(state_.boidIndices);
    if (state_.cellStart) cudaFree(state_.cellStart);
    if (state_.cellEnd) cudaFree(state_.cellEnd);
#endif
}

void BoidsSimulation::initBoids() {
    // host temp
    std::vector<float2> hpos(state_.count);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.f, params_.worldSize);
    for (int i=0;i<state_.count;++i){
        hpos[i].x = dist(rng);
        hpos[i].y = dist(rng);
    }
    gpuCheck(cudaMemcpy(state_.positions, hpos.data(), sizeof(float2)*state_.count, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (state_.count + threads -1) / threads;
    initVelKernel<<<blocks, threads>>>(state_.velocities, state_.count, 1337u);
    gpuCheck(cudaGetLastError());
}

void BoidsSimulation::step() {
#ifdef USE_UNIFORM_GRID
    if (useGrid_) {
        launchBuildGrid(state_, params_, grid_);
    }
#endif
    launchIntegrateKernel(state_, params_, &grid_, useGrid_);
}

void BoidsSimulation::downloadPositions(std::vector<float2> &out) {
    out.resize(state_.count);
    gpuCheck(cudaMemcpy(out.data(), state_.positions, sizeof(float2)*state_.count, cudaMemcpyDeviceToHost));
}
