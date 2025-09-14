#pragma once
#include <cuda_runtime.h>
#include <vector>
#include <cstdint>

struct BoidParams {
    float dt = 0.016f; // time step
    float worldSize = 100.0f; // world is a square [0, worldSize)
    float perceptionRadius = 4.5f;
    float separationRadius = 1.5f;
    float maxSpeed = 20.0f;
    float maxForce = 25.0f;
    float alignWeight = 1.0f;
    float cohesionWeight = 0.8f;
    float separationWeight = 1.5f;
};

struct BoidDeviceState {
    int count = 0;
    float2 *positions = nullptr; // size count
    float2 *velocities = nullptr; // size count
#ifdef USE_UNIFORM_GRID
    // Grid data
    int *cellIndices = nullptr; // per boid cell id
    int *boidIndices = nullptr; // permutation indices after sort
    int *cellStart = nullptr;   // size numCells
    int *cellEnd = nullptr;     // size numCells
#endif
};

struct GridMeta {
    int cellsPerDim; // number of cells along one dimension
    float cellSize;  // worldSize / cellsPerDim
    int totalCells;  // cellsPerDim * cellsPerDim
};

// Host side RAII wrapper
class BoidsSimulation {
public:
    BoidsSimulation(int numBoids, const BoidParams &params, bool useGrid);
    ~BoidsSimulation();

    void step();
    void downloadPositions(std::vector<float2> &out);

    int count() const { return state_.count; }
    const BoidParams &params() const { return params_; }
    bool usingGrid() const { return useGrid_; }
    const GridMeta &grid() const { return grid_; }

private:
    void allocate();
    void deallocate();
    void initBoids();
#ifdef USE_UNIFORM_GRID
    void ensureGrid();
#endif
private:
    BoidParams params_;
    BoidDeviceState state_{};
    bool useGrid_ = false;
    GridMeta grid_{};
};

// Kernel launchers
void launchIntegrateKernel(BoidDeviceState &state, const BoidParams &params, const GridMeta *grid, bool useGrid);
#ifdef USE_UNIFORM_GRID
void launchBuildGrid(BoidDeviceState &state, const BoidParams &params, const GridMeta &grid);
#endif

// Utility
void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true);
#define gpuCheck(ans) { gpuAssert((ans), __FILE__, __LINE__); }
