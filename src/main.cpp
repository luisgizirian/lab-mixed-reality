#include "boids.cuh"
#include "version.hpp"
#include <iostream>
#include <vector>
#include <chrono>
#include <thread>
#include <cstring>
#include <cstdlib>
#include <cmath>

struct CLIConfig {
    int boids = 1000;
    bool grid = true;
    int width = 120;  // terminal width cells
    int height = 40;  // terminal height cells
    int maxFrames = -1; // -1 infinite
    int targetFPS = 60;
};

static void usage(const char *prog){
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --boids N           Number of boids (default 1000)\n"
              << "  --no-grid           Disable uniform grid optimization\n"
              << "  --width W           Terminal render width (cells)\n"
              << "  --height H          Terminal render height (cells)\n"
              << "  --frames N          Run for N frames then exit (default infinite)\n"
              << "  --fps N             Target FPS for pacing (default 60)\n"
              << "  --version           Print version and exit\n"
              << "  -h, --help          Show help\n";
}

static CLIConfig parseArgs(int argc, char** argv) {
    CLIConfig cfg;
    for (int i=1;i<argc;++i) {
        if (!strcmp(argv[i], "--boids") && i+1<argc) cfg.boids = std::atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-grid")) cfg.grid = false;
        else if (!strcmp(argv[i], "--width") && i+1<argc) cfg.width = std::atoi(argv[++i]);
        else if (!strcmp(argv[i], "--height") && i+1<argc) cfg.height = std::atoi(argv[++i]);
        else if (!strcmp(argv[i], "--frames") && i+1<argc) cfg.maxFrames = std::atoi(argv[++i]);
    else if (!strcmp(argv[i], "--fps") && i+1<argc) cfg.targetFPS = std::atoi(argv[++i]);
    else if (!strcmp(argv[i], "--version")) { std::cout << "gpu_boids version " << GPU_BOIDS_VERSION_STRING << "\n"; std::exit(0);}        
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { usage(argv[0]); std::exit(0);}        
        else {
            std::cerr << "Unknown arg: " << argv[i] << "\n";
            usage(argv[0]);
            std::exit(1);
        }
    }
    return cfg;
}

// Simple ANSI clear + double buffer builder
class TerminalRenderer {
public:
    TerminalRenderer(int w, int h) : w_(w), h_(h) {
        buffer_.assign(w_*h_, ' ');
    }
    void clear(){ std::fill(buffer_.begin(), buffer_.end(), ' '); }

    void plot(int x, int y, char c) {
        if (x<0||y<0||x>=w_||y>=h_) return;
        buffer_[y*w_ + x] = c;
    }

    void flush(float fps, int boids, bool grid, float frameMs) {
        std::cout << "\033[H"; // move cursor home
        // Top status line
        std::cout << "Boids: " << boids << "  FPS: " << fps << "  Frame: " << frameCounter_ << "  Mode: " << (grid?"GRID":"NAIVE") << "  " << frameMs << " ms" << "\n";
        for (int y=0;y<h_;++y){
            for (int x=0;x<w_;++x){
                char c = buffer_[y*w_ + x];
                // Simple color mapping via ANSI 256-color: map char to color index
                if (c == ' ') { std::cout << ' '; continue; }
                int color = 33; // yellowish default
                if (c == 'v') color = 39; // direction indicator
                std::cout << "\033[38;5;" << color << 'm' << c << "\033[0m";
            }
            std::cout << '\n';
        }
        std::cout.flush();
        frameCounter_++;
    }
private:
    int w_, h_;
    std::vector<char> buffer_;
    int frameCounter_ = 0;
};

int main(int argc, char** argv) {
    auto cfg = parseArgs(argc, argv);

    // Hide cursor & clear screen
    std::cout << "\033[?25l\033[2J"; // hide cursor, clear screen

    BoidParams params;
    params.worldSize = 100.0f;
    params.dt = 0.016f; // ~60fps baseline

    BoidsSimulation sim(cfg.boids, params, cfg.grid);

    TerminalRenderer renderer(cfg.width, cfg.height);

    std::vector<float2> hostPositions;

    auto startTime = std::chrono::steady_clock::now();
    int frame = 0;
    double avgFps = 0.0;

    while (cfg.maxFrames < 0 || frame < cfg.maxFrames) {
        auto frameStart = std::chrono::steady_clock::now();
        sim.step();
        sim.downloadPositions(hostPositions);

        renderer.clear();
        // map positions to terminal grid
        for (int i=0;i<sim.count();++i){
            float2 p = hostPositions[i];
            // scale to terminal
            int x = (int) (p.x / params.worldSize * (cfg.width -1));
            int y = (int) (p.y / params.worldSize * (cfg.height -1));
            renderer.plot(x, y, '*');
        }

        auto frameEnd = std::chrono::steady_clock::now();
        double simMs = std::chrono::duration<double, std::milli>(frameEnd - frameStart).count();
        double targetFrameMs = 1000.0 / cfg.targetFPS;
        if (simMs < targetFrameMs) {
            std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(targetFrameMs - simMs));
            simMs = targetFrameMs; // approximate
        }
        double fps = 1000.0 / simMs;
        avgFps = 0.9 * avgFps + 0.1 * fps;
        renderer.flush(fps, sim.count(), sim.usingGrid(), simMs);
        frame++;
    }

    // Show cursor before exit
    std::cout << "\033[?25h" << std::endl;
    return 0;
}
