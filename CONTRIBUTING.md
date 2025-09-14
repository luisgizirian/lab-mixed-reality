# Contributing Guide

Thank you for your interest in improving this CUDA Boids simulation!

## Code of Conduct
Be respectful. Assume positive intent. Help maintain a collaborative environment.

## Project Goals
- High-performance GPU flocking / experimentation playground
- Clean, readable CUDA + C++17 code
- Minimal but educational terminal visualization
- Extensible architecture (easy to bolt-on new spatial data structures)

## How This Was Started
This repository was initially scaffolded in a single guided session using GitHub Copilot from a single high-level prompt. Follow-on edits refined structure, docs, and polish.

## Getting Started
```bash
git clone <repo-url> gpu-boids
cd gpu-boids
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DUSE_UNIFORM_GRID=ON ..
cmake --build . -j
./gpu_boids --boids 1500
```

## Build Types
- `Release` – demo & performance
- `RelWithDebInfo` – profiling (Nsight, nsys)
- `Debug` – debugging; may expose race conditions if timing sensitive

## Versioning
Semantic Versioning (MAJOR.MINOR.PATCH). Bump:
- MAJOR for incompatible API changes
- MINOR for new features (backwards compatible)
- PATCH for fixes / docs only

## Branching / Workflow
1. Fork or create a feature branch from `main`
2. Implement changes with focused commits
3. Run build + a quick simulation locally
4. Open Pull Request with description & rationale

Prefix PR titles with one of: `feat:`, `fix:`, `perf:`, `docs:`, `refactor:`, `build:`, `test:`.

## Style Guidelines
- Follow existing formatting (avoid large unrelated reformat churn)
- Prefer free functions or small structs over heavy OOP patterns
- Keep kernels focused; add comments for non-trivial math
- Avoid premature abstraction; optimize readability first

## Adding Dependencies
Use caution. Favor header-only or CUDA Toolkit provided libraries (e.g., Thrust). Open an issue before adding large dependencies.

## Performance Contributions
Include a short note on measurements:
- GPU model, driver, CUDA version
- Boid count & configuration
- FPS / ms per frame before & after

## Testing Suggestions
While the project is visual, consider adding:
- Deterministic small-step regression (seeded positions, verify bounds)
- Parameter stress tests (very small / very large radii)

## Documentation
Enhance README sections only if it improves clarity. Large rewrites: open an issue first.

## Attribution
Retain note that initial project scaffold was generated with GitHub Copilot from a single high-level prompt.

## License
Contributions are under the MIT License. By submitting code you agree to license it under MIT.

Happy hacking & flock on! 🐦
