# Distributed Multi-Coverage for Robot Swarms

Code for the paper:
**"Distributed Multi-Coverage for Robot Swarms"**
Mariem Guitouni and Aaron T. Becker, University of Houston

## Requirements

Python 3.x with the following packages:
- numpy
- miniball

Install with:
pip install numpy miniball

## Usage
```python
import numpy as np
from distributed_multi_coverage_algorithm import EnhancedDistributedMultiCoverage

# Define assets and coverage requirements
assets = np.random.uniform(0, 100, size=(250, 2))  # n assets in workspace
kappas = np.ones(250, dtype=int)
kappas[:75] = 3   # 30% high priority
kappas[75:175] = 2  # 40% medium priority

# Initialize
algo = EnhancedDistributedMultiCoverage(
    assets=assets,
    kappas=kappas,
    n_drones=50,
    r_comm=55,   # communication range (m)
    r_max=40     # max sensing radius (m)
)

# Run the three phases
algo.phase1_exploration([0, 100, 0, 100])          # workspace bounds
algo.phase2_enhanced_optimization(max_iterations=100)
algo.phase2_5_asset_swapping(max_iterations=50)   
algo.phase3_shrink_disks(max_iterations=100)

# Check results
total_cost = sum(np.pi * d.radius**2 for d in algo.drones)
print(f"Total cost: {total_cost:.2f} m²")
```
## Citation

If you use this code, please cite:
Guitouni, M. and Becker, A.T. "Distributed Multi-Coverage for Robot Swarms." ANTS, 2026
