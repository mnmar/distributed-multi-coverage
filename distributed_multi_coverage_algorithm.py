"""
Distributed Multi-Coverage Algorithm
"""
import numpy as np
import miniball
import hashlib


class Drone:
    def __init__(self, drone_id, r_comm, r_max):
        self.id = drone_id
        self.position = np.array([0., 0.])
        self.radius = 0.0
        self.r_comm = r_comm
        self.r_max = r_max
        self.covered_assets = []
        self.current_bids = {}
        self.neighbor_bids = {}
        self.won_assets = []
    
    def update_covered_assets(self, all_assets, tolerance=1e-6):
        self.covered_assets = []
        for i, asset_pos in enumerate(all_assets):
            if np.linalg.norm(self.position - asset_pos) <= self.radius + tolerance:
                self.covered_assets.append(i)
    
    def get_neighbors(self, all_drones):
        return [d for d in all_drones if d.id != self.id and 
                np.linalg.norm(self.position - d.position) <= self.r_comm]
    
    def get_neighbor_coverage_info(self, all_drones):
        return {d.id: d.covered_assets.copy() for d in self.get_neighbors(all_drones)}
    
    def get_area(self):
        return np.pi * self.radius ** 2


class EnhancedDistributedMultiCoverage:
    def __init__(self, assets, kappas, n_drones, r_comm=20, r_max=30, tolerance=1e-6):
        self.assets = assets
        self.kappas = kappas
        self.n_assets = len(assets)
        self.n_drones = n_drones
        self.r_comm = r_comm
        self.r_max = r_max
        self.tolerance = tolerance
        self.tie_epsilon = 0.01
        self.drones = [Drone(i, r_comm, r_max) for i in range(n_drones)]
        
        # Timing tracking
        self.phase1_time = 0.0
        self.phase2_time = 0.0
        self.phase2_5_time = 0.0
        self.phase3_time = 0.0

        self.iteration_metrics = []  # List of (iteration, phase, undercovered, overcovered, cost)
        self._current_iteration = 0

    def _record_iteration_metrics(self, phase_name):
        """Record metrics without affecting timing"""
        coverage = self.check_coverage()
        undercovered = np.sum(coverage < self.kappas)
        overcovered = np.sum(coverage > self.kappas)
        total_cost = sum(np.pi * d.radius**2 for d in self.drones)
        
        # Store drone states for accurate recalculation
        drone_states = []
        for d in self.drones:
            drone_states.append({
                'center': d.position.copy(),
                'radius': d.radius
            })
        
        self.iteration_metrics.append({
            'iteration': self._current_iteration,
            'phase': phase_name,
            'undercovered': undercovered,
            'overcovered': overcovered,
            'cost': total_cost,
            'drone_states': drone_states})
        self._current_iteration += 1
    
    def check_coverage(self):
        coverage_counts = np.zeros(self.n_assets, dtype=int)
        for drone in self.drones:
            for asset_idx in drone.covered_assets:
                coverage_counts[asset_idx] += 1
        return coverage_counts
    
    def compute_optimal_grid(self, m):
        sqrt_m = int(np.ceil(np.sqrt(m)))
        best_rows = sqrt_m
        best_cols = sqrt_m
        best_waste = best_rows * best_cols - m
        
        for n_cols in range(sqrt_m, 0, -1):
            n_rows = int(np.ceil(m / n_cols))
            waste = n_rows * n_cols - m
            if waste < best_waste or (waste == best_waste and abs(n_rows - n_cols) < abs(best_rows - best_cols)):
                best_rows = n_rows
                best_cols = n_cols
                best_waste = waste
        
        return best_rows, best_cols
    
    def phase1_exploration(self, workspace_bounds):
        import time
        
        x_min, x_max, y_min, y_max = workspace_bounds
        n_rows, n_cols = self.compute_optimal_grid(self.n_drones)
        cell_width = (x_max - x_min) / n_cols
        cell_height = (y_max - y_min) / n_rows
        
        # Step 1: Grid Deployment - Initial positions only
        longest_drone_time = 0.0
        for i, drone in enumerate(self.drones):
            t_start = time.time()
            row = i // n_cols
            col = i % n_cols
            center_x = x_min + (col + 0.5) * cell_width
            center_y = y_min + (row + 0.5) * cell_height
            drone.position = np.array([center_x, center_y])
            # Initial radius set to 0, will be determined by Lloyd's
            drone.radius = 0.0
            drone.update_covered_assets(self.assets, self.tolerance)
            this_drone_time = time.time() - t_start
            if this_drone_time > longest_drone_time:
                longest_drone_time = this_drone_time
        
        deployment_time = longest_drone_time
        self._record_iteration_metrics('Phase1')
        
        # Step 2: Lloyd's Algorithm
        lloyd_time = self.phase1_lloyd_algorithm(n_lloyd_iterations=20)
        
        # Step 3: Miniball Refinement
        miniball_time = self.phase1_miniball_refinement()
        
        # Step 4: Handle Uncovered
        uncovered_time = self.phase1_handle_uncovered()
        
        # Final update
        for drone in self.drones:
            drone.update_covered_assets(self.assets, self.tolerance)
        
        self.phase1_time = deployment_time + lloyd_time + miniball_time + uncovered_time
        return self.check_coverage()
    
    def phase1_lloyd_algorithm(self, n_lloyd_iterations=20):
        """
        Lloyd's algorithm: iteratively assign assets to nearest drone (Voronoi)
        and move drones to centroids of their assigned assets.
        """
        import time
        total_time = 0.0
        
        for iteration in range(n_lloyd_iterations):
            # Synchronous step 1: Compute Voronoi assignment for each drone
            longest_drone_time = 0.0
            voronoi_assignments = {}  # drone_id -> list of asset indices
            
            for drone in self.drones:
                t_start = time.time()
                voronoi_assignments[drone.id] = []
                this_drone_time = time.time() - t_start
                if this_drone_time > longest_drone_time:
                    longest_drone_time = this_drone_time
            
            # Assign each asset to nearest drone
            for i, asset in enumerate(self.assets):
                distances = [np.linalg.norm(asset - d.position) for d in self.drones]
                nearest_drone_idx = np.argmin(distances)
                voronoi_assignments[nearest_drone_idx].append(i)
            
            assignment_time = longest_drone_time
            
            # Synchronous step 2: Each drone updates position and radius
            longest_drone_time = 0.0
            positions_changed = False
            
            for drone in self.drones:
                t_start = time.time()
                
                voronoi_assets = voronoi_assignments[drone.id]
                
                if len(voronoi_assets) > 0:
                    # Move to centroid of Voronoi cell assets
                    cell_assets = self.assets[voronoi_assets]
                    new_position = np.mean(cell_assets, axis=0)
                    
                    # Set radius to farthest asset in cell (clamped to r_max)
                    distances = [np.linalg.norm(new_position - self.assets[i]) for i in voronoi_assets]
                    new_radius = min(max(distances) + self.tolerance, self.r_max)
                    
                    # Check if position changed significantly
                    if np.linalg.norm(new_position - drone.position) > 0.01:
                        positions_changed = True
                    
                    drone.position = new_position
                    drone.radius = new_radius
                    drone.update_covered_assets(self.assets, self.tolerance)
                else:
                    # No assets in Voronoi cell, keep position but set radius to 0
                    drone.radius = 0.0
                    drone.covered_assets = []
                
                this_drone_time = time.time() - t_start
                if this_drone_time > longest_drone_time:
                    longest_drone_time = this_drone_time
            
            update_time = longest_drone_time
            
            # This iteration took assignment_time + update_time
            iter_time = assignment_time + update_time
            total_time += iter_time
            
            self._record_iteration_metrics('Phase1')
            
            # Check convergence
            if not positions_changed:
                break
        
        return total_time
    
    def phase1_miniball_refinement(self):
        """
        Each drone runs miniball on its final covered assets to optimize radius.
        """
        import time
        
        longest_drone_time = 0.0
        for drone in self.drones:
            t_start = time.time()
            
            if len(drone.covered_assets) == 0:
                drone.radius = 0.0
            else:
                discovered_assets = self.assets[drone.covered_assets]
                mb = miniball.Miniball(discovered_assets)
                drone.position = np.array(mb.center())
                drone.radius = min(np.sqrt(mb.squared_radius()) + self.tolerance, self.r_max)
                drone.update_covered_assets(self.assets, self.tolerance)
            
            this_drone_time = time.time() - t_start
            if this_drone_time > longest_drone_time:
                longest_drone_time = this_drone_time
        
        self._record_iteration_metrics('Phase1')
        return longest_drone_time
    
    def phase1_handle_uncovered(self):
        import time
        total_time = 0.0
        
        for iteration in range(10):
            iter_start = time.time()
            
            coverage = self.check_coverage()
            uncovered_indices = np.where(coverage < 1)[0]
            if len(uncovered_indices) == 0:
                break
            
            progress_made = False
            for asset_idx in uncovered_indices:
                asset_pos = self.assets[asset_idx]
                distances = [np.linalg.norm(d.position - asset_pos) for d in self.drones]
                sorted_drone_indices = np.argsort(distances)
                
                covered = False
                for drone_idx in sorted_drone_indices:
                    drone = self.drones[drone_idx]
                    required_radius = distances[drone_idx] + self.tolerance
                    if required_radius <= self.r_max:
                        drone.radius = max(drone.radius, required_radius)
                        drone.update_covered_assets(self.assets, self.tolerance)
                        progress_made = True
                        covered = True
                        break
                
                if not covered:
                    closest_drone = self.drones[sorted_drone_indices[0]]
                    direction = asset_pos - closest_drone.position
                    distance = np.linalg.norm(direction)
                    direction = direction / distance
                    move_distance = distance - self.r_max + self.tolerance
                    if move_distance > 0:
                        closest_drone.position = closest_drone.position + direction * move_distance
                        closest_drone.radius = self.r_max
                        closest_drone.update_covered_assets(self.assets, self.tolerance)
                        progress_made = True
            
            iter_time = time.time() - iter_start
            total_time += iter_time
            
            self._record_iteration_metrics('Phase1')
            
            if not progress_made:
                break
        
        return total_time
    
    def phase2_enhanced_optimization(self, max_iterations=100):
        import time
        total_time = 0.0
        
        for iteration in range(max_iterations):
            coverage = self.check_coverage()
            if np.all(coverage >= self.kappas):
                break
            
            # Calculate bids - find longest drone time
            longest_drone_time = 0.0
            for drone in self.drones:
                t_start = time.time()
                self._calculate_bids(drone, iteration)
                this_drone_time = time.time() - t_start
                if this_drone_time > longest_drone_time:
                    longest_drone_time = this_drone_time
            bid_time = longest_drone_time
            
            # Collect neighbor bids - find longest drone time
            longest_drone_time = 0.0
            for drone in self.drones:
                t_start = time.time()
                self._collect_neighbor_bids(drone)
                this_drone_time = time.time() - t_start
                if this_drone_time > longest_drone_time:
                    longest_drone_time = this_drone_time
            collect_time = longest_drone_time
            
            # Determine winners - find longest drone time
            longest_drone_time = 0.0
            for drone in self.drones:
                t_start = time.time()
                self._determine_winners(drone, iteration)
                this_drone_time = time.time() - t_start
                if this_drone_time > longest_drone_time:
                    longest_drone_time = this_drone_time
            winner_time = longest_drone_time
            
            # Execute actions - find longest drone time
            longest_drone_time = 0.0
            improved = False
            for drone in self.drones:
                t_start = time.time()
                if self._execute_actions(drone):
                    improved = True
                this_drone_time = time.time() - t_start
                if this_drone_time > longest_drone_time:
                    longest_drone_time = this_drone_time
            action_time = longest_drone_time
            
            # Sum of synchronous steps = iteration time
            iter_time = bid_time + collect_time + winner_time + action_time
            total_time += iter_time
            
            self._record_iteration_metrics('Phase2')
            
            if not improved:
                self._deadlock_prevention()
        
        self.phase2_time = total_time
    
    def phase2_5_asset_swapping(self, max_iterations=50, improvement_threshold=0.005):
        """
        Phase 2.5: Asset Swapping and Redistribution
        Drones swap assets with neighbors to reduce total coverage area
        Uses two filters:
        1. Distance-based: only swap if asset is closer to neighbor's center
        2. Boundary asset: only swap if asset is near the edge of current drone's disk
        """
        import time
        total_time = 0.0
        
        for iteration in range(max_iterations):
            any_swap_occurred = False
            
            # Find longest drone time for this iteration (parallel model)
            longest_drone_time = 0.0
            
            for drone in self.drones:
                drone_start = time.time()
                
                # Skip if drone has no assets
                if len(drone.covered_assets) == 0:
                    drone_time = time.time() - drone_start
                    if drone_time > longest_drone_time:
                        longest_drone_time = drone_time
                    continue
                
                neighbors = drone.get_neighbors(self.drones)
                
                for neighbor in neighbors:
                    # CRITICAL: Only process each unique pair once (avoid redundant work)
                    if drone.id >= neighbor.id:
                        continue  # Skip this pair, it will be processed when neighbor is the outer drone
                    
                    swap_found = False
                    
                    # Direction 1: Try swapping drone's assets to neighbor
                    for asset_idx in list(drone.covered_assets):
                        asset_pos = self.assets[asset_idx]
                        dist_to_current = np.linalg.norm(asset_pos - drone.position)
                        dist_to_neighbor = np.linalg.norm(asset_pos - neighbor.position)
                        
                        # Combined filter: distance-based AND boundary asset
                        if dist_to_neighbor < dist_to_current and dist_to_current > 0.9 * drone.radius:
                            if self._try_swap(drone, neighbor, asset_idx, improvement_threshold):
                                any_swap_occurred = True
                                swap_found = True
                                break  # Move to next neighbor after successful swap
                    
                    if swap_found:
                        continue  # Already found swap with this neighbor
                    
                    # Direction 2: Try swapping neighbor's assets to drone
                    for asset_idx in list(neighbor.covered_assets):
                        asset_pos = self.assets[asset_idx]
                        dist_to_neighbor = np.linalg.norm(asset_pos - neighbor.position)
                        dist_to_current = np.linalg.norm(asset_pos - drone.position)
                        
                        # Combined filter: distance-based AND boundary asset
                        if dist_to_current < dist_to_neighbor and dist_to_neighbor > 0.9 * neighbor.radius:
                            if self._try_swap(neighbor, drone, asset_idx, improvement_threshold):
                                any_swap_occurred = True
                                break  # Move to next neighbor after successful swap
                
                drone_time = time.time() - drone_start
                if drone_time > longest_drone_time:
                    longest_drone_time = drone_time
            
            # This iteration took as long as the slowest drone
            iteration_time = longest_drone_time
            total_time += iteration_time
            
            self._record_iteration_metrics('Phase2')
            
            if not any_swap_occurred:
                #print(iteration)
                break
            #print(max_iterations)
        
        self.phase2_5_time = total_time
    
    def _try_swap(self, donor_drone, receiver_drone, asset_idx, improvement_threshold):
        """
        Try to swap an asset from donor to receiver.
        Returns True if swap was executed, False otherwise.
        """
        # Calculate current areas
        old_donor_area = donor_drone.get_area()
        old_receiver_area = receiver_drone.get_area()
        old_total_area = old_donor_area + old_receiver_area
        
        # Check kappa preservation - count current coverage of this asset
        current_coverage = 0
        for drone in self.drones:
            if asset_idx in drone.covered_assets:
                current_coverage += 1
        
        # enough coverage to be swapped away
        coverage_after_swap = current_coverage - 1 + (0 if asset_idx in receiver_drone.covered_assets else 1)
        if coverage_after_swap < self.kappas[asset_idx]:
            return False
        
        # Simulate swap: donor removes asset, receiver adds asset
        new_donor_covered = [a for a in donor_drone.covered_assets if a != asset_idx]
        new_receiver_covered = receiver_drone.covered_assets + [asset_idx]
        
        # Calculate new donor configuration
        if len(new_donor_covered) == 0:
            new_donor_radius = 0.0
            new_donor_position = donor_drone.position.copy()
        else:
            donor_assets_positions = self.assets[new_donor_covered]
            mb_donor = miniball.Miniball(donor_assets_positions)
            new_donor_position = np.array(mb_donor.center())
            new_donor_radius = np.sqrt(mb_donor.squared_radius()) + self.tolerance
        
        # Calculate new receiver configuration
        receiver_assets_positions = self.assets[new_receiver_covered]
        mb_receiver = miniball.Miniball(receiver_assets_positions)
        new_receiver_position = np.array(mb_receiver.center())
        new_receiver_radius = np.sqrt(mb_receiver.squared_radius()) + self.tolerance
        
        # Check radius constraints
        if new_donor_radius > self.r_max or new_receiver_radius > self.r_max:
            return False
        
        # Calculate new areas
        new_donor_area = np.pi * new_donor_radius ** 2
        new_receiver_area = np.pi * new_receiver_radius ** 2
        new_total_area = new_donor_area + new_receiver_area
        
        # Check if swap improves total area by threshold
        improvement = old_total_area - new_total_area
        if improvement > improvement_threshold * old_total_area:
            # Execute swap
            donor_drone.position = new_donor_position
            donor_drone.radius = new_donor_radius
            donor_drone.covered_assets = new_donor_covered
            
            receiver_drone.position = new_receiver_position
            receiver_drone.radius = new_receiver_radius
            receiver_drone.covered_assets = new_receiver_covered
            
            # Update covered assets based on new positions and radii
            donor_drone.update_covered_assets(self.assets, self.tolerance)
            receiver_drone.update_covered_assets(self.assets, self.tolerance)
            
            return True
        
        return False
    
    def phase3_shrink_disks(self, max_iterations=100):
        import time
        total_time = 0.0
    
        for iteration in range(max_iterations):
            improved = False
        
            # STEP 1: Each drone proposes assets to remove (parallel)
            longest_drone_time = 0.0
            proposed_removals = {}  # drone_id -> list of asset_idx to remove
        
            for drone in self.drones:
                t_start = time.time()
                proposed_removals[drone.id] = []
            
                if len(drone.covered_assets) == 0:
                    this_drone_time = time.time() - t_start
                    if this_drone_time > longest_drone_time:
                        longest_drone_time = this_drone_time
                    continue
            
                neighbor_info = drone.get_neighbor_coverage_info(self.drones)
            
                for asset_idx in drone.covered_assets:
                    # Count coverage INCLUDING this drone
                    total_coverage = 1  # This drone covers it
                    total_coverage += sum(1 for neighbor_assets in neighbor_info.values()
                                        if asset_idx in neighbor_assets)
                
                    # CONSERVATIVE CHECK: Only propose removal if coverage would still be
                    # 'strictly greater than required (safety margin of 1)' >= now
                    if total_coverage >= self.kappas[asset_idx]:
                        proposed_removals[drone.id].append(asset_idx)
            
                this_drone_time = time.time() - t_start
                if this_drone_time > longest_drone_time:
                    longest_drone_time = this_drone_time
        
            proposal_time = longest_drone_time
        
            # STEP 2: Execute removals with conflict resolution (parallel)
            longest_drone_time = 0.0
        
            for drone in self.drones:
                t_start = time.time()
            
                if len(proposed_removals[drone.id]) == 0:
                    this_drone_time = time.time() - t_start
                    if this_drone_time > longest_drone_time:
                        longest_drone_time = this_drone_time
                    continue
            
                # Check if any neighbor also proposed to remove the same assets
                neighbor_info = drone.get_neighbor_coverage_info(self.drones)
                neighbors = drone.get_neighbors(self.drones)
            
                # For each proposed removal, verify it's still safe
                safe_removals = []
                for asset_idx in proposed_removals[drone.id]:
                    # Count how many neighbors are also proposing to remove this asset
                    neighbors_removing = sum(1 for neighbor in neighbors
                                           if asset_idx in proposed_removals[neighbor.id])
                
                    # Current coverage
                    current_coverage = 1  # This drone
                    current_coverage += sum(1 for neighbor_assets in neighbor_info.values()
                                          if asset_idx in neighbor_assets)
                
                    # Coverage after all proposed removals
                    coverage_after = current_coverage - 1 - neighbors_removing
                
                    # Only remove if coverage will still meet requirement
                    if coverage_after >= self.kappas[asset_idx]:
                        safe_removals.append(asset_idx)
            
                # Execute safe removals (pick the one with most area reduction)
                if len(safe_removals) > 0:
                    best_removal = None
                    best_reduction = 0
                
                    for asset_idx in safe_removals:
                        temp_covered = [a for a in drone.covered_assets if a != asset_idx]
                    
                        if len(temp_covered) > 0:
                            assets_positions = self.assets[temp_covered]
                            mb = miniball.Miniball(assets_positions)
                            new_radius = np.sqrt(mb.squared_radius()) + self.tolerance
                            reduction = drone.radius - new_radius
                        
                            if reduction > best_reduction:
                                best_reduction = reduction
                                best_removal = (asset_idx, np.array(mb.center()), new_radius, temp_covered)
                        else:
                            # Complete removal - maximum reduction
                            best_removal = (asset_idx, drone.position.copy(), 0.0, [])
                            break
                
                    if best_removal is not None:
                        asset_idx, new_position, new_radius, new_covered = best_removal
                        drone.position = new_position
                        drone.radius = new_radius
                        drone.covered_assets = new_covered
                        drone.update_covered_assets(self.assets, self.tolerance)
                        improved = True
            
                this_drone_time = time.time() - t_start
                if this_drone_time > longest_drone_time:
                    longest_drone_time = this_drone_time
        
            execution_time = longest_drone_time
        
            iter_time = proposal_time + execution_time
            total_time += iter_time
        
            self._record_iteration_metrics('Phase3')
        
            if not improved:
                break
    
        self.phase3_time = total_time
    
    def _calculate_bids(self, drone, iteration):
        drone.current_bids = {}
        if drone.radius >= 0.9 * self.r_max:
            return
        
        neighbor_info = drone.get_neighbor_coverage_info(self.drones)
        neighborhood_assets = set(drone.covered_assets)
        for neighbor_assets in neighbor_info.values():
            neighborhood_assets.update(neighbor_assets)
        
        for asset_idx in neighborhood_assets:
            coverage_count = (1 if asset_idx in drone.covered_assets else 0) + \
                           sum(1 for neighbor_assets in neighbor_info.values() if asset_idx in neighbor_assets)
            
            if coverage_count < self.kappas[asset_idx] and asset_idx not in drone.covered_assets:
                marginal_cost = self._calculate_marginal_cost(drone, asset_idx)
                if marginal_cost < float('inf'):
                    drone.current_bids[asset_idx] = marginal_cost
    
    def _calculate_marginal_cost(self, drone, asset_idx):
        current_area = drone.get_area()
        new_covered = drone.covered_assets + [asset_idx]
        assets_positions = self.assets[new_covered]
        mb = miniball.Miniball(assets_positions)
        new_radius = np.sqrt(mb.squared_radius()) + self.tolerance
        
        if new_radius > self.r_max:
            return float('inf')
        
        new_area = np.pi * new_radius ** 2
        return new_area - current_area
    
    def _collect_neighbor_bids(self, drone):
        drone.neighbor_bids = {}
        neighbors = drone.get_neighbors(self.drones)
        for neighbor in neighbors:
            for asset_idx, cost in neighbor.current_bids.items():
                if asset_idx not in drone.neighbor_bids:
                    drone.neighbor_bids[asset_idx] = {}
                drone.neighbor_bids[asset_idx][neighbor.id] = cost
    
    def _determine_winners(self, drone, iteration):
        drone.won_assets = []
        
        for asset_idx, my_cost in drone.current_bids.items():
            all_costs = [(drone.id, my_cost)]
            
            if asset_idx in drone.neighbor_bids:
                for neighbor_id, neighbor_cost in drone.neighbor_bids[asset_idx].items():
                    all_costs.append((neighbor_id, neighbor_cost))
            
            # Skip if no valid costs (should not happen but safety check)
            if not all_costs:
                continue
                
            min_cost = min(cost for _, cost in all_costs)
            tied_drones = [drone_id for drone_id, cost in all_costs 
                          if abs(cost - min_cost) <= self.tie_epsilon * min_cost]
            
            # BUGFIX: Safety check to ensure tied_drones is not empty
            if len(tied_drones) == 0:
                continue  # Skip this asset if no valid tied drones
            elif len(tied_drones) > 1:
                winner = self._deterministic_tiebreak(tied_drones, iteration, asset_idx)
            else:
                winner = tied_drones[0]
            
            if winner == drone.id:
                drone.won_assets.append(asset_idx)
    
    def _deterministic_tiebreak(self, tied_drones, iteration, asset_idx):
        random_values = []
        for drone_id in tied_drones:
            hash_input = f"{iteration}_{asset_idx}_{drone_id}".encode()
            hash_value = int(hashlib.md5(hash_input).hexdigest(), 16)
            random_values.append((hash_value, drone_id))
        return max(random_values)[1]
    
    def _execute_actions(self, drone):
        if len(drone.won_assets) == 0:
            return False
        
        new_covered = drone.covered_assets + drone.won_assets
        assets_positions = self.assets[new_covered]
        mb = miniball.Miniball(assets_positions)
        new_center = np.array(mb.center())
        new_radius = np.sqrt(mb.squared_radius()) + self.tolerance
        
        if new_radius <= self.r_max:
            drone.position = new_center
            drone.radius = new_radius
            drone.update_covered_assets(self.assets, self.tolerance)
            return True
        return False
    
    def _deadlock_prevention(self):
        coverage = self.check_coverage()
        undercovered = np.where(coverage < self.kappas)[0]
        if len(undercovered) == 0:
            return
        
        best_drone = max(self.drones, key=lambda d: self.r_max - d.radius)
        
        min_dist = float('inf')
        closest_asset = None
        for asset_idx in undercovered:
            if asset_idx not in best_drone.covered_assets:
                dist = np.linalg.norm(best_drone.position - self.assets[asset_idx])
                if dist < min_dist:
                    min_dist = dist
                    closest_asset = asset_idx
        
        if closest_asset is not None:
            new_covered = best_drone.covered_assets + [closest_asset]
            assets_positions = self.assets[new_covered]
            mb = miniball.Miniball(assets_positions)
            new_radius = np.sqrt(mb.squared_radius()) + self.tolerance
            
            if new_radius <= self.r_max:
                best_drone.position = np.array(mb.center())
                best_drone.radius = new_radius
                best_drone.update_covered_assets(self.assets, self.tolerance)