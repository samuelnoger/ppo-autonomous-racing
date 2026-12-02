import torch
import torch.nn as nn
import math
import time


class CarNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, n_rays, init_log_std=-2.0):
        super().__init__()
        self.n_rays = n_rays
        state_dim = input_dim - n_rays

        self.ray_net = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        ray_out_dim = 16 * n_rays

        self.state_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim // 2),
            nn.ReLU(),
        )

        feat_dim = ray_out_dim + hidden_dim // 2

        # Shared trunk
        self.trunk = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Actor head (mean steering & accel in [-1, 1]) + learnable log_std
        self.actor_mean = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh(),
        )
        self.log_std = nn.Parameter(torch.full((output_dim,), init_log_std))

        # Critic head (state value V(s))
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        rays = x[:, : self.n_rays].unsqueeze(1)
        state = x[:, self.n_rays :]
        h = self.trunk(torch.cat([self.ray_net(rays), self.state_net(state)], dim=1))
        mean = self.actor_mean(h)
        value = self.critic(h).squeeze(-1)
        return mean, value

    def get_dist(self, mean):
        std = torch.exp(self.log_std.clamp(-3.5, -1.8))
        return torch.distributions.Normal(mean, std)

class CarState:
    def __init__(self, n_cars, n_rays, device, car_length=8.0, car_width=4.0, start_spacing=2.5):
        """Initialize car state for multiple cars.

        Args:
            n_cars: Number of cars in the batch
            n_rays: Number of rays per car for collision detection
            device: Torch device (cuda/mps/cpu)
        """
        self.n_cars = n_cars
        t0 = time.time()
        self.pos = torch.zeros((n_cars, 2), dtype=torch.float32, device=device)
        self.prev_pos = self.pos.clone()
        self.vel = torch.zeros((n_cars, 2), dtype=torch.float32, device=device)
        self.angle = torch.zeros(
            n_cars, dtype=torch.float32, device=device
        )  # Car heading angles

        self.speed = torch.zeros(n_cars, dtype=torch.float32, device=device)
        self.active = torch.ones(n_cars, dtype=torch.bool, device=device)
        self.collision = torch.zeros(n_cars, dtype=torch.bool, device=device)

        # Rays
        self.n_rays = n_rays
        u = torch.linspace(0, 1, n_rays, device=device)
        angles_normalized = 2 * u - 1  # [-1, 1]
        # Then apply a power to concentrate at center
        angles_normalized = torch.sign(angles_normalized) * (angles_normalized.abs() ** 1.4)
        self.ray_offsets = (math.pi / 2) * angles_normalized
        #print(f"Ray offsets (radians): {self.ray_offsets.cpu().numpy()}")

        self.gates_passed = torch.zeros(n_cars, dtype=torch.int, device=device)

        self.prev_steer = torch.zeros(n_cars, dtype=torch.float32, device=device)
        self.steer_smooth_alpha = 0.0  # Steering smoothing factor (0 = no smoothing)

        # Track previous slip state for velocity projection on grip recovery
        self.was_slipping = torch.zeros(n_cars, dtype=torch.bool, device=device)

        # Driving direction per car: 1 for forward, -1 for reverse
        self.direction = torch.ones(n_cars, dtype=torch.int64, device=device)

        self.slip_ratio = torch.zeros(n_cars, dtype=torch.float32, device=device)

        # Physical properties
        self.norm_speed = 80.0
        self.top_speed = 45.0
        self.accel_rate = 8.0
        self.breaking_rate = 20.0
        self.friction = 0.025
        self.drift_factor = 1.0
        self.wheelbase = 6.0
        self.max_steering_angle = math.pi / 4
        self.max_grip_accel = 20.0
        self.max_steering_rate = 1.0 
        self.enter_threshold = 1.0
        self.exit_threshold = 0.05
        self.wall_drag = 0.75
        self.car_drag = 0.9

        # grouping id for batch-local interactions. Default single group 0
        self.batch = torch.zeros(n_cars, dtype=torch.long, device=device)
        # Physical dimensions (pixels)
        self.car_length = float(car_length)
        self.car_width = float(car_width)
        # Radius used for circle-approx collision tests
        self.car_radius = float(self.car_width * 0.5)
        # Start spacing multiplier (longitudinal spacing = car_length * start_spacing)
        self.start_spacing = float(start_spacing)
        # Number of columns is fixed to two for F1-style starts
        # Per-step impact recording and slowdown factor (1.0 = no slowdown)
        self.last_impacts = torch.zeros(n_cars, device=device)
        self.contact_slowdown = torch.ones(n_cars, device=device)
        # Progress / overtaking bookkeeping
        self.prev_progress = torch.zeros(n_cars, device=device)
        self.prev_rank = torch.zeros(n_cars, dtype=torch.long, device=device)
        # init timing print removed
        self.slipstream_boost = torch.ones(n_cars, device=device)
        self.accel_mult = torch.ones(n_cars, device=device)

    def reset(self, track, start_idx=None, random_start=True, force_direction=None):
        device = self.pos.device
        n = self.n_cars
        n_gates = track.gates.shape[0]
        gates = track.gates.to(device)

        if random_start or start_idx is None:
            start_indices = torch.randint(0, n_gates, (n,), device=device)
        else:
            start_indices = torch.full((n,), int(start_idx), dtype=torch.long, device=device)

        start_gates = gates[start_indices]  # (N, 4)
        start_centers = (start_gates[:, 0:2] + start_gates[:, 2:4]) / 2.0
        gate_vecs = start_gates[:, 2:4] - start_gates[:, 0:2]
        gate_lens = gate_vecs.norm(dim=1, keepdim=True) + 1e-9
        gate_dirs = gate_vecs / gate_lens
        perp_dirs = torch.stack([-gate_dirs[:, 1], gate_dirs[:, 0]], dim=1)

        # Direction: forward (+1) or reverse (-1)
        if force_direction is not None:
            self.direction = torch.full((n,), int(force_direction), dtype=torch.long, device=device)
        else:
            self.direction = torch.where(
                torch.rand(n, device=device) < 0.5,
                torch.ones(n, dtype=torch.long, device=device),
                -torch.ones(n, dtype=torch.long, device=device),
            )

        # Small random lateral/longitudinal/angle jitter
        along_offset = (torch.rand(n, 1, device=device) - 0.5) * gate_lens * 0.4
        perp_offset = (torch.rand(n, 1, device=device) - 0.5) * 6.0
        self.pos = start_centers + along_offset * gate_dirs + perp_offset * perp_dirs
        self.prev_pos = self.pos.clone()

        base_angle = torch.atan2(gate_vecs[:, 1], gate_vecs[:, 0]) + math.pi / 2
        angle_offset = (torch.rand(n, device=device) - 0.5) * 0.25
        self.angle = base_angle + angle_offset + math.pi * (1 - self.direction) / 2

        start_speed = torch.rand(n, device=device) * (self.norm_speed * 0.5)
        self.speed.copy_(start_speed)
        self.vel = torch.stack([torch.cos(self.angle), torch.sin(self.angle)], dim=1) * start_speed.unsqueeze(1)

        self.active.fill_(True)
        self.prev_steer.zero_()
        self.was_slipping.zero_()
        self.gates_passed.zero_()
        self.slip_ratio.zero_()

        return start_indices

    def reset_grid(self, track, group_size=6, force_direction=1, start_speed=0.0):
        """Place cars in parallel 2-column staggered F1 grids on straight track sections."""
        device = self.pos.device
        n = self.n_cars
        gates = track.gates.to(device)

        # Randomize acceleration multiplier for each car to introduce slight speed variation
        self.accel_mult = torch.empty(n, device=device).uniform_(0.8, 1.2)
    
        # Assign each car to a mini-race group and a grid slot (0 = pole)
        self.batch = torch.arange(n, device=device) // group_size
        n_groups = int(self.batch.max().item()) + 1
        slots = torch.arange(n, device=device) % group_size

        # Shared driving direction per race group
        if force_direction is not None:
            group_dir = torch.full((n_groups,), int(force_direction), dtype=torch.long, device=device)
        else:
            group_dir = torch.where(
                torch.rand(n_groups, device=device) < 0.5,
                torch.ones(n_groups, dtype=torch.long, device=device),
                -torch.ones(n_groups, dtype=torch.long, device=device),
            )
        self.direction = group_dir[self.batch]

        # Pick one valid pole gate per race group (fitting all `group_size` cars)
        group_gate_idx = torch.empty(n_groups, dtype=torch.long, device=device)
        for d in (1, -1):
            mask = group_dir == d
            if mask.any():
                valid_gates = self._find_valid_grid_gates(track, group_size, direction=d)
                picks = torch.randint(0, valid_gates.numel(), (int(mask.sum().item()),), device=device)
                group_gate_idx[mask] = valid_gates[picks]

        start_indices = group_gate_idx[self.batch]
    
        # Gate geometry (matches reset())
        start_gates = gates[start_indices]
        start_centers = (start_gates[:, 0:2] + start_gates[:, 2:4]) / 2.0
        gate_vecs = start_gates[:, 2:4] - start_gates[:, 0:2]
        gate_lens = gate_vecs.norm(dim=1, keepdim=True) + 1e-9
        gate_dirs = gate_vecs / gate_lens
        perp_dirs = torch.stack([-gate_dirs[:, 1], gate_dirs[:, 0]], dim=1)
        forward_dirs = perp_dirs * self.direction.unsqueeze(1).float()
    
        # 2-column staggered F1 grid offsets
        rows = (slots // 2).float()
        cols = (slots % 2).float()  # 0 = left column, 1 = right column
    
        lateral_sign = torch.where(cols == 0, -1.0, 1.0).unsqueeze(1)
        lateral_offset = lateral_sign * (track.track_width * 0.2)
    
        row_spacing = self.car_length * self.start_spacing
        back_offset = (rows * row_spacing + cols * 0.5 * self.car_length).unsqueeze(1)
    
        self.pos = start_centers + lateral_offset * gate_dirs - back_offset * forward_dirs
        self.prev_pos = self.pos.clone()
    
        # Heading aligned straight down the track
        base_angle = torch.atan2(gate_vecs[:, 1], gate_vecs[:, 0]) + math.pi / 2
        self.angle = base_angle + math.pi * (1 - self.direction) / 2
    
        # Shared standing (0.0) or rolling start speed
        self.speed.fill_(float(start_speed))
        self.vel = torch.stack([torch.cos(self.angle), torch.sin(self.angle)], dim=1) * self.speed.unsqueeze(1)
    
        # Reset state & race bookkeeping
        self.active.fill_(True)
        self.prev_steer.zero_()
        self.was_slipping.zero_()
        self.gates_passed.zero_()
        self.slipstream_boost.fill_(1.0)
        self.contact_slowdown.fill_(1.0)
        self.prev_rank = slots.clone()
        self.slip_ratio.zero_()

        return start_indices

    @property
    def ray_angles(self):
        """
        Compute the absolute angles of rays for all cars.
        Returns: (N,R) tensor
        """
        return self.angle.unsqueeze(1) + self.ray_offsets.unsqueeze(0)

    def physics_update(self, steering, accel, dt=0.1, steer_smooth_alpha=None):
        """Update car physics: steering, acceleration, aero drag, grip, drift, and position.

        Args:
            steering: Input steering [-1, 1] from neural network
            accel: Input acceleration [-1, 1] from neural network
            dt: Timestep in seconds (default 0.1)
            steer_smooth_alpha: Steering smoothing factor
        """
        self.prev_pos = self.pos.clone()

        # ============================================================================
        # STEERING: Rate limiting + speed-dependent response
        # ============================================================================
        steering = steering * (1.0 - steer_smooth_alpha * dt) + self.prev_steer * (steer_smooth_alpha * dt)
        self.prev_steer = steering.clone()

        # At high speeds, reduce steering authority (can't turn as sharply)
        speed_normalized = self.speed / self.norm_speed
        steering_reduction = 1.0 - 0.95 * speed_normalized
        effective_max_steering_angle = self.max_steering_angle * steering_reduction
        steering_angle = torch.clamp(steering, -1.0, 1.0) * effective_max_steering_angle

        # ============================================================================
        # SPEED: Acceleration + aerodynamic drag
        # ============================================================================
        # Apply slowdown to requested acceleration when in contact
        accel = accel * self.contact_slowdown
        self.contact_slowdown.fill_(1.0)

        accel_mask = (accel >= 0) | (self.speed <= 0)
        brake_mask = (accel < 0) & (self.speed > 0)
        self.speed[accel_mask] = (
            self.speed[accel_mask]
            + accel[accel_mask] * self.accel_rate * self.accel_mult[accel_mask] * dt
        )
        self.speed[brake_mask] = self.speed[brake_mask] + accel[brake_mask] * self.breaking_rate * dt

        # Quadratic aero drag: auto-calibrated so clean air tops out smoothly at self.top_speed
        c_d = self.accel_rate / (self.top_speed ** 2)
        drag_mult = 1.0 / self.slipstream_boost  # 1.0 in clean air, <1.0 while drafting
        aero_drag = c_d * drag_mult * self.speed * self.speed.abs()

        self.speed = self.speed - aero_drag * dt
        self.speed = self.speed * (1.0 - self.friction * dt)
        self.speed = torch.clamp(self.speed, -self.top_speed, self.norm_speed)

        # ============================================================================
        # TURNING: Ackermann steering kinematics
        # ============================================================================
        turning_radius = self.wheelbase / torch.tan(steering_angle.abs())
        steering_sign = torch.sign(steering_angle)
        steering_sign = torch.where(steering_sign == 0, torch.ones_like(steering_sign), steering_sign)
        angular_velocity = (self.speed / (turning_radius + 1e-6)) * steering_sign
        self.angle = self.angle + angular_velocity * dt

        heading = torch.stack([torch.cos(self.angle), torch.sin(self.angle)], dim=1)

        # ============================================================================
        # GRIP & DRIFTING: Apply sliding when centrifugal force exceeds grip
        # ============================================================================
        centripetal_accel = (self.speed ** 2) / (turning_radius.abs() + 1e-6)

        slip_ratio = torch.clamp(centripetal_accel / self.max_grip_accel, 0.0, 2.0)
        self.slip_ratio = slip_ratio.detach()

        slip_mask = slip_ratio > self.enter_threshold
        fullsteer_mask = slip_ratio <= self.enter_threshold

        slip_mask[self.was_slipping] = slip_ratio[self.was_slipping] > self.exit_threshold
        fullsteer_mask[self.was_slipping] = slip_ratio[self.was_slipping] <= self.exit_threshold

        slip_excess = (slip_ratio - 1.0).clamp(min=0.0)

        # Kinetic friction: constant decel while sliding, harder when overloaded
        slide_decel = 0.5 * self.max_grip_accel * (1.0 + 0.5 * slip_excess)

        vel_speed = torch.norm(self.vel, dim=1)
        scale = (vel_speed - slide_decel * dt).clamp(min=0.0) / (vel_speed + 1e-6)
        scale = torch.where(slip_mask, scale, torch.ones_like(scale))

        self.vel = self.vel * scale.unsqueeze(1)
        self.speed = torch.where(slip_mask, (self.speed - slide_decel * dt).clamp(min=0.0), self.speed)
        ideal_velocity = heading * self.speed.unsqueeze(1)

        # ============================================================================
        # VELOCITY PROJECTION: When recovering from drift to grip
        # ============================================================================
        just_recovered_grip = self.was_slipping & fullsteer_mask

        if just_recovered_grip.any():
            vel_drifted = self.vel[just_recovered_grip]
            heading_recovered = heading[just_recovered_grip]

            vel_norm = torch.norm(vel_drifted, dim=1, keepdim=True)
            forward_component = (vel_drifted * heading_recovered).sum(dim=1, keepdim=True) / (vel_norm + 1e-6)
            forward_component = torch.clamp(forward_component, 0.0, 1.0)

            grip_recovery_penalty = 0.6
            ideal_velocity[just_recovered_grip] = heading_recovered * vel_norm * forward_component * grip_recovery_penalty

        # Update velocity: snap to heading when gripping, lag behind when slipping
        self.vel[slip_mask] = (
            self.vel[slip_mask] * (1.0 - self.drift_factor * dt)
            + ideal_velocity[slip_mask] * (self.drift_factor * dt)
        )
        self.vel[fullsteer_mask] = ideal_velocity[fullsteer_mask]

        self.was_slipping = slip_mask.clone()

        # ============================================================================
        # POSITION & SYNC
        # ============================================================================
        self.pos += self.vel * dt
        self.speed = torch.norm(self.vel, dim=1)

    def check_collisions(self, track):
        """Update active status based on collisions with track walls.

        Args:
            track: Track object with distance_field
        """
        active_mask = self.active
        # record per-car impact magnitudes this step (sum of absolute impulses)
        self.last_impacts = torch.zeros(self.n_cars, device=self.pos.device)

        # --- Border collisions: resolve penetration using distance-field gradient ---
        active_idx_all = torch.nonzero(active_mask, as_tuple=False).flatten()
        if active_idx_all.numel() > 0:
            pos_active = self.pos[active_idx_all]

            dist = track._sample_distance_field_bilinear(pos_active)
            dist = dist.to(self.pos.device)

            penetrating = dist < self.car_radius

            # reset recorded impacts for this step
            self.last_impacts.zero_()

            if penetrating.any():
                idx_pen = active_idx_all[penetrating]
                pos_pen = self.pos[idx_pen]
                vel_pen = self.vel[idx_pen]

                # finite-difference gradient estimate
                eps = 1.0
                offs_xp = pos_pen + torch.tensor([eps, 0.0], device=pos_pen.device)
                offs_xm = pos_pen + torch.tensor([-eps, 0.0], device=pos_pen.device)
                offs_yp = pos_pen + torch.tensor([0.0, eps], device=pos_pen.device)
                offs_ym = pos_pen + torch.tensor([0.0, -eps], device=pos_pen.device)

                d_xp = track._sample_distance_field_bilinear(offs_xp)
                d_xm = track._sample_distance_field_bilinear(offs_xm)
                d_yp = track._sample_distance_field_bilinear(offs_yp)
                d_ym = track._sample_distance_field_bilinear(offs_ym)

                grad_x = (d_xp - d_xm) / (2.0 * eps)
                grad_y = (d_yp - d_ym) / (2.0 * eps)
                grad = torch.stack([grad_x, grad_y], dim=1)
                grad_norm = torch.norm(grad, dim=1, keepdim=True)
                n = grad / (grad_norm + 1e-6)

                pen = (self.car_radius - dist[penetrating]).unsqueeze(1)

                # positional correction
                pos_correction = 0.9
                self.pos[idx_pen] = self.pos[idx_pen] + n * (pen * pos_correction)

                # reflect velocity for components moving into wall
                restitution = 0.1
                rel_v = vel_pen
                rel_norm = (rel_v * n).sum(dim=1)
                moving_in = rel_norm < 0
                if moving_in.any():
                    rv = rel_norm[moving_in]
                    n_mv = n[moving_in]
                    idx_mv = idx_pen[moving_in]
                    j_impulse = -(1.0 + restitution) * rv
                    self.vel[idx_mv] = self.vel[idx_mv] + (j_impulse.unsqueeze(1) * n_mv)

                    # mark heavy impacts as crash
                    impact_thresh = 10.0
                    crashed = j_impulse.abs() > impact_thresh
                    if crashed.any():
                        to_crash = idx_mv[crashed]
                        self.active[to_crash] = False
                    self.last_impacts[idx_mv] += j_impulse.abs()

                # Apply wall drag to ALL penetrating cars (including parallel wall-hugging)
                self.vel[idx_pen] = self.vel[idx_pen] * self.wall_drag
                self.speed[idx_pen] = torch.norm(self.vel[idx_pen], dim=1)
                self.contact_slowdown[idx_pen] = torch.clamp(
                    self.contact_slowdown[idx_pen], max=self.wall_drag
                )

    def check_car_collisions(self, restitution=0.2, pos_correction=1.0, n_iters=3):
        """Detect and resolve car-to-car collisions using a 2-circle (front/rear) hull."""
        device = self.pos.device
        self.car_impacts = torch.zeros(self.n_cars, device=device)
        touched = torch.zeros(self.n_cars, dtype=torch.bool, device=device)
        r = self.car_radius                             # 2.0 (half car_width)
        min_dist = 2.0 * r                              # 4.0
        offset = max(0.0, 0.5 * self.car_length - r)    # 2.0 -> covers full 8x4 hull

        heading = torch.stack([torch.cos(self.angle), torch.sin(self.angle)], dim=1)

        for b_id in self.batch.unique():
            idx = torch.nonzero((self.batch == b_id) & self.active, as_tuple=False).flatten()
            if idx.numel() < 2:
                continue

            for _ in range(n_iters):
                pos_b = self.pos[idx]
                dists = torch.cdist(pos_b, pos_b)
                mask = torch.triu(dists < self.car_length, diagonal=1)
                if not mask.any():
                    break

                pairs_i, pairs_j = mask.nonzero(as_tuple=True)
                any_hit = False

                for ii, jj in zip(pairs_i.tolist(), pairs_j.tolist()):
                    i, j = idx[ii], idx[jj]

                    ci_f = self.pos[i] + heading[i] * offset
                    ci_r = self.pos[i] - heading[i] * offset
                    cj_f = self.pos[j] + heading[j] * offset
                    cj_r = self.pos[j] - heading[j] * offset

                    best_pen = 0.0
                    best_n = None
                    for ci in (ci_f, ci_r):
                        for cj in (cj_f, cj_r):
                            rij = ci - cj
                            d = torch.norm(rij)
                            pen = min_dist - d
                            if pen > best_pen:
                                best_pen = pen
                                best_n = torch.tensor([1.0, 0.0], device=device) if d < 1e-6 else rij / d

                    if best_pen <= 0.0:
                        continue

                    any_hit = True
                    touched[i] = True
                    touched[j] = True

                    corr = (0.5 * best_pen * pos_correction) * best_n
                    self.pos[i] += corr
                    self.pos[j] -= corr

                    rel_norm = ((self.vel[i] - self.vel[j]) * best_n).sum()
                    if rel_norm < 0:
                        j_imp = -0.5 * (1.0 + restitution) * rel_norm
                        self.vel[i] += j_imp * best_n
                        self.vel[j] -= j_imp * best_n
                        self.car_impacts[i] += j_imp.abs()
                        self.car_impacts[j] += j_imp.abs()

                if not any_hit:
                    break

            self.speed[idx] = torch.norm(self.vel[idx], dim=1)

        if touched.any():
            self.vel[touched] *= self.car_drag
            self.speed[touched] = torch.norm(self.vel[touched], dim=1)
            self.contact_slowdown[touched] = torch.clamp(
                self.contact_slowdown[touched], max=self.car_drag
            )

    def update_slipstream(self, max_dist=45.0, half_width=6.0, boost=1.40):
        """Give an acceleration boost to cars tucked closely behind another car."""
        self.slipstream_boost = torch.clamp(self.slipstream_boost - 0.03, min=1.0)
        cos_a = torch.cos(self.angle)
        sin_a = torch.sin(self.angle)

        for b_id in self.batch.unique():
            idx = torch.nonzero((self.batch == b_id) & self.active, as_tuple=False).flatten()
            if idx.numel() < 2:
                continue

            pos_b = self.pos[idx]
            # Relative vector from car i to car j: (G, G, 2)
            diff = pos_b.unsqueeze(0) - pos_b.unsqueeze(1)
            ca, sa = cos_a[idx].unsqueeze(1), sin_a[idx].unsqueeze(1)

            # Rotate into car i's local frame (forward = dx, sideways = dy)
            dx = diff[..., 0] * ca + diff[..., 1] * sa
            dy = -diff[..., 0] * sa + diff[..., 1] * ca

            # Car j is directly ahead of car i within the slipstream box
            in_draft = (dx > self.car_length) & (dx < max_dist) & (dy.abs() < half_width)
            in_draft.fill_diagonal_(False)

            # Only grant boost if moving (prevents drafting off a stopped car)
            has_draft = in_draft.any(dim=1) & (self.speed[idx] > 10.0)
            self.slipstream_boost[idx[has_draft]] = boost


    def _find_valid_grid_gates(self, track, group_size, direction, margin=1.5, ahead_clearance=15.0):
        """Return gate indices where the full grid footprint fits inside the track without crossing a wall."""
        device = self.pos.device
        gates = track.gates.to(device)
        n_gates = gates.shape[0]

        centers = (gates[:, 0:2] + gates[:, 2:4]) / 2.0
        gate_vecs = gates[:, 2:4] - gates[:, 0:2]
        gate_dirs = gate_vecs / (gate_vecs.norm(dim=1, keepdim=True) + 1e-9)
        perp_dirs = torch.stack([-gate_dirs[:, 1], gate_dirs[:, 0]], dim=1)
        forward_dirs = perp_dirs * float(direction)

        # Total longitudinal span: from `ahead_clearance` in front of pole to rear of last car
        last_slot = group_size - 1
        max_back = (
            (last_slot // 2) * (self.car_length * self.start_spacing)
            + (last_slot % 2) * 0.5 * self.car_length
            + 0.5 * self.car_length
        )
        n_steps = max(2, int(math.ceil((max_back + ahead_clearance) / 2.0)) + 1)
        # Positive = behind pole, negative = ahead of pole
        long_offsets = torch.linspace(-ahead_clearance, max_back, n_steps, device=device)

        # Check both left and right grid columns
        lat_offsets = torch.tensor([-1.0, 1.0], device=device) * (track.track_width * 0.2)

        # Shape: (G, 2, S, 2)
        cand_pos = (
            centers[:, None, None, :]
            + lat_offsets[None, :, None, None] * gate_dirs[:, None, None, :]
            - long_offsets[None, None, :, None] * forward_dirs[:, None, None, :]
        )

        # Reject any sample that goes out of canvas bounds or too close to a wall
        in_bounds = (
            (cand_pos[..., 0] >= 0.0) & (cand_pos[..., 0] <= track.w - 1)
            & (cand_pos[..., 1] >= 0.0) & (cand_pos[..., 1] <= track.h - 1)
        )
        dists = track._sample_distance_field_bilinear(cand_pos.reshape(-1, 2)).to(device)
        dists = dists.reshape(n_gates, 2, n_steps)
        dists = torch.where(in_bounds, dists, torch.zeros_like(dists))

        min_clearance = dists.amin(dim=(1, 2))
        valid = torch.nonzero(min_clearance >= (self.car_radius + margin), as_tuple=False).flatten()
        if valid.numel() == 0:
            best = min_clearance.argmax().unsqueeze(0)
            print(f"[reset_grid] Warning: no straight fits {group_size} cars cleanly; using best gate {best.item()}.")
            return best
        return valid
