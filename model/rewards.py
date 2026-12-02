import torch


def _update_progress_and_gates(cars, gate_centers, gate_indices, last_gate_indices, was_active, dt):
    p_prev = gate_centers[last_gate_indices]
    p_next = gate_centers[gate_indices]
    tangent = p_next - p_prev
    tangent = tangent / (tangent.norm(dim=1, keepdim=True) + 1e-6)

    displacement = cars.pos - cars.prev_pos
    forward_dist = (displacement * tangent).sum(dim=1)
    progress_reward = (forward_dist / (cars.norm_speed * dt)) * was_active.float()

    passed = (((cars.pos - p_next) * tangent).sum(dim=1) >= 0.0) & was_active
    if passed.any():
        cars.gates_passed[passed] += 1
        last_gate_indices[passed] = gate_indices[passed]
        gate_indices[passed] = (
            gate_indices[passed] + cars.direction[passed]
        ) % gate_centers.shape[0]

    return progress_reward


def solo_reward(cars, track, gate_centers, gate_indices, last_gate_indices, crash_penalty=20.0, dt=0.1):
    was_active = cars.active.clone()
    progress = _update_progress_and_gates(cars, gate_centers, gate_indices, last_gate_indices, was_active, dt)

    cars.check_collisions(track)
    crashed = was_active & (~cars.active)
    crash_pen = -crash_penalty * crashed.float()

    return progress + crash_pen, crashed


def race_reward(cars, track, gate_centers, gate_indices, last_gate_indices, crash_penalty=20.0, dt=0.1):
    was_active = cars.active.clone()
    progress = _update_progress_and_gates(cars, gate_centers, gate_indices, last_gate_indices, was_active, dt)

    # Car-car first, then wall collisions
    cars.check_car_collisions()
    cars.check_collisions(track)
    crashed = was_active & (~cars.active)
    crash_pen = -crash_penalty * crashed.float()

    # Continuous progress & rank delta per race batch
    p_prev = gate_centers[last_gate_indices]
    p_next = gate_centers[gate_indices]
    seg = p_next - p_prev
    seg_len = seg.norm(dim=1).clamp(min=1e-6)
    frac = ((cars.pos - p_prev) * seg).sum(dim=1) / (seg_len ** 2)
    total_prog = cars.gates_passed.float() + frac.clamp(0.0, 1.0)

    curr_rank = torch.zeros_like(cars.prev_rank)
    for b_id in cars.batch.unique():
        idx = torch.nonzero(cars.batch == b_id, as_tuple=False).flatten()
        order = torch.argsort(total_prog[idx], descending=True)
        curr_rank[idx[order]] = torch.arange(idx.numel(), device=cars.pos.device)

    rank_delta = (cars.prev_rank - curr_rank).float() * was_active.float()
    cars.prev_rank.copy_(curr_rank)

    bump_pen = -0.05 * cars.car_impacts * was_active.float()
    return progress + crash_pen + 5.0 * rank_delta + bump_pen, crashed


def compute_step_reward(mode, cars, track, gate_centers, gate_indices, last_gate_indices, crash_penalty=20.0, dt=0.1):
    if mode == "race":
        return race_reward(cars, track, gate_centers, gate_indices, last_gate_indices, crash_penalty, dt)
    return solo_reward(cars, track, gate_centers, gate_indices, last_gate_indices, crash_penalty, dt)