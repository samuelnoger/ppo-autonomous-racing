import json
import os
import tkinter as tk
import torch

from model import CarState, CarNet
from track import Track
from utils import args_nn, get_inputs, load_checkpoint_tolerant

PHYSICS_DT = 0.1
MAX_RENDER_FPS = 60


class Simulation:
    def __init__(
        self,
        track,
        model,
        n_cars=1,
        n_rays=17,
        start_idx=0,
        device="cpu",
        max_ray_dist=500.0,
        steer_smooth_alpha=0.8,
        car_length=8.0,
        car_width=4.0,
        mode="solo",
    ):
        self.track = track
        self.model = model.to(device)
        self.n_cars = n_cars
        self.device = device
        self.max_ray_dist = max_ray_dist
        self.steer_smooth_alpha = steer_smooth_alpha
        self.start_idx = start_idx
        self.mode = mode
        self.is_race = mode == "race" or n_cars > 1
        self.paused = self.is_race
        self.timestep = 0

        # Solo HUD state
        self.disp_steer = 0.0
        self.disp_accel = 0.0
        self.disp_speed = 0.0
        self.hud_frame = 0
        self.hud_text = ("Steer: +0.00", "Accel: +0.00", "Speed:   0.0 px/s")

        self.cars = CarState(
            n_cars,
            n_rays=n_rays,
            device=device,
            car_length=car_length,
            car_width=car_width,
        )
        self.gates_tensor = self.track.gates.to(self.device)
        self.gate_centers = (self.gates_tensor[:, 0:2] + self.gates_tensor[:, 2:4]) / 2.0
        self._reset_cars()

        # Tkinter setup
        self.root = tk.Tk()
        self.root.title("Simulation")
        self.canvas = tk.Canvas(self.root, width=track.w, height=track.h, bg="white")
        self.canvas.pack()

        for line in track.all_lines:
            x1, y1, x2, y2 = line.tolist()
            self.canvas.create_line(x1, y1, x2, y2, fill="black", width=2)

        self.gate_lines = [
            self.canvas.create_line(*gate.tolist(), fill="green", dash=(4, 2), width=1)
            for gate in track.gates
        ]
        self.car_rects = [
            self.canvas.create_polygon(0, 0, 0, 0, 0, 0, 0, 0, fill="red")
            for _ in range(n_cars)
        ]

        self.root.bind("r", self.on_restart)
        self.root.bind("<space>", self.on_toggle_pause)
        self.root.after(0, self.update)
        self.root.mainloop()

    def _reset_cars(self):
        if self.is_race:
            start_indices = self.cars.reset_grid(
                self.track, group_size=self.n_cars, force_direction=1
            )
        else:
            start_indices = self.cars.reset(
                self.track, start_idx=self.start_idx, random_start=False, force_direction=1
            )
        self.gate_indices = (start_indices + self.cars.direction) % self.gates_tensor.shape[0]

    def on_restart(self, _event=None):
        self.timestep = 0
        self._reset_cars()

    def on_toggle_pause(self, _event=None):
        self.paused = not self.paused

    def get_car_corners(self, pos, angle):
        w = self.cars.car_width / 2.0
        l = self.cars.car_length / 2.0
        corners = torch.tensor([[-l, -w], [-l, w], [l, w], [l, -w]], dtype=torch.float32)
        c, s = torch.cos(angle), torch.sin(angle)
        rot = torch.tensor([[c, -s], [s, c]], dtype=torch.float32)
        return (corners @ rot.T + pos).flatten().tolist()

    def update(self):
        if not self.paused:
            self.cars.prev_pos = self.cars.pos.clone()

            inputs, _ = get_inputs(
                self.cars, self.track, self.gates_tensor, self.gate_indices, self.max_ray_dist
            )

            with torch.no_grad():
                outputs, _ = self.model(inputs)
                if self.is_race:
                    outputs = outputs + torch.randn_like(outputs) * 0.03
                active_f = self.cars.active.float()
                steer = torch.clamp(outputs[:, 0], -1.0, 1.0) * active_f
                accel = torch.clamp(outputs[:, 1], -1.0, 1.0) * active_f

                if self.is_race:
                    self.cars.update_slipstream()
                self.cars.physics_update(
                    steer, accel, dt=PHYSICS_DT, steer_smooth_alpha=self.steer_smooth_alpha
                )
                if self.is_race:
                    self.cars.check_car_collisions()
                self.cars.check_collisions(self.track)

                # Advance gate indices
                n_gates = self.gates_tensor.shape[0]
                prev_indices = (self.gate_indices - self.cars.direction) % n_gates
                p_prev = self.gate_centers[prev_indices]
                p_next = self.gate_centers[self.gate_indices]
                tangent = p_next - p_prev

                passed = (((self.cars.pos - p_next) * tangent).sum(dim=1) >= 0.0) & self.cars.active
                self.cars.gates_passed[passed] += 1
                self.gate_indices[passed] = (
                    self.gate_indices[passed] + self.cars.direction[passed]
                ) % n_gates

            if self.n_cars == 1:
                alpha = 0.2
                self.disp_steer += alpha * (steer[0].item() - self.disp_steer)
                self.disp_accel += alpha * (accel[0].item() - self.disp_accel)
                self.disp_speed += alpha * (self.cars.speed[0].item() - self.disp_speed)
                self.hud_frame += 1
                if self.hud_frame % 6 == 0:
                    self.hud_text = (
                        f"Steer: {self.disp_steer:+.2f}",
                        f"Accel: {self.disp_accel:+.2f}",
                        f"Speed: {self.disp_speed:5.1f} px/s",
                    )

            self.timestep += 1


        # Live standings (continuous progress = gates_passed + fraction toward next gate)
        n_gates = self.gates_tensor.shape[0]
        prev_indices = (self.gate_indices - self.cars.direction) % n_gates
        p_prev = self.gate_centers[prev_indices]
        p_next = self.gate_centers[self.gate_indices]
        seg = p_next - p_prev
        seg_len = seg.norm(dim=1).clamp(min=1e-6)
        frac = ((self.cars.pos - p_prev) * seg).sum(dim=1) / (seg_len ** 2)
        progress = self.cars.gates_passed.float() + frac.clamp(0.0, 1.0)

        # Keep crashed cars out of the lead
        progress = torch.where(self.cars.active, progress, progress - 1e6)
        leader_idx = int(torch.argmax(progress).item())

        # Draw cars (runs while paused too so you can inspect the grid)
        for i in range(self.n_cars):
            corners = self.get_car_corners(self.cars.pos[i].cpu(), self.cars.angle[i].cpu())
            self.canvas.coords(self.car_rects[i], *corners)
            if not self.cars.active[i]:
                color = "gray"
            elif i == leader_idx:
                color = "gold"
            else:
                color = "red"
                
            self.canvas.itemconfig(self.car_rects[i], fill=color, state="normal")

        # Update gate colors for car 0
        target_gate = self.gate_indices[0].item()
        for gate_idx, line_obj in enumerate(self.gate_lines):
            self.canvas.itemconfig(line_obj, fill="red" if gate_idx == target_gate else "green")

        # HUD text
        self.canvas.delete("text")
        status = " [PAUSED]" if self.paused else ""
        self.canvas.create_text(
            10, 20, anchor="w", text=f"Timestep: {self.timestep}{status}", fill="black", tags="text"
        )
        if self.n_cars == 1:
            for i, line in enumerate(self.hud_text):
                self.canvas.create_text(
                    10, 50 + i * 20, anchor="w",
                    text=line, fill="blue", font=("Courier", 12), tags="text"
                )

        self.root.after(int(1000 / MAX_RENDER_FPS), self.update)


def main():
    manual_n_cars = 16  # set to 1 for solo, or None to use args.group_size

    config = {}
    if os.path.exists("config.json"):
        with open("config.json") as f:
            config = json.load(f)

    parser = args_nn()
    if config:
        parser.set_defaults(**config)
    args = parser.parse_args()

    n_cars = manual_n_cars if manual_n_cars is not None else args.group_size
    device = torch.device("cpu")
    track = Track(args.track, 1000, 600, device=device, ray_method=args.ray_method)

    checkpoint_path = args.load or args.save or "checkpoints/real_tracks_race_best.pth"
    input_dim = args.n_rays + 18
    print(f"Track: {args.track} | Cars: {n_cars} | Checkpoint: {checkpoint_path}")

    model = CarNet(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        output_dim=args.output_dim,
        n_rays=args.n_rays,
    ).to(device)
    load_checkpoint_tolerant(checkpoint_path, model, device=device, verbose=True)
    model.eval()

    Simulation(
        track=track,
        model=model,
        n_cars=n_cars,
        n_rays=args.n_rays,
        start_idx=track.gates.shape[0] - 1,
        device=device,
        max_ray_dist=args.max_ray_dist,
        steer_smooth_alpha=args.steer_smooth_alpha,
        car_length=args.car_length,
        car_width=args.car_width,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()