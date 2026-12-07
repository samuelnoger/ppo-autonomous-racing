import torch
import torch.nn as nn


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
