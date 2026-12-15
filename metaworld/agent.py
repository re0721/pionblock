"""PPO and COET (Pion / Block-Pion) for the vector-observation MetaWorld benchmark."""
import gymnasium as gym
import numpy as np
import torch
from torch import nn, optim
from common.coet import named_hidden_weights, initialize_coet_weights, optimizer_from_args
from policy import AgentNetworks


class PPO_Agent:
    def __init__(self, env, device, learning_rate=0.0003, num_envs=1, rollout_num_steps=128,
                 gamma=0.99, gae_lambda=0.95, num_minibatches=4, update_epochs=4, minibatch_size=32,
                 norm_adv=True, clip_coef=0.2, clip_vloss=True, ent_coef=0.0,
                 vf_coef=0.5, max_grad_norm=0.5, target_kl=None,
                 weight_decay=0, network_type='mlp',
                 weight_init='orthogonal',
                 net_width=64, net_activation='tanh', init_gain=None,
                 input_scale=1, learnable_input_scale=False,
                 seed=None, coet_options=None):
        self.env = env
        self.device = device
        self.learning_rate = learning_rate
        self.num_envs = num_envs
        self.rollout_num_steps = rollout_num_steps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.num_minibatches = num_minibatches
        self.update_epochs = update_epochs
        self.norm_adv = norm_adv
        self.advantage_normalization_scope = 'minibatch' if norm_adv else 'disabled'
        self.clip_coef = clip_coef
        self.clip_vloss = clip_vloss
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl
        self.seed = seed

        self.weight_decay = weight_decay
        self.coet = coet_options is not None
        if self.coet and weight_decay:
            raise ValueError('COET does not support weight decay')

        self.network_type = network_type
        self.weight_init = weight_init
        self.net_width = net_width
        self.net_activation = net_activation
        self.init_gain = init_gain  # gain value for orthogonal init
        self.input_scale = input_scale
        self.learnable_input_scale = learnable_input_scale

        self.discrete_action_space = isinstance(self.env.env.action_space, gym.spaces.Discrete)

        if seed is not None:
            torch.manual_seed(seed)

        if minibatch_size is not None:
            self.minibatch_size = minibatch_size
            self.rollout_num_steps = self.minibatch_size * self.num_minibatches
            self.batch_size = int(self.num_envs * self.rollout_num_steps)
        else:
            self.batch_size = int(self.num_envs * self.rollout_num_steps)
            self.minibatch_size = int(self.batch_size // self.num_minibatches)

        self.update_counter = 0
        self.step = 0

        self.mode = 'train'
        self.image_obs = self.image_network = False

        self.agent_networks = AgentNetworks(env.env, network_type, weight_init=self.weight_init,
                                            init_gain=self.init_gain, net_width=self.net_width,
                                            activation=self.net_activation,
                                            input_scale=input_scale, learnable_input_scale=learnable_input_scale,
                                            discrete_action_space=self.discrete_action_space).to(self.device)
        if self.coet:
            self.coet_initialization = initialize_coet_weights(
                named_hidden_weights(self.agent_networks), mode=coet_options.coet_init,
                gain=coet_options.coet_init_gain, std=coet_options.coet_init_std,
                init_gain=init_gain, weight_init=weight_init, image_network=False)
        self.regularizer_scope_metadata = {}

        optimizer_parameters = self.agent_networks.parameters()
        if self.coet:
            self.optimizer = optimizer_from_args(
                self.agent_networks, coet_options, lr=learning_rate,
                adam_eps=1e-5, betas=(0.9, 0.999))
        else:
            if weight_decay > 0:
                self.optimizer = optim.AdamW(optimizer_parameters, lr=self.learning_rate,
                                             eps=1e-5, weight_decay=weight_decay)
            else:
                self.optimizer = optim.Adam(optimizer_parameters, lr=self.learning_rate, eps=1e-5)

        observation_buffer_shape = (
            self.rollout_num_steps,
            self.num_envs,
            np.array(env.env.observation_space.shape).prod(),
        )
        self.obs = torch.zeros(observation_buffer_shape, device=device)
        self.actions = torch.zeros((self.rollout_num_steps, self.num_envs) + self.env.env.action_space.shape).to(device)
        self.logprobs = torch.zeros((self.rollout_num_steps, self.num_envs)).to(device)
        self.rewards = torch.zeros((self.rollout_num_steps, self.num_envs)).to(device)
        self.dones = torch.zeros((self.rollout_num_steps, self.num_envs)).to(device)
        self.values = torch.zeros((self.rollout_num_steps, self.num_envs)).to(device)
        self.task_boundaries = torch.zeros_like(self.dones, dtype=torch.bool)
        self.task_boundary_values = torch.zeros_like(self.values)

        # for logs
        self.explained_var = None
        self.entropy = None

    def _format_observation(self, obs):
        return torch.as_tensor(obs, dtype=torch.float32, device=self.device)

    def act(self, obs):
        obs = self._format_observation(obs)
        if self.mode == 'train':
            with torch.no_grad():
                action, logprob, _, value = self.agent_networks.get_action_and_value(obs)
                self.values[self.step] = value.flatten()
                self.actions[self.step] = action
                self.logprobs[self.step] = logprob
        elif self.mode == 'eval':
            with torch.no_grad():
                action, logprob, _, value = self.agent_networks.get_action_and_value(obs)

        return action.cpu().numpy()

    def update(self, obs, next_obs, action, reward, terminated, truncated, info):
        ## update saved transition info
        self.rewards[self.step] = torch.tensor(reward).to(self.device).view(-1)
        obs = self._format_observation(obs)
        next_obs = self._format_observation(next_obs)
        next_done_array = np.logical_or(
            np.asarray(terminated), np.asarray(truncated)
        ).reshape(-1)
        if next_done_array.size == 1 and self.num_envs > 1:
            next_done_array = np.repeat(next_done_array, self.num_envs)
        if next_done_array.size != self.num_envs:
            raise ValueError(
                f'Expected {self.num_envs} done flags, got '
                f'{next_done_array.size}'
            )
        next_done = torch.as_tensor(
            next_done_array, dtype=torch.float32, device=self.device
        )
        # edited done from original CleanRL code. self.dones[t] here corresponds to dones[t+1] in original code

        self.obs[self.step] = obs
        self.dones[self.step] = next_done
        task_boundary = isinstance(info, dict) and bool(info.get('task_boundary', False))
        self.task_boundaries[self.step] = task_boundary
        self.task_boundary_values[self.step].zero_()
        if task_boundary and not bool(torch.all(next_done.bool())):
            # Capture the old task's value before the environment resets to the next task.
            with torch.no_grad():
                boundary_values = self.agent_networks.get_value(next_obs).reshape(-1)
                self.task_boundary_values[self.step] = torch.where(
                    next_done.bool(), torch.zeros_like(boundary_values), boundary_values
                )

        self.step += 1
        self.step = self.step % self.rollout_num_steps

        # do an update if enough transitions have been collected
        if self.step == 0:
            self._update_parameters(next_obs, next_done)
        self.update_counter += 1

    def _compute_gae(self, next_obs, next_done):
        """Bootstrap within each task, without carrying GAE across task resets."""
        with torch.no_grad():
            next_value = self.agent_networks.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(self.rewards).to(self.device)
            lastgaelam = 0
            for t in reversed(range(self.rollout_num_steps)):
                if t == self.rollout_num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - self.dones[t]
                    nextvalues = self.values[t + 1]
                nextvalues = torch.where(
                    self.task_boundaries[t], self.task_boundary_values[t], nextvalues
                )
                delta = self.rewards[t] + self.gamma * nextvalues * nextnonterminal - self.values[t]
                trace_continues = nextnonterminal * (~self.task_boundaries[t]).float()
                advantages[t] = lastgaelam = delta + self.gamma * self.gae_lambda * trace_continues * lastgaelam
            returns = advantages + self.values
        return advantages, returns

    def _update_parameters(self, next_obs, next_done):
        advantages, returns = self._compute_gae(next_obs, next_done)

        ## optimize policy and value network
        if self.image_network:
            b_obs = self.obs.reshape((-1, *self.env.env.observation_space.shape))
        else:
            b_obs = self.obs.reshape((-1, np.array(self.env.env.observation_space.shape).prod()))
        b_logprobs = self.logprobs.reshape(-1)
        b_actions = self.actions.reshape((-1,) + self.env.env.action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = self.values.reshape(-1)

        b_inds = np.arange(self.batch_size)
        clipfracs = []
        for epoch in range(self.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, self.batch_size, self.minibatch_size):
                end = start + self.minibatch_size
                mb_inds = b_inds[start:end]

                if self.discrete_action_space:
                    _, newlogprob, entropy, newvalue = self.agent_networks.get_action_and_value(
                        b_obs[mb_inds], b_actions.long()[mb_inds]
                    )
                else:
                    _, newlogprob, entropy, newvalue = self.agent_networks.get_action_and_value(
                        b_obs[mb_inds], b_actions[mb_inds]
                    )

                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > self.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if self.advantage_normalization_scope == 'minibatch':
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - self.clip_coef, 1 + self.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if self.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -self.clip_coef,
                        self.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - self.ent_coef * entropy_loss + v_loss * self.vf_coef

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.agent_networks.parameters(), self.max_grad_norm)
                self.optimizer.step()

            if self.target_kl is not None:
                if approx_kl > self.target_kl:
                    break

        ### for logging
        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        self.explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y  # evaluates the critic
        self.entropy = entropy_loss.clone().item()

    def save_model(self, save_file_path):
        weights = self.agent_networks.state_dict()
        torch.save(weights, save_file_path)

    def load_model(self, save_file_path):
        '''Load model weights; accept legacy wrapped checkpoints.'''
        saved = torch.load(save_file_path, map_location=self.device, weights_only=True)
        if 'model_state_dict' in saved:
            weights = saved['model_state_dict']
        else:
            weights = saved
        self.agent_networks.load_state_dict(weights)

    def eval(self):
        self.mode = 'eval'

    def train(self):
        self.mode = 'train'
