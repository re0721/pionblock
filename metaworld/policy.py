"""Independent actor and critic MLPs for MetaWorld continuous control."""
from collections import OrderedDict
import numpy as np
import torch
from torch import nn
from torch.distributions.normal import Normal
from common.utils import GroupSort, IdentityActivation, DiagLinear, ScaleLayer, ConcatReLU

def orthogonal_layer_init(layer, gain=np.sqrt(2), bias_const=0.0):
    if gain is None:
        gain = np.sqrt(2)
    torch.nn.init.orthogonal_(layer.weight, gain)
    if layer.bias is not None:
        torch.nn.init.constant_(layer.bias, bias_const)
    return layer

def xavier_layer_init(layer, gain=1):
    if gain is None:
        gain = 1
    torch.nn.init.xavier_normal_(layer.weight, gain)
    if layer.bias is not None:
        torch.nn.init.constant_(layer.bias, 0.0)
    return layer


class AgentNetworks(nn.Module):
    def __init__(self, env, network_type, weight_init='orthogonal', init_gain=None,
                 layer_norm=False, layer_norm_no_params=False, tsallis_ent_coef=None, rpo_alpha=0,
                 net_width=64, activation=None, parseval_reg=0, add_diag_layer=False,
                 input_scale=1, learnable_input_scale=False, project_weight_dim=None,
                 discrete_action_space=None):
        super().__init__()
        self.network_type = network_type  # mlp, impala, or atari
        self.tsallis_ent_coef = tsallis_ent_coef
        self.rpo_alpha = rpo_alpha
        self.weight_init = weight_init
        self.init_gain = init_gain
        self.net_width = net_width
        self.activation = activation
        self.parseval_reg = parseval_reg
        self.add_diag_layer = add_diag_layer
        self.input_scale = input_scale
        self.learnable_input_scale = learnable_input_scale
        self.project_weight_dim = project_weight_dim

        self.discrete_action_space = discrete_action_space

        num_hidden = net_width

        output_size = env.action_space.n if discrete_action_space else np.prod(env.action_space.shape)
        if network_type != 'mlp' or discrete_action_space:
            raise ValueError('MetaWorld requires the continuous MLP policy')
        self.actor_mean, self.critic = self.build_network(env, num_hidden, layer_norm, layer_norm_no_params,
                                                          add_diag_layer, activation,
                                                          weight_init, init_gain, parseval_reg, input_scale,
                                                          learnable_input_scale, project_weight_dim,
                                                          discrete_action_space)
        self.actor_logstd = nn.Parameter(torch.zeros(1, output_size))
        self.get_action_and_value = self._get_action_and_value_continuous

    def get_value(self, x):
        return self.critic(x)

    def forward_for_interventions(self, x):
        x = torch.atleast_2d(x)
        return self.actor_mean(x), self.critic(x)

    def regularization_networks(self):
        return (self.actor_mean, self.critic)

    def intervention_networks(self):
        return (self.actor_mean, self.critic)

    def _get_action_and_value_continuous(self, x, action=None):
        # hmm add tsallis entropy?
        x = torch.atleast_2d(x)   # adds a batch dimension if there's only one

        action_mean = self.actor_mean(x)
        # print('x', x.shape)
        # print('action_mean', action_mean.shape)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
            action = action.squeeze()  # not using vector env
            # print(action)
        else:
            if self.rpo_alpha > 0:  # RPO algorithm
                # sample again to add stochasticity, for the policy update
                z = torch.empty_like(action_mean).uniform_(-self.rpo_alpha, self.rpo_alpha)
                action_mean = action_mean + z
                probs = Normal(action_mean, action_std)
        # print(probs.log_prob(action))
        # print(probs.log_prob(action).shape)
        # quit()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(x)


    def build_network(self, env, num_hidden, layer_norm, layer_norm_no_params, add_diag_layer,
                      activation, weight_init, init_gain, parseval_reg, input_scale, learnable_input_scale,
                      project_weight_dim, discrete_action_space):
        ''' '''
        if activation == 'tanh':
            activation_fn = nn.Tanh()
        elif activation == 'relu':
            activation_fn = nn.ReLU()
        elif activation == 'gelu':
            activation_fn = nn.GELU()
        elif activation == 'mish':
            activation_fn = nn.Mish()
        elif activation == 'leakyrelu':
            activation_fn = nn.LeakyReLU()
        elif activation == 'selu':
            activation_fn = nn.SELU()
        elif activation == 'silu':
            activation_fn = nn.SiLU()
        elif activation == 'groupsort':
            activation_fn = GroupSort(int(num_hidden / 2))
        elif activation == 'crelu':
            activation_fn = ConcatReLU()
        elif activation == 'identity' or activation is None:
            activation_fn = IdentityActivation()
        else:
            raise AssertionError('Invalid activation', activation)

        if weight_init == 'orthogonal':
            layer_init = orthogonal_layer_init
        elif weight_init == 'xavier':
            layer_init = xavier_layer_init
        else:
            raise AssertionError('weight_init is invalid:', weight_init)

        layer_name = 'linear_orthog' if parseval_reg > 0 else 'linear'

        if activation == 'crelu':
            assert num_hidden % 2 == 0
            num_hidden_out = int(num_hidden / 2)
        else:
            num_hidden_out = num_hidden

        actor_output_dim = env.action_space.n if discrete_action_space else np.prod(env.action_space.shape)

        if layer_norm:
            critic = nn.Sequential(OrderedDict([
                ('input_scale', ScaleLayer(input_scale, learnable_input_scale)),
                (f'{layer_name}_1', layer_init(nn.Linear(np.array(env.observation_space.shape).prod(), num_hidden_out), gain=init_gain)),
                ('layernorm_1', nn.LayerNorm(num_hidden_out, elementwise_affine=not layer_norm_no_params)),
                (f'{activation}_1', activation_fn),
                (f'{layer_name}_2', layer_init(nn.Linear(num_hidden, num_hidden_out), gain=init_gain)),
                ('layernorm_2', nn.LayerNorm(num_hidden_out, elementwise_affine=not layer_norm_no_params)),
                (f'{activation}_2',activation_fn),
                ('linear_output', layer_init(nn.Linear(num_hidden, 1), gain=1.0)),
            ]))
            actor_mean = nn.Sequential(OrderedDict( [
                ('input_scale', ScaleLayer(input_scale, learnable_input_scale)),
                (f'{layer_name}_1', layer_init(nn.Linear(np.array(env.observation_space.shape).prod(), num_hidden_out), gain=init_gain)),
                ('layernorm_1', nn.LayerNorm(num_hidden_out, elementwise_affine=not layer_norm_no_params)),
                (f'{activation}_1', activation_fn),
                (f'{layer_name}_2', layer_init(nn.Linear(num_hidden, num_hidden_out), gain=init_gain)),
                ('layernorm_2', nn.LayerNorm(num_hidden_out, elementwise_affine=not layer_norm_no_params)),
                (f'{activation}_2',activation_fn),
                ('linear_output', layer_init(nn.Linear(num_hidden, actor_output_dim), gain=0.01)),
            ]))
        elif add_diag_layer:
            critic = nn.Sequential(OrderedDict( [
                ('input_scale', ScaleLayer(input_scale, learnable_input_scale)),
                (f'{layer_name}_1', layer_init(nn.Linear(np.array(env.observation_space.shape).prod(), num_hidden_out), gain=init_gain)),
                ('diag_1', DiagLinear(num_hidden_out)),
                (f'{activation}_1', activation_fn),
                (f'{layer_name}_2', layer_init(nn.Linear(num_hidden, num_hidden_out), gain=init_gain)),
                ('diag_2', DiagLinear(num_hidden_out)),
                (f'{activation}_2',activation_fn),
                ('linear_output', layer_init(nn.Linear(num_hidden, 1), gain=1.0)),
            ]))
            actor_mean = nn.Sequential(OrderedDict( [
                ('input_scale', ScaleLayer(input_scale)),
                (f'{layer_name}_1', layer_init(nn.Linear(np.array(env.observation_space.shape).prod(), num_hidden_out), gain=init_gain)),
                ('diag_1', DiagLinear(num_hidden_out)),
                (f'{activation}_1', activation_fn),
                (f'{layer_name}_2', layer_init(nn.Linear(num_hidden, num_hidden_out), gain=init_gain)),
                ('diag_2', DiagLinear(num_hidden_out)),
                (f'{activation}_2',activation_fn),
                ('linear_output', layer_init(nn.Linear(num_hidden, actor_output_dim), gain=0.01)),
            ]))
        else:
            critic = nn.Sequential(OrderedDict( [
                ('input_scale', ScaleLayer(input_scale, learnable_input_scale)),
                (f'{layer_name}_1', layer_init(nn.Linear(np.array(env.observation_space.shape).prod(), num_hidden_out), gain=init_gain)),
                (f'{activation}_1', activation_fn),
                (f'{layer_name}_2', layer_init(nn.Linear(num_hidden, num_hidden_out), gain=init_gain)),
                (f'{activation}_2', activation_fn),
                ('linear_output', layer_init(nn.Linear(num_hidden, 1), gain=1.0)),
            ]))
            actor_mean = nn.Sequential(OrderedDict( [
                ('input_scale', ScaleLayer(input_scale, learnable_input_scale)),
                (f'{layer_name}_1', layer_init(nn.Linear(np.array(env.observation_space.shape).prod(), num_hidden_out), gain=init_gain)),
                (f'{activation}_1', activation_fn),
                (f'{layer_name}_2', layer_init(nn.Linear(num_hidden, num_hidden_out), gain=init_gain)),
                (f'{activation}_2', activation_fn),
                ('linear_output', layer_init(nn.Linear(num_hidden, actor_output_dim), gain=0.01)),
            ]))
        return actor_mean, critic
