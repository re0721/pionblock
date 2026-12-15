"""Train a single MetaWorld V3 PPO/COET (Pion / Block-Pion) sequence."""
import hashlib
import inspect
import json
import random
import sys
import time
from importlib import metadata
from pathlib import Path

# Direct execution keeps the benchmark directory distinct from the upstream
# metaworld Python package, while making the shared COET optimizer available.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from common.coet import coet_identity_fields
from common.training_progress import TrainingProgressLogger
from agent import PPO_Agent
from config import parse_args
from metrics import RLLogger, _summarize_evaluation


def task_metadata(env):
    return {'task_id': int(env.task_counter), 'task_name': env.base_task_name}


def evaluate(env, agent, episodes, device):
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == 'cuda' else None
    try:
        return env.evaluate_agent(agent, episodes)
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)
        agent.train()


def train(args, env_factory=None):
    if env_factory is None:
        from environment import MetaWorldSingleEnvSequence
        env_factory = MetaWorldSingleEnvSequence

    seed = args.seed + args.repeat_idx
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    env = env_factory(change_freq=args.change_freq, env_sequence=f'set{args.set}', seed=seed)
    try:
        agent_keys = set(inspect.signature(PPO_Agent).parameters) - {'env'}
        settings = {k: v for k, v in vars(args).items() if k in agent_keys}
        settings.update(seed=seed, device=device,
                        coet_options=args if args.algorithm == 'coet' else None)
        agent = PPO_Agent(env, **settings)
        run = {k: v for k, v in vars(args).items() if k != 'output'}
        run.update(run_seed=seed, num_envs=1, batch_size=agent.batch_size, rpo_alpha=0.0,
                   network_type='mlp', model_architecture='separate_mlp_actor_critic',
                   metaworld_api_version=3, metaworld_task_step_protocol='exact_change_freq_v2',
                   transition_task_attribution='pre_step_source_task_v1',
                   metaworld_protocol='tanh_interventions_v2', goal_hidden=True,
                   normalize_obs=env.normalize_obs, normalize_avg_coef=env.normalize_avg_coef,
                   normalize_rewards=env.normalize_rewards, reset_obs_stats=env.reset_obs_stats,
                   change_when_solved=env.change_when_solved,
                   num_tasks=(args.num_steps + args.change_freq - 1) // args.change_freq,
                   test_run=args.test_run)
        for key in ('metaworld', 'mujoco', 'gymnasium', 'torch'):
            try:
                run[key + '_version'] = metadata.version(key)
            except metadata.PackageNotFoundError:
                pass
        if args.algorithm == 'coet':
            group = agent.optimizer.param_groups[0]
            run.update(coet_method='unified', coet_map=group['orthogonal_map'], coet_degree=group['degree'],
                       coet_side=group['side'], coet_evaluation=group['evaluation'],
                       coet_learning_rate=group['lr'], coet_initialization=agent.coet_initialization)
            order = run['coet_degree']
            variant = run['coet_map']
            default_id = f'coet_{variant}{order}_{args.coet_candidate}_{args.coet_init}'
            if group['side'] != 'both':
                default_id += '_' + group['side']
            if group['evaluation'] == 'direct':
                default_id += '_direct'
            print(f"COET: {variant}{order} side={group['side']} evaluation={group['evaluation']} "
                  f"coet_lr={group['lr']} adam_lr={args.learning_rate}", flush=True)
        else:
            default_id = args.algorithm
            run = {k: v for k, v in run.items() if not k.startswith('coet_')}
        # Distinct hyperparameter choices get separate files even without an
        # explicit experiment ID; all settings remain available in the JSON.
        signature = hashlib.sha256(json.dumps(coet_identity_fields(run), sort_keys=True).encode()).hexdigest()[:12]
        ident = args.experiment_id or f'{default_id}_{signature}'
        tag = f'{args.env}_{ident}_seed{seed}_{args.repeat_idx}'
        args.output.mkdir(parents=True, exist_ok=True)
        target = args.output / f'config_{tag}.json'
        # Exclusive creation protects concurrent runs or sweeps with a reused ID.
        with target.open('x', encoding='utf-8') as out:
            json.dump({'experiment_id': ident, 'resolved_hyperparameters': run,
                       'command': sys.argv}, out, indent=2)
        print(f'Configuration: {target}', flush=True)
        logger = RLLogger(args.save_freq, args.save_model_freq, export_csv=args.export_csv)
        info = dict(run_seed=seed, repeat_idx=args.repeat_idx, algorithm=args.algorithm,
                    experiment_id=ident, experiment_label=args.experiment_label or ident,
                    resolved_hyperparameters=run)
        for key, value in info.items():
            logger.metrics[key].append(value)

        start = time.perf_counter()
        progress = TrainingProgressLogger(run_steps=args.num_steps, task_steps=args.change_freq,
            algorithm=args.algorithm, experiment_id=ident, seed=seed, env_name=args.env, start_time=start,
            interval_seconds=args.log_interval_seconds, warmup_steps=agent.rollout_num_steps)
        obs, _ = env.reset()
        if args.save_model_freq > 0:
            logger.save_metrics('model', agent=agent, total_num_steps=0, save_path=args.output, save_tag=tag)
        for step in range(1, args.num_steps + 1):
            source = task_metadata(env)
            action = agent.act(obs)
            nxt, reward, terminated, truncated, infos = env.step(action)
            agent.update(obs, nxt, action, reward, terminated, truncated, infos)
            obs = nxt
            if 'episode' in infos:
                epi = infos['episode']
                logger.save_metrics('episode', episode_return=float(np.asarray(epi['r']).item()),
                    episode_length=int(np.asarray(epi['l']).item()), step=step,
                    episode_task_id=source['task_id'], episode_task_name=source['task_name'])
            if terminated or truncated:
                obs, _ = env.reset()
            save_now = step == 1 or step % args.save_freq == 0
            progress.progress(step, source, force=save_now)
            if save_now:
                values = dict(train_step=step, train_task_id=source['task_id'], train_task_name=source['task_name'])
                recent = logger.metrics.get('return', [])[-5:]
                if recent:
                    values.update(online_return_step=step, online_return_mean_5=float(np.mean(recent)),
                                  online_return_min_5=float(np.min(recent)), online_return_max_5=float(np.max(recent)))
                if agent.explained_var is not None:
                    values.update(explained_var=agent.explained_var, entropy=agent.entropy)
                logger.save_metrics('standard', **values)
            if args.eval_freq > 0 and (step == 1 or step % args.eval_freq == 0):
                # The wrapper switches inside step(). The policy is evaluated on
                # the new task at exact multiples, including the final boundary.
                evaluated = task_metadata(env)
                tic = progress.evaluation_start(step, evaluated, kind='periodic', episodes=args.task_eval_episodes)
                result = evaluate(env, agent, args.task_eval_episodes, device)
                values = _summarize_evaluation(result)
                progress.evaluation_end(step, evaluated, kind='periodic', metrics=values,
                                        episode_returns=result['episodic_returns'], started_at=tic)
                logger.save_metrics('eval', **values, eval_step=step, eval_task_id=evaluated['task_id'],
                    eval_task_name=evaluated['task_name'], task_end_evaluation=False,
                    runtime=(time.perf_counter() - start) / 60, obs_running_mean=env.obs_mean, obs_running_var=env.obs_var)
            if args.save_model_freq > 0 and step % args.save_model_freq == 0:
                logger.save_metrics('model', agent=agent, total_num_steps=step, save_path=args.output, save_tag=tag)
                logger.save_metrics('states', states=agent.obs.detach().clone(), total_num_steps=step, save_path=args.output, save_tag=tag)
        logger.finalize_task_performance(change_freq=args.change_freq, num_steps=args.num_steps)
        logger.save_to_file(args.output, tag)
        progress.finish(args.num_steps)
        return logger
    finally:
        close = getattr(env, 'close', None) or getattr(getattr(env, 'env', None), 'close', None)
        if close is not None:
            close()


if __name__ == '__main__':
    train(parse_args())
