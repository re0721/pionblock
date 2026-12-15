"""Training curves, evaluation summaries, optional episode tables and checkpoints."""
import csv
import json
import os
import pickle
from collections import defaultdict
import numpy as np
class RLLogger:
    RUN_METADATA_COLUMNS = [
        'experiment_id', 'experiment_label', 'algorithm',
        'sweep_parameter', 'sweep_value', 'resolved_hyperparameters', 'seed',
    ]

    def __init__(self, save_freq, save_model_freq=None, config_idx=0, *, export_csv=False):
        self.metrics = defaultdict(list)
        self.save_freq = save_freq
        self.save_model_freq = save_model_freq  # how often to save the model checkpoints (less frequent usually)
        self.export_csv = export_csv

    def save_metrics(self, option, agent=None, loss=None, episode_return=None, save_path="", save_tag="", *args,
                     **kwargs):
        # save model
        if option == 'standard':
            self.metrics['loss'].append(loss)
            for k, v in kwargs.items():
                self.metrics[k].append(v)
        elif option == 'episode':
            self.metrics['return'].append(episode_return)
            for k, v in kwargs.items():
                self.metrics[k].append(v)
        elif option == 'eval':
            # eval_return
            for k, v in kwargs.items():
                self.metrics[k].append(v)
        elif option == 'model':
            model_dir = os.path.join(save_path, 'models')
            os.makedirs(model_dir, exist_ok=True)
            agent.save_model(
                os.path.join(
                    model_dir,
                    f'model_{save_tag}_{kwargs.get("total_num_steps")}.pyt',
                )
            )
            print('saved agent')
        elif option == 'states':
            states = kwargs['states']
            import torch
            model_dir = os.path.join(save_path, 'models')
            os.makedirs(model_dir, exist_ok=True)
            torch.save(
                states,
                os.path.join(
                    model_dir,
                    f'states_{save_tag}_{kwargs.get("total_num_steps")}.pt',
                ),
            )
            print('saved states')

    def reset(self):
        self.metrics = defaultdict(list)

    def _run_metadata(self):
        def first(key, default=''):
            values = self.metrics.get(key, [])
            return values[0] if values else default

        return {
            'experiment_id': first('experiment_id'),
            'experiment_label': first('experiment_label'),
            'algorithm': first('algorithm'),
            'sweep_parameter': first('sweep_parameter'),
            'sweep_value': first('sweep_value'),
            'resolved_hyperparameters': json.dumps(
                first('resolved_hyperparameters', {}), sort_keys=True
            ),
            'seed': first('run_seed'),
        }

    def record_task_performance(
        self,
        task_id,
        task_name,
        total_num_steps,
        evaluation_metrics,
        num_samples,
        episode_returns=None,
        episode_lengths=None,
    ):
        """Store one explicit task-end performance result."""
        mean_success = evaluation_metrics.get('mean_eval_success', np.nan)
        if np.isfinite(mean_success):
            metric_name = 'mean_eval_success'
        elif 'mean_eval_return' in evaluation_metrics:
            metric_name = 'mean_eval_return'
        else:
            raise ValueError(
                'Task performance requires mean_eval_success or mean_eval_return'
            )

        self.metrics['task_end_task_id'].append(int(task_id))
        self.metrics['task_end_task_name'].append(str(task_name))
        self.metrics['task_end_step'].append(int(total_num_steps))
        self.metrics['task_end_metric'].append(metric_name)
        self.metrics['task_end_performance'].append(
            float(evaluation_metrics[metric_name])
        )
        self.metrics['task_end_num_samples'].append(int(num_samples))
        self.metrics['task_end_mean_return'].append(
            float(evaluation_metrics.get('mean_eval_return', np.nan))
        )
        self.metrics['task_end_std_return'].append(
            float(evaluation_metrics.get('std_eval_return', np.nan))
        )
        self.metrics['task_end_mean_success'].append(
            float(evaluation_metrics.get('mean_eval_success', np.nan))
        )
        self.metrics['task_end_online_return_mean_5'].append(
            float(evaluation_metrics.get('online_return_mean_5_at_task_end', np.nan))
        )
        self.metrics['task_end_online_return_min_5'].append(
            float(evaluation_metrics.get('online_return_min_5_at_task_end', np.nan))
        )
        self.metrics['task_end_online_return_max_5'].append(
            float(evaluation_metrics.get('online_return_max_5_at_task_end', np.nan))
        )
        self.metrics['task_end_episode_returns'].append(
            [
                float(value)
                for value in (
                    [] if episode_returns is None else episode_returns
                )
            ]
        )
        self.metrics['task_end_episode_lengths'].append(
            [
                int(value)
                for value in (
                    [] if episode_lengths is None else episode_lengths
                )
            ]
        )

    def finalize_task_performance(self, change_freq, num_steps):
        """Create missing task summaries from the final half of eval points.

        Procgen emits exact boundary evaluations and therefore reaches this
        method with task summaries already populated. Older environments did
        not expose a boundary event, so their summaries retain the plotting
        convention already used by this repository: average the last 50% of
        periodic evaluations belonging to each task.
        """
        if self.metrics.get('task_end_performance'):
            self.print_task_performance()
            return

        metric_name = None
        if self.metrics.get('mean_eval_success'):
            metric_name = 'mean_eval_success'
        elif self.metrics.get('mean_eval_return'):
            metric_name = 'mean_eval_return'
        if metric_name is None:
            print('No evaluation samples were available for task performance.')
            return

        values = self.metrics[metric_name]
        steps = self.metrics.get('eval_step', list(range(len(values))))
        task_ids = self.metrics.get('eval_task_id')
        task_names = self.metrics.get('eval_task_name')
        if not task_ids or len(task_ids) != len(values):
            task_count = max(1, int(np.ceil(num_steps / change_freq)))
            task_ids = [
                min(int(step // change_freq) + 1, task_count) for step in steps
            ]
        if not task_names or len(task_names) != len(values):
            task_names = [f'task_{task_id}' for task_id in task_ids]

        task_count = max(1, int(np.ceil(num_steps / change_freq)))
        for task_id in dict.fromkeys(task_ids):
            # Some legacy environments construct the next task on the final
            # transition. Its evaluation is outside the requested sequence.
            if int(task_id) < 1 or int(task_id) > task_count:
                continue
            indices = [i for i, value in enumerate(task_ids) if value == task_id]
            task_values = [float(values[i]) for i in indices]
            final_half = task_values[len(task_values) // 2 :]
            task_metrics = {
                metric_name: float(np.mean(final_half)),
                'mean_eval_return': (
                    float(np.mean(final_half))
                    if metric_name == 'mean_eval_return' else np.nan
                ),
                'std_eval_return': (
                    float(np.std(final_half, ddof=1))
                    if metric_name == 'mean_eval_return' and len(final_half) > 1
                    else 0.0 if metric_name == 'mean_eval_return' else np.nan
                ),
                'mean_eval_success': (
                    float(np.mean(final_half))
                    if metric_name == 'mean_eval_success' else np.nan
                ),
            }
            final_index = indices[-1]
            self.record_task_performance(
                task_id=task_id,
                task_name=task_names[final_index],
                total_num_steps=steps[final_index],
                evaluation_metrics=task_metrics,
                num_samples=len(final_half),
            )

        self.print_task_performance()

    def print_task_performance(self):
        performances = self.metrics.get('task_end_performance', [])
        if not performances:
            return
        print('Task-end performance summary')
        for index, (task_id, task_name, step, metric, performance) in enumerate(zip(
            self.metrics['task_end_task_id'],
            self.metrics['task_end_task_name'],
            self.metrics['task_end_step'],
            self.metrics['task_end_metric'],
            performances,
        )):
            message = (
                f'  task={task_id} name={task_name} step={step} '
                f'{metric}={performance:.6f}'
            )
            online_mean = self.metrics['task_end_online_return_mean_5'][index]
            if np.isfinite(online_mean):
                message += f' online_return_mean_5={online_mean:.6f}'
            print(message)
        print(f'  overall_mean={float(np.mean(performances)):.6f}')

    def _save_task_performance_csv(self, save_path, save_tag):
        performances = self.metrics.get('task_end_performance', [])
        if not performances:
            return
        metadata = self._run_metadata()
        columns = self.RUN_METADATA_COLUMNS + [
            'task_id', 'task_name', 'step', 'metric', 'performance',
            'num_samples', 'mean_return', 'std_return', 'mean_success',
            'online_return_mean_5', 'online_return_min_5',
            'online_return_max_5',
        ]
        output_path = os.path.join(save_path, f'performance_{save_tag}.csv')
        with open(output_path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            for index, performance in enumerate(performances):
                writer.writerow({
                    **metadata,
                    'task_id': self.metrics['task_end_task_id'][index],
                    'task_name': self.metrics['task_end_task_name'][index],
                    'step': self.metrics['task_end_step'][index],
                    'metric': self.metrics['task_end_metric'][index],
                    'performance': performance,
                    'num_samples': self.metrics['task_end_num_samples'][index],
                    'mean_return': self.metrics['task_end_mean_return'][index],
                    'std_return': self.metrics['task_end_std_return'][index],
                    'mean_success': self.metrics['task_end_mean_success'][index],
                    'online_return_mean_5': self.metrics['task_end_online_return_mean_5'][index],
                    'online_return_min_5': self.metrics['task_end_online_return_min_5'][index],
                    'online_return_max_5': self.metrics['task_end_online_return_max_5'][index],
                })
            writer.writerow({
                **metadata,
                'task_id': 'overall',
                'metric': self.metrics['task_end_metric'][-1],
                'performance': float(np.mean(performances)),
                'num_samples': int(np.sum(self.metrics['task_end_num_samples'])),
            })

    def _save_training_episodes_csv(self, save_path, save_tag):
        """Write every completed online episode with its owning task."""
        episode_returns = self.metrics.get('return', [])
        if not episode_returns:
            return

        output_path = os.path.join(save_path, f'episodes_{save_tag}.csv')
        metadata = self._run_metadata()
        columns = self.RUN_METADATA_COLUMNS + [
            'episode_index', 'task_episode_index', 'task_id',
            'task_name', 'step', 'episode_return', 'episode_length',
        ]
        task_episode_counts = defaultdict(int)
        def metric_at(key, index, default=''):
            values = self.metrics.get(key, [])
            return values[index] if index < len(values) else default

        with open(output_path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            for index, episode_return in enumerate(episode_returns):
                task_id = metric_at('episode_task_id', index, None)
                task_episode_counts[task_id] += 1
                writer.writerow({
                    **metadata,
                    'episode_index': index + 1,
                    'task_episode_index': task_episode_counts[task_id],
                    'task_id': task_id,
                    'task_name': metric_at('episode_task_name', index),
                    'step': metric_at('step', index),
                    'episode_return': float(episode_return),
                    'episode_length': metric_at('episode_length', index),
                })

    def _save_task_evaluation_episodes_csv(self, save_path, save_tag):
        """Write the individual raw-return episodes used at task boundaries."""
        all_returns = self.metrics.get('task_end_episode_returns', [])
        if not any(all_returns):
            return

        output_path = os.path.join(
            save_path, f'task_eval_episodes_{save_tag}.csv'
        )
        metadata = self._run_metadata()
        columns = self.RUN_METADATA_COLUMNS + [
            'task_id', 'task_name', 'step', 'eval_episode_index',
            'episode_return', 'episode_length',
        ]
        with open(output_path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            for task_index, episode_returns in enumerate(all_returns):
                episode_lengths = self.metrics.get(
                    'task_end_episode_lengths', []
                )
                episode_lengths = (
                    episode_lengths[task_index]
                    if task_index < len(episode_lengths) else []
                )
                for episode_index, episode_return in enumerate(episode_returns):
                    writer.writerow({
                        **metadata,
                        'task_id': self.metrics['task_end_task_id'][task_index],
                        'task_name': self.metrics['task_end_task_name'][task_index],
                        'step': self.metrics['task_end_step'][task_index],
                        'eval_episode_index': episode_index + 1,
                        'episode_return': float(episode_return),
                        'episode_length': (
                            episode_lengths[episode_index]
                            if episode_index < len(episode_lengths) else ''
                        ),
                    })

    def save_to_file(self, save_path, save_tag):
        os.makedirs(save_path, exist_ok=True)

        # np.save(save_path + f'data_{save_tag}.npy', self.metrics)
        output_path = os.path.join(save_path, f'data_{save_tag}.pkl')
        temporary_path = output_path + '.tmp'
        with open(temporary_path, 'wb') as file:
            pickle.dump(self.metrics, file, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary_path, output_path)
        # The pickle retains all metrics; CSVs duplicate them (and repeat the
        # full configuration on every row), so export them only on request.
        if self.export_csv:
            self._save_task_performance_csv(save_path, save_tag)
            self._save_training_episodes_csv(save_path, save_tag)
            self._save_task_evaluation_episodes_csv(save_path, save_tag)

    def plot_summary(self):
        ''' Prints averages of the metrics '''
        ...


def _summarize_evaluation(eval_results):
    episodic_returns = np.asarray(eval_results['episodic_returns'], dtype=np.float64)
    if episodic_returns.size == 0:
        raise ValueError('evaluate_agent returned no episodic returns')
    summary = {
        'mean_eval_return': float(np.mean(episodic_returns)),
        'std_eval_return': float(
            np.std(episodic_returns, ddof=1) if episodic_returns.size > 1 else 0.0
        ),
        'min_eval_return': float(np.min(episodic_returns)),
        'max_eval_return': float(np.max(episodic_returns)),
    }
    if 'successes' in eval_results:
        successes = np.asarray(eval_results['successes'], dtype=np.float64)
        if successes.size:
            summary['mean_eval_success'] = float(np.mean(successes))
            summary['std_eval_success'] = float(
                np.std(successes, ddof=1) if successes.size > 1 else 0.0
            )
    if 'episode_steps' in eval_results:
        episode_steps = np.asarray(eval_results['episode_steps'])
        if episode_steps.size:
            summary['mean_eval_steps'] = float(np.mean(episode_steps))
            summary['best_eval_steps'] = int(np.min(episode_steps))
    return summary
