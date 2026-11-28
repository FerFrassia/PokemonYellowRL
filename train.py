import time
import numpy as np
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, BaseCallback
from wrapper import make_env
import argparse
import os
import pandas as pd
from constants import VIDEOFOLDERNAME

SEED = 55

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--start-state')
    return parser.parse_args()

def make_vec(n_envs=8, n_stack=4, env_kwargs=None):
    venv = make_vec_env(make_env, n_envs=n_envs, env_kwargs=env_kwargs, vec_env_cls=SubprocVecEnv, vec_env_kwargs=dict(start_method='spawn'))
    return VecFrameStack(venv, n_stack=n_stack)

def benchmark(venv, n_iters=200):
    #Step with random actions. Return (steps_per_sec, episode_rewards)
    venv.reset()
    start = time.time()
    total_rewards = []
    for _ in range(n_iters):
        actions = []
        for _ in range(venv.num_envs):
            actions.append(venv.action_space.sample())

        obs, rewards, dones, infos = venv.step(actions)
        for i in range(venv.num_envs):
            if dones[i]:  # env i finished
                total_rewards.append(infos[i]['episode']['r'])


    elapsed = time.time() - start
    steps_per_sec = n_iters * venv.num_envs / elapsed
    return steps_per_sec, total_rewards

def train(name, venv, eval_venv, total_timesteps=600_000):
    os.makedirs('models/final', exist_ok=True)

    model = PPO('CnnPolicy',
                venv,
                n_steps=128,
                batch_size=128,
                n_epochs=4,
                gamma=0.99,
                ent_coef=0.02,
                learning_rate=3e-4,
                device='cuda',
                verbose=1,
                tensorboard_log='runs',
                seed=SEED)

    checkpoint_callback = CheckpointCallback(save_freq=25_000 // venv.num_envs,
                                             save_path='models/checkpoints',
                                             name_prefix=name)

    eval_callback = EvalCallback(eval_venv,
                                 best_model_save_path='models/best/' + name,
                                 log_path='models/best/' + name,
                                 eval_freq=25_000 // venv.num_envs,
                                 n_eval_episodes=3,
                                 deterministic=False)

    model.learn(total_timesteps=total_timesteps, log_interval=10, tb_log_name=name, callback=[checkpoint_callback, eval_callback])
    model.save('models/final/' + name)
    return model

class RecordCallback(BaseCallback):
    
    def __init__(self, name, verbose: int = 0):
        super().__init__(verbose)
        self.name = name
        self.rows = []
        self.first_flush = True
        
    def _on_training_start(self):
        self.episode_ids = np.zeros(self.training_env.num_envs, dtype=int)
        videoPath = os.path.join('.', VIDEOFOLDERNAME, self.name)
        os.makedirs(videoPath, exist_ok=True)
        
    def _on_step(self) -> bool:
        for i, info in enumerate(self.locals['infos']):            
            self.rows.append([self.num_timesteps, i, self.episode_ids[i], info['current_map'], info['player_x'], info['player_y'], self.locals['actions'][i]])
            if self.locals['dones'][i]:
                self.episode_ids[i] += 1
            
        if len(self.rows) >= 1000:
            self._flush()
            self.first_flush = False
            self.rows = []
        
        return True
    
    def _on_training_end(self):
        if len(self.rows) > 0:
            self._flush()
   
    def _flush(self):
        videoPath = os.path.join('.', VIDEOFOLDERNAME, self.name, 'trainRecord.tsv')
        df = pd.DataFrame(self.rows, columns=['timestep', 'env_id', 'episode_id', 'current_map', 'player_x', 'player_y', 'action'])
        df.to_csv(videoPath, mode='w' if self.first_flush else 'a', header=self.first_flush, index=False, sep='\t')
   
if __name__ == '__main__':
    args = parse_args()
    if args.start_state is not None:
        if not os.path.exists(os.path.join('.', 'integrations', 'PokemonYellow-GameBoy', args.start_state + '.state')):
              raise SystemExit('ERROR: state does not exist')

    venv = make_vec(env_kwargs={'start_state': args.start_state})
    eval_venv = make_vec(n_envs=1, env_kwargs={'start_state': args.start_state})

    train(args.name, venv, eval_venv)
    venv.close()
    eval_venv.close()
