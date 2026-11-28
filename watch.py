from stable_baselines3 import PPO
from train import make_vec
import imageio as imageio
import json
import os
import numpy as np
import cv2
from wrapper import PokemonYellowEnv
import argparse
from constants import VIDEOFOLDERNAME, POSITION_LOG_COLUMNS
import pandas as pd

NUM_ENVS = 24
ROWS = 4
COLS = 6
LIVE_SCALE = 4
LIVE_DELAY_MS = 100
VIRIDIAN_CITY_PATH = os.path.join('.', 'assets', 'maps', 'viridian_city.png')
VIRIDIAN = 'viridian'
ROUTE_01_PATH = os.path.join('.', 'assets', 'maps', 'route_01.png')
ROUTE_01 = 'route_01'
PALLET_TOWN = os.path.join('.', 'assets', 'maps', 'pallet_town.png')
PALLET = 'pallet'
TILE_SIZE = 16
DIRECTIONS = ['DOWN', 'UP', 'LEFT', 'RIGHT']
SPRITES_FOLDER = os.path.join('.', 'assets', 'sprites')
SPRITE_PATHS = [os.path.join(SPRITES_FOLDER, 'ash_down.png'), os.path.join(SPRITES_FOLDER, 'ash_up.png'), os.path.join(SPRITES_FOLDER, 'ash_left.png'), os.path.join(SPRITES_FOLDER, 'ash_right.png')]
SPRITE_WIDTH = 16
SPRITE_HEIGHT = 16
SPRITES = {'DOWN': cv2.imread(SPRITE_PATHS[0], cv2.IMREAD_UNCHANGED), 'UP': cv2.imread(SPRITE_PATHS[1], cv2.IMREAD_UNCHANGED), 'LEFT': cv2.imread(SPRITE_PATHS[2], cv2.IMREAD_UNCHANGED), 'RIGHT': cv2.imread(SPRITE_PATHS[3], cv2.IMREAD_UNCHANGED)}
SUB_FRAMES = 4
FPS = 50
MAX_RENDER_STEPS = None
JUMP_DISTANCE = 1.5 * TILE_SIZE  # a bigger move than this between steps is a jump (reset/warp), not a walk
ENV_COLUMN = 'env_id'  # name of the env column in POSITION_LOG_COLUMNS

map_origins = {}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--start-state')
    return parser.parse_args()

def checkpoint_path(name):
   return os.path.join('models', 'best', name, 'best_model.zip')

def create_videos(name, start_state=None):
   position_log_path = create_gameplay_video(name, start_state)
   create_map_video(name, position_log_path)

def convert_relative_position_to_global_position(x, y, map_id):
   if map_id not in map_origins:
      return None

   global_x = map_origins[map_id][0] + x * TILE_SIZE
   global_y = map_origins[map_id][1] + y * TILE_SIZE
   return (global_x, global_y)

def draw_sprite(position, direction, background_map):
   sprite = SPRITES[direction]
   mask = sprite[:,:,3] > 0
   x = int(round(position[0]))
   y = int(round(position[1]))
   map_height, map_width = background_map.shape[:2]
   if x < 0 or y < 0 or x + SPRITE_WIDTH > map_width or y + SPRITE_HEIGHT > map_height:
      return  # outside the stitched map, nothing to draw
   region = background_map[y:y+SPRITE_HEIGHT, x:x+SPRITE_WIDTH]
   region[mask] = sprite[:,:,:3][mask]

def is_jump(previous_position, new_position):
   """True when the agent did not walk between two steps (first appearance, reset, or warp)."""
   if previous_position is None or new_position is None:
      return True
   distance = np.hypot(new_position[0] - previous_position[0], new_position[1] - previous_position[1])
   return distance > JUMP_DISTANCE

def calculate_direction(previous_position, new_position, last_direction):
   """Direction the agent faces after moving from previous_position to new_position."""
   if is_jump(previous_position, new_position):
      return last_direction

   dx = new_position[0] - previous_position[0]
   dy = new_position[1] - previous_position[1]
   if dx == 0 and dy == 0:
      return last_direction  # no movement: keep facing the same way

   if abs(dx) > abs(dy):
      return 'RIGHT' if dx > 0 else 'LEFT'
   return 'DOWN' if dy > 0 else 'UP'

def interpolate(previous_position, new_position, k, total):
   """Position k/total of the way from previous_position to new_position. Jumps snap to the new position."""
   if is_jump(previous_position, new_position):
      return new_position
   fraction = k / total
   return (previous_position[0] + (new_position[0] - previous_position[0]) * fraction,
           previous_position[1] + (new_position[1] - previous_position[1]) * fraction)

#needs create_gameplay_video to run first, to store the agents logs
def create_map_video(name, position_log_path):
   print('creating map video')
   background_map = create_background_map(name)

   rows = pd.read_csv(position_log_path, sep='\t')
   positions = []
   for row in rows.itertuples(index=False):
      positions.append(convert_relative_position_to_global_position(row.player_x, row.player_y, row.current_map))
   rows['position'] = positions

   map_video_path = os.path.join(VIDEOFOLDERNAME, name, name + '_map.mp4')
   last_positions = {}
   last_directions = {}

   with imageio.get_writer(map_video_path, fps=FPS) as writer:
      for rendered_steps, (timestep, batch) in enumerate(rows.groupby('timestep')):
         if MAX_RENDER_STEPS is not None and rendered_steps >= MAX_RENDER_STEPS:
            break

         # where each agent is at this step (None = no background for that map)
         new_positions = {}
         for row in batch.itertuples():
            position = row.position
            new_positions[getattr(row, ENV_COLUMN)] = position if isinstance(position, tuple) else None

         # direction is decided once per step, from the previous position
         for env, new_position in new_positions.items():
            last_directions[env] = calculate_direction(last_positions.get(env), new_position, last_directions.get(env, 'DOWN'))

         # all agents move together, sub-frame by sub-frame
         for k in range(1, SUB_FRAMES + 1):
            frame = background_map.copy()
            for env, new_position in new_positions.items():
               if new_position is None:
                  continue
               position = interpolate(last_positions.get(env), new_position, k, SUB_FRAMES)
               draw_sprite(position, last_directions[env], frame)
            writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

         last_positions.update(new_positions)

   print('..done, saved', map_video_path)

def create_background_map(name):
   viridian = cv2.imread(VIRIDIAN_CITY_PATH)
   route_01 = cv2.imread(ROUTE_01_PATH)
   route_01 = route_01[:,1:] #delete 1 pixel column from the left of the image
   pallet_town = cv2.imread(PALLET_TOWN)

   viridian_height, viridian_width, _ = viridian.shape
   route_01_height, route_01_width, _ = route_01.shape
   pallet_town_height, pallet_town_width, _ = pallet_town.shape

   map_height = viridian_height + route_01_height + pallet_town_height
   map_width = max(viridian_width, route_01_width, pallet_town_width)

   background_map = np.zeros((map_height, map_width, 3), np.uint8)

   background_map[0:viridian_height, 0:viridian_width] = viridian
   route_01_x_offset = int((map_width / 2) - (route_01_width / 2))
   background_map[viridian_height:viridian_height+route_01_height, route_01_x_offset:route_01_x_offset + route_01_width] = route_01
   pallet_town_x_offset = int((map_width / 2) - (pallet_town_width / 2))
   background_map[viridian_height + route_01_height:viridian_height + route_01_height + pallet_town_height, pallet_town_x_offset:pallet_town_x_offset+pallet_town_width] = pallet_town

   os.makedirs(os.path.join(VIDEOFOLDERNAME, name), exist_ok=True)
   cv2.imwrite(os.path.join(VIDEOFOLDERNAME, name, 'background_map.png'), background_map)

   map_origins[1] = (0,0) #viridian
   map_origins[12] = (route_01_x_offset, viridian_height) #route 01
   map_origins[0] =  (pallet_town_x_offset, viridian_height+route_01_height) #pallet

   return background_map

def flush(path, log):
   df = pd.DataFrame(log, columns=POSITION_LOG_COLUMNS)
   df.to_csv(path, mode='w', header=True, index=False, sep='\t')

def create_gameplay_video(name, start_state=None):
   print('creating gameplay video')
   assert ROWS * COLS == NUM_ENVS
   VIDEOPATH = os.path.join(VIDEOFOLDERNAME, name, name + '.mp4')
   summary_log_path = os.path.join(VIDEOFOLDERNAME, name, 'summary_log.json')
   position_log_path = os.path.join(VIDEOFOLDERNAME, name, 'position_log.tsv')

   model = PPO.load(checkpoint_path(name), device='cpu')
   venv = make_vec(n_envs=NUM_ENVS, env_kwargs={'start_state': start_state})
   try:
      obs = venv.reset()
      summary_log = []
      positions_log = []
      os.makedirs(os.path.join(VIDEOFOLDERNAME, name), exist_ok=True)
      battle_steps = [0 for _ in range(NUM_ENVS)]
      battle_starts = [0 for _ in range(NUM_ENVS)]
      was_in_battle = [False for _ in range(NUM_ENVS)]
      actions_in_battle = [{action_name: 0 for action_name in PokemonYellowEnv.ACTIONS} for _ in range(NUM_ENVS)]

      with imageio.get_writer(VIDEOPATH, fps=10) as writer:
         step = 0
         while (True):
            actions, _ = model.predict(obs)
            obs, rewards, dones, infos = venv.step(actions)

            for i in range(NUM_ENVS):
               if infos[i]['is_in_battle']:
                  battle_steps[i] += 1
                  actions_in_battle[i][PokemonYellowEnv.ACTIONS[int(actions[i])]] += 1

                  if not was_in_battle[i]:
                     was_in_battle[i] = True
                     battle_starts[i] += 1
               else:
                  was_in_battle[i] = False

               positions_log.append([step, i, 0, infos[i]['current_map'], infos[i]['player_x'], infos[i]['player_y'], int(actions[i])])

               if dones[i]:
                  summary_log.append({'env': i,
                                    'player_x': int(infos[i]['player_x']),
                                    'player_y': int(infos[i]['player_y']),
                                    'current_map': int(infos[i]['current_map']),
                                    'reward': float(infos[i]['episode']['r']),
                                    'new_maps': int(infos[i]['new_maps']),
                                    'exp_gained': int(infos[i]['exp_gained']),
                                    'amount_of_visited_tiles': int(infos[i]['amount_of_visited_tiles']),
                                    'battle_steps': battle_steps[i],
                                    'battle_starts': battle_starts[i],
                                    'actions_in_battle': actions_in_battle[i]})


            envFrames = venv.get_images()
            for i in range(NUM_ENVS):
               cv2.putText(envFrames[i], str(i), (10, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
               h, w = envFrames[i].shape[:2]
               cv2.rectangle(envFrames[i], (0, 0), (w-1, h-1), (0, 0, 0), 1)

            rows = [np.hstack(envFrames[r*COLS:(r+1)*COLS]) for r in range(ROWS)]
            grid = np.vstack(rows)

            writer.append_data(grid)
            if len(summary_log) >= NUM_ENVS:
               break

            step += 1


         flush(position_log_path, positions_log)
         with open(summary_log_path, "w", encoding="utf-8") as f:
            json.dump(summary_log, f, indent=2)

   finally:
      venv.close()

   print('..done')
   return position_log_path

def watch_live_game(name, start_state=None):
   model = PPO.load(checkpoint_path(name), device='cpu')
   venv = make_vec(n_envs=1, env_kwargs={'max_steps': None, 'start_state': start_state})
   try:
      obs = venv.reset()

      while (True):
         actions, _ = model.predict(obs)
         obs, rewards, dones, infos = venv.step(actions)

         frame = venv.get_images()[0]
         frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
         frame = cv2.resize(frame, None, fx=LIVE_SCALE, fy=LIVE_SCALE, interpolation=cv2.INTER_NEAREST)
         cv2.imshow('Pokemon Yellow - ' + name, frame)

         if cv2.waitKey(LIVE_DELAY_MS) & 0xFF == ord('q'):
            break

   finally:
      venv.close()
      cv2.destroyAllWindows()



if __name__ == '__main__':
   args = parse_args()
   if args.start_state is not None:
      if not os.path.exists(os.path.join('.', 'integrations', 'PokemonYellow-GameBoy', args.start_state + '.state')):
         raise SystemExit('ERROR: state does not exist')
      
   if args.live:
      watch_live_game(args.name, args.start_state)
   else:
      create_videos(args.name, args.start_state)