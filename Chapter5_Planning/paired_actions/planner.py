"""Invoke the frozen official policy once on the observed common prefix."""
from pathlib import Path
import os
import sys

import cv2
import numpy as np
from PIL import Image
import torch

ROOT = Path(os.environ.get('SAFEDRIVE_ROOT', './external/safedrive_repro')).resolve()
REPO = ROOT / 'repo'
for folder in (REPO, REPO/'third_party/bench2drive/leaderboard',
               REPO/'third_party/bench2drive/scenario_runner', ROOT/'modules_proto/v3'):
    sys.path.insert(0, str(folder))
from team_code.agent_safedrive import SafeDriveAgent, TASK_PROMPT, command_prompt, world_block_text
from control_geometry import along_path


class FrozenPlanner:
    def __init__(self):
        os.chdir(REPO)
        torch.manual_seed(1)
        self.agent = object.__new__(SafeDriveAgent)
        self.agent.setup(str(ROOT/'runtime_checkpoints/safedrive_vla/model.ckpt'))
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(1)
        torch.set_num_threads(2)

    @torch.inference_mode()
    def predict(self, samples, targets, command):
        agent = self.agent
        for buffer in (agent.wm_speeds, agent.wm_thetas, agent.wm_frames):
            buffer.clear()
        agent.commands.clear()
        agent.commands.extend([command, command])
        for idx, (rgb, speed, yaw) in enumerate(samples):
            agent.step = idx * agent.frame_subsample
            wm = agent._world_model_inputs(rgb, speed, yaw)
        rgb, speed, _ = samples[-1]
        instruction = command_prompt(command, command, int(np.linalg.norm(targets[0])))
        prompt = f"Current speed: {round(speed,1)} m/s. {instruction} {TASK_PROMPT}" + world_block_text(agent.wm_steps)
        conv = [[{'role':'user','content':[{'type':'text','text':prompt},{'type':'image'}]}]]
        text = agent.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        cropped = rgb[:int(rgb.shape[0]-(rgb.shape[0]*4.8)//16)]
        inputs = agent.processor(text=text, images=[Image.fromarray(cropped)], padding=True, return_tensors='pt').to(agent.device)
        tube, state, actions = [torch.from_numpy(x).to(agent.device)[None] for x in wm]
        agent.model.set_conditioning(target_points=torch.as_tensor(targets, device=agent.device,dtype=torch.float32)[None],
                                     wm_tubelet=tube,wm_state=state,wm_actions=actions)
        try:
            tokens = agent.model.vlm.generate(**inputs, do_sample=False, max_new_tokens=agent.config.max_new_tokens,
                                              pad_token_id=agent.tokenizer.pad_token_id or agent.tokenizer.eos_token_id)
            path = agent._predict_path(tokens, inputs)
        finally:
            agent.model.clear_conditioning()
        ids = [t-agent.model.action_start_id for t in tokens[0, inputs['input_ids'].shape[1]:].tolist()
               if agent.model.action_start_id <= t < agent.model.action_end_id][:agent.horizon]
        tr = agent.action_tokenizer.rollout_xy(ids + [0]*(agent.horizon-len(ids)))
        path = tr if path is None else path
        dist = np.cumsum(np.linalg.norm(np.diff(np.vstack([[0.,0.],tr]),axis=0),axis=1))
        times = np.arange(1,11)*.25
        stop = np.minimum(times, speed/6)
        paths = {name: along_path(d,path).tolist() for name,d in
                 [('official',dist),('slower',dist*.5),('brake',speed*stop-3*stop**2)]}
        if not ids or not np.isfinite(np.array(list(paths.values()))).all():
            raise ValueError('Invalid official action tokens or nonfinite trajectory')
        return dict(candidates=paths,action_token_ids=ids,prompt=prompt,official_lateral_path=path.tolist(),
                    official_trajectory=tr.tolist(),target_points=targets.tolist())
