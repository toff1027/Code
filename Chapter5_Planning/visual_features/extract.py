"""Cache frozen InternVL and world-model features from observed CARLA histories."""
import argparse
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn.functional import adaptive_avg_pool2d

from alignment import read, sha, write
from team_code.agent_safedrive import SafeDriveAgent


FORMAT_VERSION = 1


def camera_images(archive, records):
    images = []
    for item in records:
        path = archive / item['path']
        assert sha(path) == item['sha256']
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return images


def body_actions(waypoints):
    points = np.asarray(waypoints, dtype=np.float64)
    assert points.shape == (10, 2)
    # Candidate anchors are sampled at 4 Hz, while the world model advances at 2 Hz.
    steps = np.diff(np.vstack([np.zeros(2), points[1::2]]), axis=0)
    yaw = 0.
    result = []
    for dx, dy in steps:
        heading = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-4 else yaw
        turn = (heading - yaw + math.pi) % (2 * math.pi) - math.pi
        result.append((dx * math.cos(yaw) + dy * math.sin(yaw),
                       -dx * math.sin(yaw) + dy * math.cos(yaw), turn))
        yaw = heading
    return np.asarray(result, dtype=np.float32)


def crop_rgb(image):
    # Use the official planner's 4.8/16 bottom crop.
    return Image.fromarray(image[:int(image.shape[0] - (image.shape[0] * 4.8) // 16)])


def half(t):
    result = t.float().cpu().numpy().astype(np.float16)
    assert np.isfinite(result).all()
    return result


class FrozenFeatures:
    def __init__(self, checkpoint=None, *, agent=None):
        if agent is None:
            agent = object.__new__(SafeDriveAgent)
            agent.setup(str(checkpoint))
        self.agent = agent
        self.model = self.agent.model.requires_grad_(False).eval()
        self.vision_backbone = self.model.vlm.get_base_model()
        assert self.model.world_model_enabled and self.agent.wm_steps == 5
        self.device = self.agent.device

    @torch.inference_mode()
    def vision(self, images, prompt, verify):
        agent = self.agent
        cropped = [crop_rgb(img) for img in images]
        features = agent.processor.image_processor(images=cropped, crop_to_patches=True, return_tensors='pt')
        tiles = np.asarray(features['num_patches'], dtype=int)
        pixels = features['pixel_values']
        assert tiles.shape == (len(images),) and np.all(tiles == tiles[0]) and pixels.shape[0] == tiles.sum()
        if verify:
            conv = [[{'role': 'user', 'content': [{'type': 'text', 'text': prompt}, {'type': 'image'}]}]]
            text = agent.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
            official = agent.processor(text=text, images=[cropped[-1]], padding=True, return_tensors='pt')
            torch.testing.assert_close(pixels[-tiles[-1]:], official['pixel_values'], atol=0, rtol=0)
        out = self.vision_backbone.get_image_features(pixel_values=pixels.to(self.device), return_dict=True)
        tokens = out.pooler_output
        patch_count = int(tiles[0])
        tokens_per_patch = int(agent.processor.image_seq_length)
        tokens = tokens.reshape(len(images) * patch_count, tokens_per_patch, -1)
        side = math.isqrt(tokens_per_patch)
        assert side**2 == tokens_per_patch
        grid = tokens.float().transpose(1, 2).reshape(tokens.shape[0], tokens.shape[-1], side, side)
        pooled = adaptive_avg_pool2d(grid, (2, 2)).flatten(2).transpose(1, 2)
        return half(pooled.reshape(len(images), patch_count, 4, -1))

    @torch.inference_mode()
    def world(self, images, records, bundle, names, verify):
        agent = self.agent
        for buffer in (agent.wm_speeds, agent.wm_thetas, agent.wm_frames, agent.commands):
            buffer.clear()
        agent.commands.extend((4, 4))
        for index, (image, state) in enumerate(zip(images, records)):
            agent.step = index * agent.frame_subsample
            tubelet, ego_state, navigation = agent._world_model_inputs(
                image, math.hypot(state['vx'], state['vy']), math.radians(state['yaw_deg']))
        actions = np.stack([*(body_actions(bundle['candidates'][name]) for name in names), navigation])
        n = len(actions)
        tube = torch.from_numpy(tubelet[None]).to(self.device)
        state = torch.from_numpy(ego_state[None]).to(self.device)
        actions_gpu = torch.from_numpy(actions).to(self.device)
        latents = self.model.dreamer(tube.repeat(n, 1, 1, 1, 1), actions_gpu, state.repeat(n, 1))
        b, k, hw, channels = latents.shape
        projector = self.model.world_state_projector
        dtype = next(projector.parameters()).dtype
        tokens = projector(latents.reshape(b * k, hw, channels).to(dtype)).reshape(b, k, -1)
        if verify:
            self.model.set_conditioning(wm_tubelet=tube, wm_actions=actions_gpu[-1:], wm_state=state)
            try:
                torch.testing.assert_close(tokens[-1:].float(), self.model._world_tokens.float(), atol=.02, rtol=.02)
            finally:
                self.model.clear_conditioning()
        return dict(world_candidates=half(tokens[:-1]), world_navigation=half(tokens[-1]),
                    world_latents=half(latents[:-1].mean(2)), world_actions=actions, world_ego_state=ego_state)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runtime', type=Path)
    p.add_argument('archive', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    archive, out, runtime = args.archive.resolve(), args.out.resolve(), args.runtime.resolve()
    alignment = read(out / 'alignment.json')
    checkpoint = runtime / 'runtime_checkpoints' / 'safedrive_vla' / 'model.ckpt'
    os.chdir(runtime / 'repo')
    torch.set_num_threads(2)
    torch.manual_seed(1)
    torch.backends.cudnn.benchmark = False
    start = time.monotonic()
    extractor = FrozenFeatures(checkpoint)
    print('MODEL_READY', type(extractor.vision_backbone).__name__, flush=True)
    groups = {g['group']: g for g in alignment['groups']}
    names = alignment['candidate_names']
    observations = alignment['observations']
    parts = out / f'parts_v{FORMAT_VERSION}'
    parts.mkdir(exist_ok=True)
    schemas = {}
    arrays = {}
    for i, key in enumerate(observations):
        observation = groups[key]
        target = parts / f'{i:03d}.npz'
        if not target.exists():
            images = camera_images(archive, observation['camera'])
            bundle = read(archive / observation['plan'])
            data = extractor.world(images, observation['camera'], bundle, names, verify=i == 0)
            data['vision'] = extractor.vision(images, bundle['prompt'], verify=i == 0)
            temp = target.with_suffix('.tmp.npz')
            np.savez(temp, observation=key, **data)
            temp.replace(target)
        with np.load(target, allow_pickle=False) as part:
            assert str(part['observation']) == key
            for name in part.files:
                if name == 'observation':
                    continue
                value = part[name]
                assert np.isfinite(value).all()
                schema = dict(shape=list(value.shape), dtype=str(value.dtype))
                assert schemas.setdefault(name, schema) == schema
                arrays.setdefault(name, []).append(value)
        if i == 0:
            print('FEATURE_SHAPES', schemas, flush=True)
        if (i + 1) % 8 == 0 or i + 1 == len(observations):
            print('EXTRACTED', i + 1, '/', len(observations), flush=True)

    row_index = {name: i for i, name in enumerate(observations)}
    np.savez_compressed(out / 'feature_cache.tmp.npz', observation_ids=np.asarray(observations),
                        group_ids=np.asarray(list(groups)),
                        observation_index=np.asarray([row_index[g['observation']] for g in groups.values()]),
                        **{name: np.stack(values) for name, values in arrays.items()})
    (out / 'feature_cache.tmp.npz').replace(out / 'feature_cache.npz')
    write(out / 'feature_schema.json', dict(format_version=FORMAT_VERSION, tensors=schemas,
          vision='Official InternVL projected tokens, 2x2 spatial mean pooling per tile',
          world='Official frozen V-JEPA2 dreamer and SafeDriveVLA projector; one rollout per candidate plus native navigation',
          world_times_s=[.5, 1., 1.5, 2., 2.5], image_times_s=[-1., -.75, -.5, -.25, 0.],
          candidate_names=names, extra_world_action='native navigation anchor',
          cuda_device=torch.cuda.get_device_name(), gpu_peak_bytes=torch.cuda.max_memory_allocated(),
          elapsed_s=time.monotonic() - start))
    print('EXTRACTION_DONE', len(observations), flush=True)


if __name__ == '__main__':
    main()
