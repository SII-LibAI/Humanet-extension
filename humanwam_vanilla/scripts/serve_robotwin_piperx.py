#!/usr/bin/env python3
"""Serve the existing RoboTwin EEF16 policy over WebSocket MessagePack."""

import argparse
import logging
from pathlib import Path
import threading
import time

import msgpack
import numpy as np


LOG = logging.getLogger(__name__)
CAMERAS = ("head_camera", "left_camera", "right_camera")
CONTRACT = {
    "protocol": "humanwam.robotwin.eef16.v1",
    "cameras": list(CAMERAS),
    "state_dim": 16,
    "action_shape": [32, 16],
    "action_mode": "absolute",
    "frame": "robotwin_world",
    "position_unit": "m",
    "quaternion_order": "wxyz",
}
MAX_MESSAGE = 16 * 1024 * 1024
DEFAULT_CAM2WORLD = [[1, 0, 0, -0.032], [0, 0.8, -0.6, -0.45],
                     [0, 0.6, 0.8, 1.35], [0, 0, 0, 1]]



def check_eef(array, shape):
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Expected finite EEF data with shape {shape}")
    if np.any((array[..., [7, 15]] < 0) | (array[..., [7, 15]] > 1)):
        raise ValueError("EEF gripper values must be in [0, 1]")
    for columns in (slice(3, 7), slice(11, 15)):
        if np.any(np.linalg.norm(array[..., columns].astype(np.float64), axis=-1) <= 1e-6):
            raise ValueError("EEF contains a degenerate quaternion")


def decode_observation(request):
    images = request["images"]
    if not isinstance(images, dict) or set(images) != set(CAMERAS):
        raise ValueError("Expected the head, left wrist and right wrist cameras")
    cameras = {}
    for name in CAMERAS:
        frame = images[name]
        shape, pixels = frame["shape"], frame["rgb"]
        if (not isinstance(shape, list) or len(shape) != 3 or shape[-1] != 3
                or any(type(size) is not int or not 1 <= size <= 2048 for size in shape)
                or not isinstance(pixels, bytes) or len(pixels) != int(np.prod(shape))):
            raise ValueError(f"Malformed RGB image: {name}")
        cameras[name] = np.frombuffer(pixels, dtype=np.uint8).reshape(shape).copy()
    state = np.asarray(request["state"], dtype=np.float32)
    instruction = request["instruction"]
    if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 4096:
        raise ValueError("Expected a nonempty task instruction of at most 4096 characters")
    check_eef(state, (16,))
    return cameras, state, instruction


class EchoPolicy:
    """Return the current state for offline transport checks."""

    def reset(self):
        self.chunk_index = 0

    def predict(self, cameras, state, instruction):
        self.chunk_index += 1
        return np.repeat(state[None, :], 32, axis=0)


class Service:
    def __init__(self, policy, metadata, idle_timeout):
        self.policy = policy
        self.metadata = {"type": "hello", **CONTRACT, **metadata}
        self.idle_timeout = idle_timeout
        self.session = threading.Lock()

    def serve(self, connection):
        if not self.session.acquire(blocking=False):
            connection.close(1013, "Policy is serving another client")
            return
        try:
            self.serve_session(connection)
        finally:
            self.session.release()

    def serve_session(self, connection):
        from websockets.exceptions import ConnectionClosed

        connection.send(msgpack.packb(self.metadata, use_bin_type=True))
        episode = None
        previous_request = 0
        while True:
            request = {}
            try:
                message = connection.recv(timeout=self.idle_timeout)
                if not isinstance(message, bytes):
                    raise ValueError("Expected a binary MessagePack request")
                decoded = msgpack.unpackb(message, raw=False)
                if not isinstance(decoded, dict):
                    raise ValueError("Expected a request map")
                request = decoded
                received_episode = request.get("episode_id")
                request_id = request.get("request_id")
                if (not isinstance(received_episode, str) or not 1 <= len(received_episode) <= 64
                        or type(request_id) is not int or request_id <= previous_request):
                    raise ValueError("Invalid episode ID or non-increasing request ID")
                response = {"episode_id": received_episode, "request_id": request_id}
                if request.get("type") == "reset":
                    self.policy.reset()
                    episode = received_episode
                    response["type"] = "reset"
                elif request.get("type") == "infer" and received_episode == episode:
                    cameras, state, instruction = decode_observation(request)
                    start = time.monotonic()
                    actions = np.asarray(self.policy.predict(cameras, state, instruction), dtype=np.float32)
                    check_eef(actions, (32, 16))
                    response.update(type="actions", actions=actions.tolist(),
                                    chunk_index=self.policy.chunk_index,
                                    infer_ms=(time.monotonic() - start) * 1000)
                else:
                    raise ValueError("Reset the current episode before inference")
                previous_request = request_id
                connection.send(msgpack.packb(response, use_bin_type=True))
            except (ConnectionClosed, TimeoutError):
                return
            except Exception as exc:
                LOG.exception("Policy request failed")
                try:
                    connection.send(msgpack.packb({"type": "error", "episode_id": request.get("episode_id"),
                                                   "request_id": request.get("request_id"),
                                                   "error": type(exc).__name__}, use_bin_type=True))
                    connection.close(1011, "Policy request failed. See server logs.")
                except ConnectionClosed:
                    pass
                return


def load_policy(args):
    if args.mock:
        return EchoPolicy(), {"mock": True, "cam2world": DEFAULT_CAM2WORLD}

    from humanwam.config import load_config
    from humanwam.robotwin_policy import RoboTwinPolicy

    cfg = load_config(args.config)
    if args.parallel_denoising is not None:
        cfg.model.parallel_denoising = args.parallel_denoising
    policy = RoboTwinPolicy(cfg, args.checkpoint, args.stats, device=args.device,
                            seed=args.seed, steps=args.steps)
    transforms = policy.processor.action_state_transforms or []
    camera_transforms = [transform for transform in transforms
                         if type(transform).__name__ == "DualArmWorldToCameraTransform"]
    if len(camera_transforms) != 1 or int(camera_transforms[0].num_arms) != 2:
        raise ValueError("Deployment requires the RoboTwin dual-arm world-to-camera processor")
    transform = camera_transforms[0]
    if any("default" not in transform.category_keys.get(kind, []) for kind in ("state", "action")):
        raise ValueError("Expected camera-frame preprocessing for both EEF state and action")
    return policy, {"mock": False, "cam2world": transform.cam2world.tolist(),
                    "steps": args.steps, "seed": args.seed,
                    "parallel_denoising": bool(cfg.model.get("parallel_denoising", False))}


def main():
    from websockets.sync.server import serve

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9115)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--idle-timeout", type=float, default=300)
    parser.add_argument("--parallel-denoising", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mock", action="store_true", help="Echo EEF observations for transport checks")
    args = parser.parse_args()
    if not args.mock and any(path is None or not path.is_file()
                             for path in (args.config, args.checkpoint, args.stats)):
        parser.error("--config, --checkpoint and --stats must point to files from the same run")
    if args.steps < 1 or args.seed < 0 or not np.isfinite(args.idle_timeout) or args.idle_timeout <= 0:
        parser.error("Invalid steps, seed or idle timeout")

    logging.basicConfig(level=logging.INFO)
    policy, metadata = load_policy(args)
    service = Service(policy, metadata, args.idle_timeout)
    with serve(service.serve, args.host, args.port, compression=None, max_size=MAX_MESSAGE) as server:
        LOG.info("RoboTwin EEF16 service listening on %s:%s (mock=%s)", args.host, args.port, args.mock)
        server.serve_forever()


if __name__ == "__main__":
    main()
