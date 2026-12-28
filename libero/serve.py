"""Inference server: all networks behind one socket. Every simulation worker (exam.py) opens a connection and sends
requests; requests pending at the same time are processed as one batch.

usage: DINOV3=FOLDER_OF_THE_IMAGE_ENCODER python serve.py SOCKET --models FOLDER

A request is a dict. kind: act (default) = the next forty commands of the Actor, from both images, the joint positions,
and the motion since the last request; find = the target object in the wrist image; place = the offset of the grasped
object from its goal position; forecast = the joint positions after given commands; which = the task matching an
instruction and the first images. The observation history of a worker is stored here as long as its connection is open.
"""
import argparse
import os
import queue
import sys
import threading
import time
from multiprocessing.connection import Client, Listener
from pathlib import Path

import numpy as np
import torch

from fcpg_libero import finder, model, place, vision, words

BF16 = dict(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False)


def in_parts(work, asks, most=10**9):
    """work(requests), in halves if there are too many of them or if the GPU memory is exhausted"""
    if len(asks) <= most:
        try:
            return list(work(asks))
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(asks) == 1:
                time.sleep(2)
                return list(work(asks))
    k = len(asks) // 2
    return in_parts(work, asks[:k], most) + in_parts(work, asks[k:], most)


class Networks:
    def __init__(self, folder, device="cuda"):
        def read(name, build):
            blob = torch.load(Path(folder) / name, map_location="cpu", weights_only=True)
            net = build(blob["settings"])
            net.load_state_dict(blob["model"])
            print(time.strftime("%T"), name, sum(p.numel() for p in net.parameters()), "numbers", flush=True)
            return net.to(device).eval().requires_grad_(False)
        self.device, self.arms = device, {}
        self.policy = read("actor.pt", lambda s: model.Policy(**s))
        self.lewm = read("lewm.pt", lambda s: model.LeWM(**s))
        self.finder = read("finder.pt", lambda s: finder.ObjectFinder(**s))
        self.placing = read("place.pt", lambda s: place.PlaceVotes(**s))
        self.in_view = read("in_view.pt", lambda s: words.InView(**s))
        self.words = model.Words(self.policy.settings["words"])
        self.encoder = vision.Encoder(device)

    def patches(self, pictures):
        """uint8 [N, 240, 320, 3] -> [N, 300, 1024], quantized as in the training data"""
        return vision.unpack(*vision.pack(torch.stack(in_parts(lambda p: self.encoder(np.stack(p)), list(pictures)))))

    def past(self, arms, n):
        """the last n completed action segments of these arms"""
        def stack(name, k, *rest):
            if not k:
                return torch.zeros(len(arms), 0, *rest, device=self.device)
            return torch.stack([torch.stack(self.arms[a][name][-k:]) for a in arms]).to(self.device)
        return model.Past(stack("pictures", n + 1), stack("q", n + 1), stack("commands", n, 5, 8),
            stack("paths", n, 6, 8), self.words([self.arms[a]["task"] for a in arms], self.device))

    @torch.no_grad()
    def act(self, asks):
        both = self.patches(np.concatenate([a["pictures"] for _, a in asks])).unflatten(0, (len(asks), 2))
        for (arm, a), p in zip(asks, both):
            if a["first"]:
                self.arms[arm] = dict(pictures=[], q=[], commands=[], paths=[])
            mine = self.arms[arm]
            mine["task"] = a["task"]
            new = dict(pictures=p, q=a["q"], **({} if a["first"] else dict(commands=a["commands"], paths=a["path"])))
            for name, x in new.items():
                keep = model.FRAMES + 1 if name in ("pictures", "q") else model.BLOCKS
                mine[name] = [*mine[name], x if torch.is_tensor(x)
                    else torch.as_tensor(np.asarray(x, np.float32))][-keep:]
        out = {}
        for n in range(model.BLOCKS + 1):
            arms = [arm for arm, _ in asks if len(self.arms[arm]["commands"]) == n]

            def commands(some, n=n):
                with torch.autocast(**BF16):
                    return self.policy(self.past(some, n)).float().cpu().numpy()
            if arms:
                out.update(zip(arms, in_parts(commands, arms)))
        return [out[arm] for arm, _ in asks]

    @torch.no_grad()
    def forecast(self, asks):
        """The arms may differ in the number of completed action segments and of candidate plans."""
        out = {}
        for n in {len(self.arms[arm]["commands"]) for arm, _ in asks}:
            mine = [(arm, a["commands"]) for arm, a in asks if len(self.arms[arm]["commands"]) == n]
            past = self.past([arm for arm, _ in mine], n)
            many = torch.tensor([len(c) for _, c in mine], device=self.device)
            past = model.Past(*(x.repeat_interleave(many, 0) for x in (past.pictures, past.q, past.commands,
                past.paths, past.words)))
            with torch.autocast(**BF16):
                paths = self.lewm(past, torch.as_tensor(np.concatenate([c for _, c in mine]),
                    dtype=torch.float32, device=self.device))[0].float().cpu().numpy()
            out.update(zip([arm for arm, _ in mine], np.split(paths, np.cumsum([len(c) for _, c in mine])[:-1])))
        return [out[arm] for arm, _ in asks]

    def wrist(self, asks):
        """the newest wrist images of these arms and their task indices"""
        pictures = torch.stack([self.arms[arm]["pictures"][-1][0] for arm, _ in asks])
        return pictures, torch.tensor([a["task"] for _, a in asks], device=self.device)

    @torch.no_grad()
    def find(self, asks):
        logits, offset, depth = self.finder(*self.wrist(asks))
        share, offset, depth = torch.sigmoid(logits).cpu().numpy(), offset.cpu().numpy(), depth.cpu().numpy()
        seen = zip(share, offset, depth)
        return [finder.decode(*one, a["channels"], a["jaw"]) for one, (_, a) in zip(seen, asks)]

    @torch.no_grad()
    def place(self, asks):
        """-> [object grasped, offset to the right, up, above (m), expected error (m)]"""
        y = self.placing(*self.wrist(asks))
        return list(torch.cat((torch.sigmoid(y[:, :1]), y[:, 1:4] / 10, y[:, 4:].exp() / 10), 1).cpu().numpy())

    @torch.no_grad()
    def which(self, asks):
        """-> the task with the largest product (score of the instruction) x (score of the images)"""
        both = self.patches(np.concatenate([a["pictures"] for _, a in asks])).unflatten(0, (len(asks), 2))
        seen = np.maximum(words.shares(self.in_view(both)).cpu().numpy(), words.LEAST)
        said = np.array([a["words"] for _, a in asks], np.float64) + 1e-6
        return [int(i) for i in (said * seen).argmax(1)]


def open_door(path):
    """The file of a socket remains when a server is stopped. A stale file, at which no server answers, is removed."""
    if os.path.exists(path):
        try:
            Client(path, family="AF_UNIX").close()
        except ConnectionRefusedError:
            os.unlink(path)
        else:
            sys.exit(f"another server answers at {path}")
    return Listener(path, family="AF_UNIX", backlog=256)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("socket")
    ap.add_argument("--models", required=True)
    ap.add_argument("--max-batch", "--most", dest="most", type=int, default=32, help="maximum batch size")
    args = ap.parse_args()
    networks = Networks(args.models)
    waiting = queue.Queue()
    door = open_door(args.socket)

    def listen(line, arm):
        try:
            while True:
                waiting.put((line, arm, line.recv()))
        except (EOFError, OSError):
            waiting.put((None, arm, dict(kind="gone")))

    def welcome():
        arm = 0
        while True:
            line, arm = door.accept(), arm + 1
            threading.Thread(target=listen, args=(line, arm), daemon=True).start()
    threading.Thread(target=welcome, daemon=True).start()
    print("ready", flush=True)
    while True:
        asks = [waiting.get()]
        while len(asks) < args.most:
            try:
                asks.append(waiting.get(timeout=0.002))
            except queue.Empty:
                break
        for kind, most in (("act", 10**9), ("which", 10**9), ("find", 10**9), ("place", 10**9), ("forecast", 12)):
            mine = [(line, arm, a) for line, arm, a in asks if a.get("kind", "act") == kind]
            answers = in_parts(getattr(networks, kind), [(arm, a) for _, arm, a in mine], most) if mine else []
            for (line, _, _), answer in zip(mine, answers):
                try:
                    line.send(answer)
                except OSError:
                    pass
        for _, arm, a in asks:
            if a.get("kind") == "gone":
                networks.arms.pop(arm, None)


if __name__ == "__main__":
    main()
