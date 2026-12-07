"""Synthetic GPU forward, backward, shared optimizer and checkpoint smoke."""
import torch
from torch.nn import functional as F

from ..audio_reward.train import environment
from ..datasets import sha_file, write_json
from .model import Reward, objective
from .train import code_identity, load_checkpoint, settings


def run(device, output):
    settings(device)
    torch.manual_seed(11)
    audio = {"audio_spectrum": (2, 32, 125), "audio_stats": (2, 18),
             "haptic_spectrum": (2, 3, 33, 125), "haptic_stats": (2, 3, 18)}
    wave = {key: torch.randn(shape, device=device) for key, shape in audio.items()}
    text = {**wave, "text": torch.randn((2, 20), device=device)}
    shapes = {key: list(shape[1:]) for key, shape in audio.items()}
    spec = {"audio": True, "text": True, "haptic": True, "loss": "joint", "lambda": 0.3, "shared": True}
    model = Reward(spec, [20, 18], shapes).to(device)
    assert model.audio.haptic is model.text.haptic
    param = next(model.text.haptic.parameters())
    opt = torch.optim.AdamW(model.parameters())
    assert sum(p is param for group in opt.param_groups for p in group["params"]) == 1
    outcomes = {}
    for task in ("audio", "text"):
        opt.zero_grad()
        before = param.detach().clone()
        if task == "audio":
            loss = F.huber_loss(model.audio(wave, 3).sigmoid(), torch.full((2, 3), 0.3, device=device), delta=0.1)
        else:
            labels = torch.tensor([[1., 0., -1.], [1., 1., -1.]], device=device)
            pairs = torch.tensor([[[0, 1]], [[-1, -1]]], device=device)
            loss = objective(model.text(text, 3), labels, pairs, spec)[0]
        loss.backward()
        gradient = float(param.grad.norm())
        opt.step()
        after = float((before - param.detach()).norm())
        assert gradient > 0 and after > 0
        outcomes[task] = {"gradient_norm": gradient, "weight_change_norm": after}
    output.mkdir(parents=True)
    state = output / "smoke.pt"
    model.eval()
    torch.save({"weights": model.state_dict(), "code": code_identity(), "version": "text-reward-v2",
                "spec": spec, "text_shapes": [20, 18], "audio_shapes": shapes}, state)
    restored, _ = load_checkpoint(state, sha_file(state), device)
    with torch.inference_mode():
        assert torch.equal(model.text(text, 3), restored.text(text, 3))
    write_json(output / "smoke.json", {"environment": environment(device), "checkpoint_sha256": sha_file(state),
        "shared_identity": True, "optimizer_single_copy": True, "reload_exact": True, "tasks": outcomes})
