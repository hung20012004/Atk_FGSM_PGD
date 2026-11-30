import random
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torchvision.transforms.functional import rotate as tv_rotate

from .metrics import image_map50_95
from .models import UnifiedYOLO, REPOS_DIR

SUPPORTED_ATTACKS = (
    "fgsm",
    "pgd",
    "cw",
    "fsa_ifgsm",
    "fsa_pgd",
    "fsa_mifgsm",
    "fsa_difgsm",
    "fsa_tifgsm",
    "osfd",
)


# Number of model forward calls per attack iteration (FSA runs spatial + DCT branch each step).
_CALLS_PER_STEP = {"fsa_ifgsm": 2, "fsa_pgd": 2, "fsa_mifgsm": 2, "fsa_difgsm": 2, "fsa_tifgsm": 2}
# DI/TI feed a randomly transformed copy to the model; only check on steps where the
# untransformed (leaf) adversarial image is passed through.
_REQUIRE_LEAF = {"fsa_difgsm", "fsa_tifgsm"}


class StopAttack(Exception):
    """Raised from inside the model forward to end an attack loop early."""


class EarlyStopper:
    """
    Per-image early stopping: every `check_every` iterations, run detection on the current
    adversarial image; once an image's mAP@0.5:0.95 (conf-filtered) is 0, freeze a snapshot of
    it. When every image that has GT boxes is frozen, abort the attack loop.
    The attack's update rule is untouched -- we only observe the iterate and stop.
    """

    def __init__(self, gts: List[torch.Tensor], conf: float, iou: float, check_every: int,
                 total_steps: int, calls_per_step: int = 1, require_leaf: bool = False) -> None:
        self.gts = gts
        self.conf = conf
        self.iou = iou
        self.check_every = max(1, int(check_every))
        self.total_steps = total_steps
        self.calls_per_step = calls_per_step
        self.require_leaf = require_leaf
        self.eligible = [len(g) > 0 for g in gts]
        self.done = [False] * len(gts)
        self.snapshots: List[Optional[torch.Tensor]] = [None] * len(gts)
        self.iters: List[Optional[int]] = [None] * len(gts)
        self.calls = 0
        self.next_check = self.check_every
        self.last_x: Optional[torch.Tensor] = None

    def on_forward(self, model: UnifiedYOLO, x: torch.Tensor) -> None:
        idx = self.calls
        self.calls += 1
        if idx % self.calls_per_step == 0:
            self.on_step(model, x, idx // self.calls_per_step)

    def on_step(self, model: UnifiedYOLO, x: torch.Tensor, step: int) -> None:
        """`step` = number of updates already applied to x."""
        if step < self.next_check:
            return
        if self.require_leaf and not x.is_leaf:
            return  # transformed input this step; try again next step
        self.next_check = step + self.check_every
        dets = model.predict_boxes(x.detach(), conf_thres=self.conf, iou_thres=self.iou)
        for i, d in enumerate(dets):
            if self.eligible[i] and not self.done[i] and image_map50_95(d.cpu(), self.gts[i]) == 0.0:
                self.done[i] = True
                self.snapshots[i] = x[i : i + 1].detach().clone()
                self.iters[i] = step
        if any(self.eligible) and all(dn for dn, el in zip(self.done, self.eligible) if el):
            self.last_x = x.detach().clone()
            raise StopAttack

    def finalize(self, adv: torch.Tensor) -> torch.Tensor:
        out = adv.detach().clone()
        for i, snap in enumerate(self.snapshots):
            if snap is not None:
                out[i : i + 1] = snap
        return out

    def iterations(self) -> List[int]:
        return [it if it is not None else self.total_steps for it in self.iters]


def _true_labels(model: UnifiedYOLO, images: torch.Tensor, gts: Optional[List[torch.Tensor]]) -> torch.Tensor:
    """
    One ground-truth class per image (the attacks take labels of shape (N,)). With several GT
    classes, use the one the model scores highest. Never background: untargeted attacks move the
    model away from the label. Images without GT fall back to the top-scoring object class.
    """
    with torch.no_grad():
        scores = model(images)[:, :-1]
    if gts is not None:
        for i, g in enumerate(gts):
            if len(g) > 0:
                mask = torch.ones_like(scores[i], dtype=torch.bool)
                mask[g[:, 4].long().to(scores.device)] = False
                scores[i] = scores[i].masked_fill(mask, float("-inf"))
    return scores.argmax(dim=-1)


def _run_torchattacks(
    model: UnifiedYOLO,
    images: torch.Tensor,
    labels: torch.Tensor,
    attack_name: str,
    eps: float,
    alpha: float,
    steps: int,
    c: float,
    kappa: float,
    lr: float,
) -> torch.Tensor:
    repo_path = str(REPOS_DIR / "adversarial-attacks-pytorch")
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)
    import torchattacks

    if attack_name == "fgsm":
        atk = torchattacks.FGSM(model, eps=eps)
    elif attack_name == "pgd":
        atk = torchattacks.PGD(model, eps=eps, alpha=alpha, steps=steps, random_start=True)
    elif attack_name == "cw":
        atk = torchattacks.CW(model, c=c, kappa=kappa, steps=steps, lr=lr)
    else:
        raise ValueError(f"Unknown torchattacks method: {attack_name}")

    return atk(images, labels)


def _run_fsa(
    model: UnifiedYOLO,
    images: torch.Tensor,
    labels: torch.Tensor,
    attack_name: str,
    eps: float,
    alpha: float,
    steps: int,
) -> torch.Tensor:
    repo_path = str(REPOS_DIR / "FSA")
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)
    model = torch.nn.Sequential(model, torch.nn.Softmax(dim=-1))  # as in FSA/main.py

    if attack_name == "fsa_ifgsm":
        from attacks.i_fgsm import DctIFGSM

        atk = DctIFGSM(model, eps=eps, alpha=alpha, steps=steps)
    elif attack_name == "fsa_pgd":
        from attacks.pgd import DctPGD

        atk = DctPGD(model, eps=eps, alpha=alpha, steps=steps, random_start=True)
    elif attack_name == "fsa_mifgsm":
        from attacks.mi_fgsm import DctMIFGSM

        atk = DctMIFGSM(model, eps=eps, alpha=alpha, steps=steps)
    elif attack_name == "fsa_difgsm":
        from attacks.di_fgsm import DctDIFGSM

        atk = DctDIFGSM(model, eps=eps, alpha=alpha, steps=steps)
    elif attack_name == "fsa_tifgsm":
        from attacks.ti_fgsm import DctTIFGSM

        atk = DctTIFGSM(model, eps=eps, alpha=alpha, steps=steps)
    else:
        raise ValueError(f"Unknown FSA method: {attack_name}")

    return atk(images, labels)


def _rrb_rotate(x: torch.Tensor, boxes: List[torch.Tensor], theta: float, l_s: int) -> torch.Tensor:
    """OSFD RRB part 1: rotate each image around a random GT-box centre (or the image centre)."""
    out = []
    for idx in range(x.shape[0]):
        h, w = x.shape[-2:]
        b = boxes[idx].to(x.device)
        centers = torch.cat([(b[:, :2] + b[:, 2:4]) / 2, b.new_tensor([[w // 2, h // 2]])], dim=0)
        if l_s > 0:
            centers = centers + torch.randint_like(centers, low=-l_s, high=l_s)
        cx, cy = centers[random.randrange(len(centers))].tolist()
        angle = random.random() * 2 * theta - theta
        out.append(tv_rotate(x[idx : idx + 1], angle, center=[int(cx), int(cy)]))
    return torch.cat(out, dim=0)


def _rrb_resize(x: torch.Tensor, boxes: List[torch.Tensor], rho: float, s_max: float) -> torch.Tensor:
    """OSFD RRB part 2: random resize + pad, scale bounded by a random GT box's relative size."""
    out = []
    for idx in range(x.shape[0]):
        xi, b = x[idx : idx + 1], boxes[idx]
        if len(b) == 0:  # no object to adapt to (the original assumes >= 1 box)
            out.append(xi)
            continue
        h, w = xi.shape[-2:]
        bx = b[random.randrange(len(b))].tolist()
        max_h = int(min(1 + rho * (bx[3] - bx[1]) / h, s_max) * h)
        max_w = int(min(1 + rho * (bx[2] - bx[0]) / w, s_max) * w)
        nh, nw = random.randint(h, max_h), random.randint(w, max_w)
        y = F.interpolate(xi, size=(nh, nw), mode="bilinear", align_corners=True)
        left, top = random.randint(0, max_w - nw), random.randint(0, max_h - nh)
        y = F.pad(y, (left, max_w - nw - left, top, max_h - nh - top), value=0.0)
        out.append(F.interpolate(y, size=(h, w), mode="bilinear", align_corners=True))
    return torch.cat(out, dim=0)


def _run_osfd(
    model: UnifiedYOLO,
    images: torch.Tensor,
    eps: float,
    alpha: float,
    steps: int,
    k: float,
    gts: Optional[List[torch.Tensor]] = None,
    stopper: Optional["EarlyStopper"] = None,
    momentum: float = 1.0,
    theta: float = 10.0,  # values the authors' code really runs: RRB.preprocess_data passes the
    l_s: int = 10,
    rho: float = 1.0,     # yaml theta=7 / rho=0.8 under wrong kwarg names, so defaults apply
    s_max: float = 1.1,
    sigma: float = 6.0 / 255,
) -> torch.Tensor:
    """
    OSFD (AAAI 2024) following repos/OSFD: backbone features, loss MSE(k * feat_clean, feat_adv),
    base attacks MI + RRB (config/attack_*.yaml). Pixel scale is [0, 1] instead of [0, 255].

    The original concatenates the two RRB views (rotated, rotated+resized) into one batch. Here
    they are back-propagated one after the other and summed: same gradient, half the memory.
    """
    n = images.shape[0]
    boxes = [g[:, :4] for g in gts] if gts is not None else [torch.zeros((0, 4))] * n
    feats_clean = [f.detach() for f in model.extract_backbone_features(images)]

    def view_grad(view: torch.Tensor, wrt: torch.Tensor) -> torch.Tensor:
        noisy = torch.clamp(view + torch.randn_like(view) * sigma, 0.0, 1.0)
        feats = model.extract_backbone_features(noisy)
        loss = sum(F.mse_loss(k * fc, fa) for fc, fa in zip(feats_clean, feats)) * n
        return torch.autograd.grad(loss, wrt)[0]

    noise = torch.randint_like(images, low=-2, high=3) / 255.0
    g_mom = torch.zeros_like(images)
    for step in range(steps):
        if stopper is not None:
            stopper.on_step(model, torch.clamp(images + noise, 0.0, 1.0), step)
        adv = (images + noise).detach().requires_grad_(True)
        rotated = _rrb_rotate(adv, boxes, theta, l_s)
        leaf = rotated.detach().requires_grad_(True)
        g = view_grad(leaf, leaf)
        g = g + view_grad(_rrb_resize(leaf, boxes, rho, s_max), leaf)
        grad = torch.autograd.grad(rotated, adv, grad_outputs=g)[0]

        g_mom = momentum * g_mom + grad / grad.abs().mean(dim=(1, 2, 3), keepdim=True).clamp(min=1e-12)
        noise = torch.clamp(noise + alpha * g_mom.sign(), -eps, eps).detach()

    noise = torch.clamp(noise, -eps, eps)
    return torch.clamp(images + noise, 0.0, 1.0).detach()


def run_attack(
    model: UnifiedYOLO,
    images: torch.Tensor,
    attack_name: str,
    eps: float = 8 / 255,
    alpha: float = 2 / 255,
    steps: int = 10,
    k: float = 3.0,
    c: float = 1.0,
    kappa: float = 0.0,
    lr: float = 0.01,
    labels: Optional[torch.Tensor] = None,
    gts: Optional[List[torch.Tensor]] = None,
    early_stop: bool = False,
    check_every: int = 20,
    conf: float = 0.25,
    iou: float = 0.45,
) -> Tuple[torch.Tensor, List[int]]:
    """
    Run the selected adversarial attack on a UnifiedYOLO model.
    Returns (adv_images, iterations_ran_per_image).
    If early_stop and gts are given, each image stops as soon as its mAP@0.5:0.95 reaches 0.
    """
    name = attack_name.lower()
    if name not in SUPPORTED_ATTACKS:
        raise ValueError(
            f"Unsupported attack '{attack_name}'. Choose from: {SUPPORTED_ATTACKS}"
        )

    images = images.to(model.device_obj)
    total_steps = 1 if name == "fgsm" else steps

    stopper = None
    if early_stop and gts is not None and name != "fgsm":
        stopper = EarlyStopper(
            gts, conf=conf, iou=iou, check_every=check_every, total_steps=total_steps,
            calls_per_step=_CALLS_PER_STEP.get(name, 1), require_leaf=name in _REQUIRE_LEAF,
        )

    if name != "osfd":
        if labels is None:
            labels = _true_labels(model, images, gts)
        else:
            labels = labels.to(model.device_obj)

    try:
        if name == "osfd":
            adv = _run_osfd(model, images, eps=eps, alpha=alpha, steps=steps, k=k, gts=gts, stopper=stopper)
        else:
            model.stopper = stopper  # hooked into UnifiedYOLO.forward
            if name in ("fgsm", "pgd", "cw"):
                adv = _run_torchattacks(
                    model, images, labels, name, eps=eps, alpha=alpha, steps=steps, c=c, kappa=kappa, lr=lr
                )
            else:
                adv = _run_fsa(model, images, labels, name, eps=eps, alpha=alpha, steps=steps)
    except StopAttack:
        adv = stopper.last_x
    finally:
        model.stopper = None

    if stopper is None:
        return adv.detach(), [total_steps] * images.shape[0]
    return stopper.finalize(adv), stopper.iterations()
