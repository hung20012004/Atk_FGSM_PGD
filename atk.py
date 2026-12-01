"""
Cau hinh truc tiep tai day va chay: python atk.py
Ho tro chay 1 hoac nhieu model x nhieu thuat toan tan cong tren nhieu anh cung luc.
"""

import csv
import json
from pathlib import Path
from atk_core import collect_images, evaluate_attack

# ==============================================================================
# CAU HINH THAM SO TAN CONG (CHINH SUA TAI DAY)
# ==============================================================================
CONFIG = {
    # Chon 1 hoac nhieu model: "yolov5", "yolocca", "yolov8", "yolo26"
    "models": ["yolov5", "yolocca", "yolov8", "yolo26"],

    # Duong dan weights tuy chinh (de None se tu dung weights mac dinh trong weights/)
    "weights": {
        # Model fine-tune tren TT100K (45 lop bien bao giao thong)
        "yolov5": "weights/finetuned/yolov5_best.pt",   # yolov5x, train imgsz=1280
        "yolocca": "weights/finetuned/yoloCCA.pt",      # kien truc YOLOv7 (IDetect)
        "yolov8": "weights/finetuned/yolov8_best.pt",   # train imgsz=2048
        "yolo26": "weights/finetuned/yolo26.pt",        # yolo26l, train imgsz=2048
        # Weights COCO goc: weights/yolov5s.pt, yolov7.pt, yolov8n.pt, yolo26n.pt
    },

    # Chon 1 hoac nhieu thuat toan:
    # "fgsm", "pgd", "cw", "fsa_ifgsm", "fsa_pgd", "fsa_mifgsm", "fsa_difgsm", "fsa_tifgsm", "osfd"
    "attacks": ["fgsm", "pgd", "cw", "fsa_ifgsm", "osfd"],

    # Duong dan 1 anh hoac thu muc chua nhieu anh
    # 92 anh TT100K val (anh goc .jpg, cung ten voi bo anh trong repo adversarial-attack-yolov8)
    "source": "data/tt100k/images",

    # Thu muc nhan YOLO (.txt) neu co; de None se tu tim ../labels hoac dung clean baseline
    "labels": "data/tt100k/labels",

    # Kich thuoc batch va anh dau vao (model train o 1280/2048, bien bao rat nho)
    "batch_size": 1,
    "imgsz": 1280,

    # Tham so nhieu doi khang (thang [0, 1])
    "eps": 8 / 255,       # ~0.03137
    "alpha": 2 / 255,     # ~0.00784
    "steps": 2000,

    # Tang toc (khong doi cong thuc cap nhat cua thuat toan)
    "early_stop": False,  # False = dung thuat toan goc. True: dung khi mAP = 0 (lam doi SSIM/LPIPS va anh CW tra ve)
    "check_every": 20,    # Kiem tra moi N vong lap (moi lan kiem tra ton them 1 forward)
    "amp": False,         # True = tinh FP16 (nhanh hon tren GPU, sai so so hoc nho)

    # Tham so rieng cho OSFD & C&W
    "k": 3.0,             # OSFD feature scale k
    "c": 1.0,             # C&W trade-off c
    "kappa": 0.0,         # C&W confidence kappa
    "lr": 0.01,           # C&W Adam learning rate

    # Nguong danh gia detection & LPIPS
    "conf": 0.25,
    "iou": 0.45,
    "lpips_net": "alex",  # "alex" | "vgg" | "squeeze"
    "device": "cuda",     # Bat buoc GPU; None = tu chon CUDA neu co, hoac "cpu"

    # Dai tham so chung nhu trong Excel: moi gia tri la 1 cau hinh chay. CW quet theo c (khong co eps).
    "sweep": {
        "fgsm": ("eps", [0.18, 0.16, 0.14, 0.1, 0.08, 0.05, 0.008, 0.005]),
        "pgd": ("eps", [0.18, 0.16, 0.14, 0.1, 0.08, 0.05, 0.008, 0.005]),
        "cw": ("c", [0.5, 1, 5, 10, 20, 50]),
        "fsa_ifgsm": ("eps", [0.18, 0.14, 0.1, 0.05, 0.008, 0.005]),
        "osfd": ("eps", [0.18, 0.14, 0.1, 0.05, 0.008, 0.005]),
    },

    # Luu ket qua
    "output": "outputs",
    "save_adv": False,    # True = luu *_adv.png (136 cau hinh x 92 anh 1280: rat nang)
    "save_vis": False,    # True = luu *_vis.png
}


def main():
    models = CONFIG["models"]
    if isinstance(models, str):
        models = [models]
    attacks = CONFIG["attacks"]
    if isinstance(attacks, str):
        attacks = [attacks]

    weights_map = CONFIG.get("weights") or {}
    out_dir = Path(CONFIG.get("output", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sweep.json"
    csv_path = out_dir / "sweep.csv"
    # Doc lai ket qua cu de chay tiep: bo qua cau hinh da xong (cung steps/alpha/imgsz/so anh).
    results = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else []
    n_images = len(collect_images(CONFIG["source"]))

    def run_key(r):
        return tuple(r[k] for k in ("model", "attack", "param", "value", "steps", "alpha", "imgsz", "num_images"))

    done = {run_key(r) for r in results}

    for model_name in models:
        for attack_name in attacks:
            param, values = CONFIG["sweep"][attack_name]
            for value in values:
                cfg = {**CONFIG, param: value}
                tag = {"model": model_name, "attack": attack_name, "param": param, "value": value,
                       "steps": cfg["steps"], "alpha": cfg["alpha"], "imgsz": cfg["imgsz"], "num_images": n_images}
                if run_key(tag) in done:
                    print(f"[SKIP] {model_name} {attack_name} {param}={value}: da co ket qua")
                    continue
                res = evaluate_attack(
                    model_name=model_name,
                    attack_name=attack_name,
                    source=CONFIG["source"],
                    weights=weights_map.get(model_name),
                    labels_dir=CONFIG.get("labels"),
                    output_dir=str(out_dir / "sweep" / f"{param}_{value}"),
                    batch_size=CONFIG.get("batch_size", 4),
                    imgsz=CONFIG.get("imgsz", 640),
                    eps=cfg.get("eps", 8 / 255),
                    alpha=cfg.get("alpha", 2 / 255),
                    steps=cfg.get("steps", 2000),
                    k=cfg.get("k", 3.0),
                    c=cfg.get("c", 1.0),
                    kappa=cfg.get("kappa", 0.0),
                    lr=cfg.get("lr", 0.01),
                    conf=CONFIG.get("conf", 0.25),
                    iou=CONFIG.get("iou", 0.45),
                    lpips_net=CONFIG.get("lpips_net", "alex"),
                    device=CONFIG.get("device"),
                    save_adv=CONFIG.get("save_adv", True),
                    save_vis=CONFIG.get("save_vis", False),
                    early_stop=CONFIG.get("early_stop", True),
                    check_every=CONFIG.get("check_every", 20),
                    amp=CONFIG.get("amp", False),
                    verbose=True,
                )
                results.append({**tag, **res})
                json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
                with csv_path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
                    writer.writeheader()
                    writer.writerows(results)

    print("\n" + "=" * 100)
    print(
        f"{'Model':<10} {'Attack':<12} {'Param':>10} {'ASR(%)':>8} {'Success':>9} {'LPIPS':>8} {'SSIM':>8} "
        f"{'c_mAP95':>8} {'a_mAP95':>8} {'d_mAP95':>8} {'iters':>7} {'min':>6}"
    )
    print("-" * 100)
    for r in results:
        succ = f"{r['num_success']}/{r['num_images']}"
        print(
            f"{r['model']:<10} {r['attack']:<12} {r['param'] + '=' + str(r['value']):>10} {r['asr_pct']:>8.2f} {succ:>9} "
            f"{r['lpips']:>8.4f} {r['ssim']:>8.4f} "
            f"{r['clean_mAP50_95']:>8.4f} {r['adv_mAP50_95']:>8.4f} {r['delta_mAP50_95']:>+8.4f} "
            f"{r['mean_iters']:>7.1f} {r['time_min']:>6.1f}"
        )
    print("=" * 100)
    print(f"[INFO] Saved report to {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
