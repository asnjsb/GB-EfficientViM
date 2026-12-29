import torch, torchvision as tv, torch.nn.functional as F
import argparse, os, math, time, csv
from pathlib import Path
from third_party.efficientvim.models import EfficientViM_M1
from gb.contrast import batches, objective
from gb.prototypes import build, prototype_loss
from gb.data import split, data_dir


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument(
        "--mode",
        choices=["ce", "ball", "single", "proto", "dual", "combo"],
        default="ball",
    )
    ap.add_argument("--weights")
    args = ap.parse_args()
    device = "cpu" if args.pilot else "cuda"
    if not args.pilot and not torch.cuda.is_available():
        raise SystemExit("GPU required")
    torch.manual_seed(42)
    name = args.mode
    root = (
        Path("outputs")
        / ("pilot" if args.pilot else ("pretrained" if args.weights else "m1"))
        / name
    )
    root.mkdir(parents=True, exist_ok=True)
    data = tv.datasets.CIFAR100(data_dir, train=True)
    x = torch.from_numpy(data.data).to(device)
    y = torch.tensor(data.targets, device=device)
    ids = split(device)
    assert (
        ids.unique().numel() == 50000
        and (y[ids] == torch.arange(100, device=device)[:, None]).all()
    )
    tr = ids[:, :450]
    va = ids[:, 450:].flatten()
    if args.pilot:
        va = ids[:, 450]
    model = EfficientViM_M1(num_classes=100)
    if args.weights:
        raw = torch.load(args.weights, map_location="cpu", weights_only=True)
        raw = raw.get("model", raw)
        missing, unexpected = model.load_state_dict(
            {k: v for k, v in raw.items() if not k.startswith("heads")}, strict=False
        )
        assert not unexpected and all(k.startswith("heads") for k in missing)
    model.to(device)
    features = []
    model.heads[3].register_forward_pre_hook(lambda m, a: features.append(a[0]))

    def images(ii, aug):
        u = x[ii].permute(0, 3, 1, 2).float() / 255
        if aug:
            u = F.pad(u, (4,) * 4, mode="reflect").permute(0, 2, 3, 1)
            r = torch.arange(32, device=device)
            i = torch.arange(len(ii), device=device)[:, None, None]
            a, b = torch.randint(9, (2, len(ii), 1, 1), device=device)
            q = torch.where(torch.rand(len(ii), 1, 1, device=device) < 0.5, r, 31 - r)
            u = u[i, r[:, None] + a, q + b].permute(0, 3, 1, 2)
        u = (
            u - u.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        ) / u.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        return F.interpolate(u, 224, mode="bilinear", align_corners=False)

    epochs = 2 if args.pilot else 50
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0003 if args.weights else 0.001, weight_decay=0.05
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=not args.pilot)
    ck = root / "last.pt"
    dual = name in ("dual", "combo", "ce", "ball")
    use_proto = name in ("proto", "combo")
    store = torch.zeros(len(y), 320, device=device)
    start, best = 0, -1
    if ck.exists():
        s = torch.load(ck, map_location="cpu")
        for obj, key in [
            (model, "model"),
            (opt, "opt"),
            (sched, "sched"),
            (scaler, "amp"),
        ]:
            obj.load_state_dict(s[key])
        start, best = s["epoch"], s["best"]
        store.copy_(s["store"])
        torch.set_rng_state(s["cpu"])
        if device == "cuda":
            torch.cuda.set_rng_state(s["gpu"])
        print("resume", start)
    print(device, name, "epochs", epochs, "weights", args.weights)
    for ep in range(start, epochs):
        t = time.time()
        model.train()
        bank = (
            build(store[tr.flatten()].reshape(100, 450, 320), "ball")
            if use_proto and ep >= 3
            else None
        )
        print("prototypes", len(bank[0]) if bank else 0)
        batches_epoch = batches(tr)
        if args.pilot:
            batches_epoch = batches_epoch[:2]
        for j, ii in enumerate(batches_epoch):
            opt.zero_grad(set_to_none=True)
            v = y[ii].repeat(2 if dual else 1)
            with torch.cuda.amp.autocast(enabled=not args.pilot):
                logits = model(
                    torch.cat([images(ii, True), images(ii, True)])
                    if dual
                    else images(ii, True)
                )
                ce = F.cross_entropy(
                    logits, v, label_smoothing=0.0 if name in ("ce", "ball") else 0.1
                )
            z = F.normalize(features.pop().float(), dim=1)
            aux, n = objective(
                z, v, "ball" if name in ("ball", "dual", "combo") else "ce"
            )
            if use_proto:
                store[ii] = F.normalize(z.detach().reshape(-1, 100, 320).mean(0), dim=1)
                if bank is not None:
                    aux = aux + prototype_loss(z, v, bank, "ball")
            loss = ce + 0.2 * aux
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if j % 100 == 0:
                print(
                    "step",
                    ep + 1,
                    j,
                    ce.item(),
                    aux.item(),
                    n.item(),
                    round(time.time() - t, 2),
                )
        sched.step()
        model.eval()
        with torch.no_grad():
            out = []
            for ii in va.split(32):
                out.append(model(images(ii, False)))
                features.clear()
            out = torch.cat(out)
            assert torch.isfinite(out).all()
            acc = (out.argmax(1) == y[va]).float().mean().item()
            top5 = (out.topk(5).indices == y[va, None]).any(1).float().mean().item()
        if acc > best:
            best = acc
            torch.save(model.state_dict(), root / "best.pt")
        torch.save(
            dict(
                store=store,
                epoch=ep + 1,
                best=best,
                model=model.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                amp=scaler.state_dict(),
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state() if device == "cuda" else None,
            ),
            root / "tmp.pt",
        )
        os.replace(root / "tmp.pt", ck)
        line = [ep + 1, acc, top5, round(time.time() - t, 2)]
        print("val", line)
        with (root / "metrics.csv").open("a") as f:
            csv.writer(f).writerow(line)


if __name__ == "__main__":
    run()
