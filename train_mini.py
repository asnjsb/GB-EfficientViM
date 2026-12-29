from gb.data import split, data_dir
import csv, time, json, torch, math
import torch.nn.functional as F
from pathlib import Path
from gb import mini as old
from gb.contrast import batches, objective


def step(net, ii, kind):
    x1, y = old.batch(ii, True)
    x2, _ = old.batch(ii, True)
    v = y.repeat(2)
    with torch.autocast("cuda"):
        pred, z = net(torch.cat([x1, x2]))
        ce = F.cross_entropy(pred, v)
    aux, n = objective(z, v, kind)
    return ce, aux, n


if __name__ == "__main__":
    folder = Path("outputs/mini")
    folder.mkdir(parents=True, exist_ok=True)
    modes = ["ball", "ce", "supcon", "stop"]
    epochs = 20
    data = old.CIFAR100(data_dir, train=True, download=False)
    old.x = torch.from_numpy(data.data).cuda()
    old.y = torch.tensor(data.targets, device="cuda")
    ids = split("cuda")
    train, val = ids[:, :450], ids[:, 450:].flatten()
    assert (
        len(ids.unique()) == 50000
        and (old.y[ids] == torch.arange(100, device="cuda")[:, None]).all()
    )
    (folder / "config.json").write_text(
        json.dumps(
            dict(
                seed=42,
                epochs=epochs,
                order=modes,
                device=torch.cuda.get_device_name(),
                torch=torch.__version__,
                classes=10,
                per_class=10,
                views=2,
                aux=0.2,
                temperature=0.12,
            ),
            indent=2,
        )
    )
    net = old.Mini("base").cuda().to(memory_format=torch.channels_last)
    ii = batches(train)[0]
    for mode in modes:
        net.zero_grad(set_to_none=True)
        ce, aux, n = step(net, ii, mode)
        (ce + 0.2 * aux).backward()
        grad = net.stages[2].ff[2][0].weight.grad.norm().item()
        assert 0 < grad < float("inf")
        print("check", mode, ce.item(), aux.item(), n.item(), grad, flush=True)
    z = F.normalize(torch.randn(200, 128, device="cuda"), dim=1).requires_grad_()
    full, _ = objective(z, None, "ball")
    partial, _ = objective(z, None, "stop")
    torch.testing.assert_close(full, partial)
    diff = (
        (torch.autograd.grad(full, z)[0] - torch.autograd.grad(partial, z)[0])
        .norm()
        .item()
    )
    assert diff > 0
    print("gradient difference", diff, flush=True)
    del net, ce, aux
    for kind in modes:
        if (folder / (kind + ".done")).exists():
            continue
        torch.manual_seed(42)
        net = old.Mini("base").cuda().to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        scaler = torch.amp.GradScaler("cuda")
        best = -1
        torch.cuda.reset_peak_memory_stats()
        with (folder / (kind + ".csv")).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "epoch",
                    "ce",
                    "aux",
                    "balls_per_view",
                    "top1",
                    "top5",
                    "macro_f1",
                    "seconds",
                    "peak_MiB",
                ]
            )
            for ep in range(1, epochs + 1):
                start = time.time()
                net.train()
                sums = torch.zeros(3, device="cuda")
                for j, ii in enumerate(batches(train)):
                    opt.zero_grad(set_to_none=True)
                    ce, aux, n = step(net, ii, kind)
                    scaler.scale(ce + 0.2 * aux).backward()
                    scaler.step(opt)
                    scaler.update()
                    sums += torch.stack([ce.detach(), aux.detach(), n])
                    if ep == 1 and j in (0, 49, 199):
                        print(
                            kind,
                            j + 1,
                            ce.item(),
                            aux.item(),
                            torch.cuda.max_memory_allocated() / 2**20,
                            flush=True,
                        )
                sched.step()
                net.eval()
                with torch.no_grad():
                    out = torch.cat(
                        [net(old.batch(ii, False)[0])[0] for ii in val.split(128)]
                    )
                    truth = old.y[val]
                    cm = torch.bincount(
                        100 * truth + out.argmax(1), minlength=10000
                    ).reshape(100, 100)
                    top1 = cm.diag().sum().item() / 5000
                    top5 = (out.topk(5).indices == truth[:, None]).any(
                        1
                    ).sum().item() / 5000
                    f1 = (2 * cm.diag() / (cm.sum(0) + cm.sum(1))).mean().item()
                assert torch.isfinite(out).all() and torch.isfinite(sums).all()
                if top1 > best:
                    best = top1
                    torch.save(
                        dict(epoch=ep, model=net.state_dict(), cm=cm.cpu(), top1=best),
                        folder / (kind + ".pt"),
                    )
                line = [
                    ep,
                    *(sums / 450).tolist(),
                    top1,
                    top5,
                    f1,
                    round(time.time() - start, 2),
                    round(torch.cuda.max_memory_allocated() / 2**20, 1),
                ]
                writer.writerow(line)
                f.flush()
                print(kind, line, flush=True)
        (folder / (kind + ".done")).write_text(str(best))
    print("finished")
