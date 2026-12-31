"""Cross-serial v1 retraining, with validation-only checkpoint selection."""
from model import *
import argparse, hashlib, platform


def digest(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

#  TRAINING LOOP

def train_epoch(model, tx, ty, opt):
    model.train()
    idx = torch.randperm(tx.shape[0])
    tot, nb = 0.0, 0
    for i in range(0, len(idx), BATCH_SIZE):
        b = idx[i : i + BATCH_SIZE]
        x, y = tx[b].to(DEVICE), ty[b].to(DEVICE)
        loss = F.cross_entropy(model(x).view(-1, VOCAB_SIZE), y.view(-1),
                               ignore_index=-100)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); tot += loss.item(); nb += 1
    return tot / max(nb, 1)

@torch.no_grad()
def test_scores(model, x, y, save=None):
    model.eval()
    hits=[]
    preds=[]
    for i in range(0, len(x), 256):
        bx = x[i:i+256].to(DEVICE)
        by = y[i:i+256].to(DEVICE)
        mask = by.ne(-100)
        pred = model(bx).argmax(-1)
        if save:
            preds.append(pred[mask].view(len(by),-1).cpu())
        hits.append(pred.eq(by)[mask].view(len(by),-1).cpu())
    ok = torch.cat(hits)
    if save:
        save.write_bytes(torch.cat(preds).numpy().astype("uint8").tobytes())
    return dict(token=ok.sum().item()/ok.numel(),
                teacher_forced_all=ok.all(1).sum().item()/len(x),
                by_close=(ok.double().mean(0)).tolist())

def fit(pt, seed, out, pattern="cross_serial", width=WIDTH, verbose=True):
    assert pt in {"rope","alibi","rope_abs","abs","nope"}
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    tx,ty = make_dataset(N_TRAIN, TRAIN_DEPTH, pattern)
    vx,vy = make_dataset(N_VAL, TRAIN_DEPTH, pattern)
    ex,ey = make_dataset(N_TEST, TEST_DEPTH, pattern)
    model = BracketLM(VOCAB_SIZE, width, N_HEADS, N_LAYERS, pt, DROPOUT).to(DEVICE)
    init = digest(*model.parameters())
    data = digest(tx,ty,vx,vy,ex,ey)
    history = []
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, N_EPOCHS)
    best = -1.
    tic = time.monotonic()
    for epoch in range(1,N_EPOCHS+1):
        loss = train_epoch(model,tx,ty,opt)
        sched.step()
        va = test_scores(model,vx,vy)["token"]
        history.append(dict(epoch=epoch,loss=loss,val=va))
        if va > best:
            best, best_epoch = va, epoch
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if verbose:
            print(f"{pt} {seed} epoch {epoch:2d}  loss {loss:.4f}  val {va:.4f}  elapsed {time.monotonic()-tic:.1f}s",flush=True)
        if va == 1.0 and not os.environ.get("FULL_TRAJECTORY"):
            break  # No future checkpoint can strictly improve on a perfect score.
    last_scores = test_scores(model,ex,ey) if epoch == N_EPOCHS else None
    model.load_state_dict(state)
    if os.environ.get("CHECKPOINTS"):
        torch.save(state,Path(os.environ["CHECKPOINTS"]) / f"{pt}-{seed}.pt")
    return dict(scheme=pt,seed=seed,width=width,pattern=pattern,n_params=model.nparams(),
                best_epoch=best_epoch, best_val=best, test=test_scores(model,ex,ey,out / f"{pt}-{seed}.bin"),
                history=history,initial_parameters_sha256=init,data_sha256=data,
                best_parameters_sha256=digest(*model.parameters()),python=platform.python_version(),
                final_test=last_scores,torch_version=str(torch.__version__),
                numpy_version=np.__version__,device=DEVICE,threads=torch.get_num_threads())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["rope", "alibi", "rope_abs", "quadrify"])
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--out", type=Path, default=Path("rerun"))
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    report = args.out / f"{args.method}-{args.seed}.json"
    if report.exists() or report.with_suffix(".bin").exists():
        raise FileExistsError(report)
    run = fit(args.method,args.seed,args.out)
    with report.open("x") as f:
        json.dump(run,f,indent=2)
        f.write("\n")
    print(report,run["test"])
