"""Post hoc matched-update comparison. Replay epoch one, using the 20-epoch schedule."""
from train import *
from audit import verify
import sys

torch.set_num_threads(1)
directory = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('.')
write = '--record' in sys.argv
for seed in SEEDS:
    torch.manual_seed(seed)
    np.random.seed(seed)
    tx,ty = make_dataset(8000,5,'cross_serial')
    vx,vy = make_dataset(1000,5,'cross_serial')
    ex,ey = make_dataset(2000,10,'cross_serial')
    model = BracketLM(72,256,4,2,'alibi',0.1).to(DEVICE)
    init = digest(*model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4,weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,20)
    loss = train_epoch(model,tx,ty,opt)
    sched.step()
    val = test_scores(model,vx,vy)['token']
    result = dict(seed=seed, loss=loss,val=val,init=init,data=digest(tx,ty,vx,vy,ex,ey),
                  test=test_scores(model,ex,ey))
    print(result, flush=True)
    file = directory/f'early-{seed}.txt'
    if write:
        with file.open('x') as handle:
            json.dump(result,handle,indent=2)
            handle.write('\n')
    else:
        assert result == json.loads(file.read_text())
        ref = verify(directory/f'alibi-{seed}.json')
        assert (loss,val) == (ref['history'][0]['loss'],ref['history'][0]['val'])
        assert init == ref['initial_parameters_sha256'] and result['data'] == ref['data_sha256']
