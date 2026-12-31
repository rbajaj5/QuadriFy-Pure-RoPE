from model import *

def check_protocol():
    # Rebuild the paired models from identical seeds. Fixed RoPE angles are buffers.
    def build(tag):
        torch.manual_seed(42)
        return BracketLM(VOCAB_SIZE, WIDTH, N_HEADS, N_LAYERS, tag, DROPOUT)
    al, ro, hy = map(build, ('alibi', 'rope', 'rope_abs'))
    assert al.pos is ro.pos is None and hy.pos.weight.shape == (512,WIDTH)
    assert all(b.attn.rope is not None for b in ro.blocks)
    assert all(b.attn.rope is not None for b in hy.blocks)
    assert al.poly_exp == 1 and ro.poly_exp is hy.poly_exp is None
    assert al.nparams() == ro.nparams() == 1614848
    assert hy.nparams() - ro.nparams() == 512 * WIDTH
    pa, pr = dict(al.named_parameters()), dict(ro.named_parameters())
    assert pa.keys() == pr.keys() and all(torch.equal(pa[n],pr[n]) for n in pa)
    print('Same initial trainable weights in ALiBi and pure RoPE:', al.nparams())
    print('Extra parameters in the original hybrid:', hy.nparams() - ro.nparams())
    np.random.seed(42)
    for pattern in ('cross_serial', 'nested', 'sequential'):
        for depth in (5,10):
            x,y = make_dataset(8,depth,pattern)
            target = y.ne(-100)
            assert x.shape == y.shape == (8, 2*depth+1)
            assert (target.sum(1)==depth).all()
            assert torch.equal(x[:,1:][target[:,:-1]],y[target])
            positions = target[0].nonzero().flatten().tolist()
            if pattern == 'sequential':
                assert positions == list(range(1,2*depth,2))
                src = x[:,1::2]
            else:
                assert positions == list(range(depth,2*depth))
                src = x[:,1:depth+1]
                if pattern == 'nested':
                    src = src.flip(1)
            assert torch.equal(y[target].reshape(8,depth),src+V_BRACKETS)
    # A causally masked loss can reach only the current position and its prefix.
    x,y = make_dataset(8,5,'cross_serial')
    hy.eval()
    F.cross_entropy(hy(x).view(-1,VOCAB_SIZE), y.reshape(-1), ignore_index=-100).backward()
    rows = hy.pos.weight.grad.abs().sum(-1).nonzero().flatten().tolist()
    assert rows == list(range(10))
    print('Trainable table rows with a loss gradient at depth 5:', rows)
    x,y = make_dataset(8,10,'cross_serial')
    queries = y[0].ne(-100).nonzero().flatten().tolist()
    assert queries == list(range(10,20))
    print('Scored query rows at depth 10:', queries)
    assert set(rows).isdisjoint(queries)
    for model in (al,ro,hy):
        model.eval()
        with torch.no_grad():
            changed = x.clone()
            changed[:,11:] = (changed[:,11:]+7) % VOCAB_SIZE
            torch.testing.assert_close(model(x)[:,:11],model(changed)[:,:11],rtol=0,atol=0)
    print('Order, masking, causal prefix and alignment checks passed.')

check_protocol()
