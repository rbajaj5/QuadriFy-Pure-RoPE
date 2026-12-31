"""Re-score all selected model states saved as numeric arrays. No training."""
from train import BracketLM, digest, torch
from audit import reconstruct, verify, Path, np, SEEDS
import sys

torch.set_num_threads(1)
directory = Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
for file in sorted(directory.glob('*.json')):
    row = verify(file)
    seed, scheme = row['seed'], row['scheme']
    torch.manual_seed(seed)
    model = BracketLM(72,256,4,2,scheme,0.1).eval()
    assert digest(*model.parameters()) == row['initial_parameters_sha256']
    with np.load(file.with_suffix('.npz'),allow_pickle=False) as arrays:
        model.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays}, strict=True)
    assert digest(*model.parameters()) == row['best_parameters_sha256']
    assert (model.pos is not None) == (scheme=='rope_abs')
    assert model.poly_exp == (1 if scheme == 'alibi' else None)
    expected = 1.0 / (10000.0 ** (torch.arange(0,64,2).float()/64))
    for layer in model.blocks:
        rotary = layer.attn.rope
        if scheme == 'alibi':
            assert rotary is None
        else:
            assert torch.equal(rotary.inv_freq,expected)
    _, x, _ = reconstruct(seed)
    with torch.no_grad():
        pred = torch.cat([model(t).argmax(-1)[:,10:20] for t in torch.from_numpy(x).split(256)])
    assert pred.numpy().astype('uint8').tobytes() == file.with_suffix('.bin').read_bytes()
    print(file.stem, 'reproduced all predictions', flush=True)
