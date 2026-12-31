"""Rescore selected pure RoPE checkpoints saved as plain numeric arrays."""
from train import BracketLM, digest, torch
from audit import reconstruct, verify, Path, np, SEEDS
import sys

torch.set_num_threads(1)
directory = Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
for seed in SEEDS:
    row = verify(directory/f'rope-{seed}.json')
    torch.manual_seed(seed)
    model = BracketLM(72,256,4,2,'rope',0.1).eval()
    assert digest(*model.parameters()) == row['initial_parameters_sha256']
    with np.load(directory/f'rope-{seed}.npz',allow_pickle=False) as arrays:
        model.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays}, strict=True)
    assert digest(*model.parameters()) == row['best_parameters_sha256']
    assert model.pos is None and model.poly_exp is None
    expected = 1.0 / (10000.0 ** (torch.arange(0,64,2).float()/64))
    for layer in model.blocks:
        assert torch.equal(layer.attn.rope.inv_freq,expected)
    _, x, _ = reconstruct(seed)
    with torch.no_grad():
        pred = torch.cat([model(t).argmax(-1)[:,10:20] for t in torch.from_numpy(x).split(256)])
    assert pred.numpy().astype('uint8').tobytes() == (directory/f'rope-{seed}.bin').read_bytes()
    print(seed, 'reproduced all predictions')
