"""Exploratory agreement diagnostic on the first five outputs at depth ten."""
import sys
from audit import reconstruct, verify, np, SEEDS, Path

directory = Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
total = np.zeros(5, dtype=int)
alignment = np.zeros((10,10), dtype=int)
for seed in SEEDS:
    path = directory/f'rope-{seed}.json'
    verify(path)
    _, _, y = reconstruct(seed)
    pred = np.fromfile(path.with_suffix('.bin'),np.uint8).reshape(2000,10)
    alignment += (pred[:,:,None] == y[:,None,:]).sum(0)
    first = pred[:,:5]
    proper, shifted = y[:,:5], y[:,5:]
    differs = proper != shifted
    counts = np.array([(first == proper).sum(), (first == shifted).sum(),
                       differs.sum(), ((first == shifted) & differs).sum(),
                       ((first == proper) & differs).sum()])
    total += counts
    print(seed, 'target, shifted, disagree, shifted-only, target-only:', *counts)
print('Total:', *total)
print('Agreement with each opening type after conversion to a close (denominator 6000)')
print(alignment)
assert np.array_equal(np.argmax(alignment[:5],axis=1),np.arange(5,10))
