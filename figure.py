"""Write the opening-versus-closing agreement plot using saved model decisions."""
from audit import Path, np, SEEDS, reconstruct
import sys

src = Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
counts = np.zeros((10,10),dtype=int)
for seed in SEEDS:
    _, _, y = reconstruct(seed)
    p = np.fromfile(src / f'rope-{seed}.bin', np.uint8).reshape(2000,10)
    counts += (p[:,:,None] == y[:,None,:]).sum(axis=0)
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="950" height="674" viewBox="0 0 950 674">',
       '<rect width="100%" height="100%" rx="10" fill="#f9faf7"/>',
       '<g font-family="Arial, sans-serif" fill="#132b40">']
def label(x,y,s,size=16,weight=400,color='#132b40',anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')
label(30,41,'Which opening does pure RoPE predict a close for?',29,700)
label(30,70,'Test depth 10   /   6,000 strings across 3 seeds   /   Cells show percent agreement',17)
label(145,112,'Opening position',17,700)
label(29,150,'Close',16,700)
for j in range(10):
    label(181+76*j,149,j+1,16,700,anchor='middle')
for i in range(10):
    label(52,189+i*44,i+1,16,700,anchor='middle')
    for j in range(10):
        a = counts[i,j]/6000
        rgb = tuple(round(c*(1-a)+d*a) for c,d in zip((232,241,238),(0,81,82)))
        stroke = '#d47023' if i==j else 'none'
        x,y = 145+76*j,163+i*44
        svg.append(f'<rect x="{x}" y="{y}" width="72" height="39" rx="4" fill="rgb{rgb}" stroke="{stroke}" stroke-width="3"/>')
        label(x+36,y+26,f'{a*100:.1f}',16,700 if i==j or a>.8 else 400,
              '#ffffff' if a>.58 else '#102e38','middle')
svg.append('<rect x="32" y="626" width="21" height="14" fill="none" stroke="#d47023" stroke-width="3"/>')
label(64,639,'Correct opening',16,700)
label(239,639,'Darker cells mean higher agreement. Repeated bracket types can match twice.',16)
svg.append('</g></svg>')
Path('alignment.svg').write_text('\n'.join(svg)+'\n')
