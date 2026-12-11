import itertools
def paths(layout,source=None):
    src={};offset=0
    for l,order in enumerate(layout['seed']):
        for slot,e in enumerate(order):
            if source is not None and e not in source[l]:continue
            old=source[l][e] if source is not None else layout['resident'].index(l)*256+e
            new=offset+slot
            if old!=new:src[new]=old
        offset+=layout['cap'][l]
    assert len(set(src.values()))==len(src)
    untouched=src.copy()
    blocks=[]
    for start in sorted(src.keys()-set(src.values()))+list(src):
        if start not in src:continue
        chain=[start]
        while chain[-1] in src:chain.append(src.pop(chain[-1]))
        blocks.append(chain)
    # Check both dependency direction and disjoint ownership of parallel chains.
    seen=set();out=list(range(offset))
    for chain in blocks:
        assert seen.isdisjoint(chain)
        seen.update(chain); saved=out[chain[0]]
        for i,j in zip(chain,chain[1:]):out[i]=saved if j==chain[0] else out[j]
    assert all(out[i]==untouched.get(i,i) for i in range(offset))
    return len(blocks),list(itertools.accumulate((len(b) for b in blocks),initial=len(blocks)+1))+list(itertools.chain.from_iterable(blocks))
