import json,sys
from collections import Counter
a,b=(json.load(open(p)) for p in sys.argv[1:3])
k=lambda x:(x['m'],x['l'],tuple(x['lo'][:1]))
A={k(x):x for x in a};B={k(x):x for x in b}
print('misses',Counter((x['m'],x['r'],x['ca'],x['rc']) for x in a if not x['h']))
made={o:x for x in a for o in x['o']}
same=[x for x in a if not x['h'] and k(x) in B and B[k(x)]['d']==x['d'] and x['d']]
print('missed with the same key on both runners',len(same))
for x in same[:40]: print('  ',x['m'],x['l'],x['r'],x['ca'],x['rc'])
diff=[x for x in a if k(x) in B and B[k(x)]['d']!=x['d']]
print('different keys',len(diff),'; only in one',len(set(A)^set(B)))
n=0
for x in diff:
    y=B[k(x)]
    di=[p for p in set(x['i'])|set(y['i']) if x['i'].get(p)!=y['i'].get(p)]
    dk={id(z) for z in diff}
    env={q:(x['e'].get(q),y['e'].get(q)) for q in set(x['e'])|set(y['e']) if x['e'].get(q)!=y['e'].get(q)}
    args=[(p,q) for p,q in zip(x['c'],y['c']) if p!=q]
    roots=[p for p in di if p not in made or id(made[p]) not in dk]
    if env or args or roots or not di:
        n+=1
        if n<=25: print('ROOT',x['m'],x['l'],'hit' if x['h'] else 'miss','env',env,'args',args[:3],'inputs',[(p,made[p]['m']+' '+made[p]['l']+' '+made[p]['r'] if p in made else '-') for p in roots[:6]],len(di))
print('roots',n)
