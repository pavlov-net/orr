# Reduces Bazel's JSON execution log to one line for each step.
import json,sys
d=json.JSONDecoder(); buf=''; out=[]
f=open(sys.argv[1]); 
def objs():
    depth=0; cur=[]
    for line in f:
        cur.append(line)
        # objects are pretty-printed: one ends at a line that starts with '}'
        if line.startswith('}'):
            rest=line[1:]
            yield json.loads(''.join(cur[:-1])+'}')
            cur=[rest] if rest.strip() else []
for o in objs():
    out.append(dict(l=o.get('targetLabel',''),m=o.get('mnemonic',''),h=o.get('cacheHit',False),r=o.get('runner',''),
      d=o.get('digest',{}).get('hash',''),c=o.get('commandArgs',[]),
      e={v['name']:v.get('value','') for v in o.get('environmentVariables',[])},
      p=[(q['name'],q.get('value','')) for q in o.get('platform',{}).get('properties',[])],
      i={x['path']:x.get('digest',{}).get('hash','') or x.get('symlinkTargetPath','') for x in o.get('inputs',[])},
      o={x['path']:x.get('digest',{}).get('hash','') for x in o.get('actualOutputs',[])},
      lo=o.get('listedOutputs',[]),rc=o.get('remoteCacheable'),ca=o.get('cacheable')))
json.dump(out,open(sys.argv[2],'w'))
print(len(out),'steps',sum(not x['h'] for x in out),'not from the cache')
