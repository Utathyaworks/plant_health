import json, os, subprocess, sys
D='.'; os.makedirs(D+'/eval/out', exist_ok=True)
with open(D+'/eval/out/_selftest.jsonl','w') as f:
    for i,l in enumerate(open(D+'/items_v2.jsonl')):
        x=json.loads(l)
        f.write(json.dumps({'key':x['id']+'|photo','out':x['answer'] if i%2==0 else 'A','lp1':{x['answer']:-0.1},'finish':'stop','n_tok':1})+'\n')
        if x.get('named'): f.write(json.dumps({'key':x['id']+'|named','out':x['answer'],'lp1':None,'finish':'stop','n_tok':1})+'\n')
