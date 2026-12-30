"""Recompute both reference variants using bundled intermediate counts."""
import csv, io, json, hashlib, subprocess, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
work = root / "build"
work.mkdir(exist_ok=True)
os.chdir(work)
for d in ('analysis','tables','figures'):
    Path(d).mkdir(exist_ok=True)
rev='de1dab3'
hashes={}
def read(path):
    data=(root/'results/inputs'/(path+'.csv')).read_bytes()
    hashes[path]=hashlib.sha256(data).hexdigest()
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
def save(name,rows):
    with open(name+'.csv','w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def group(rows,*fields):
    g=defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in fields)].append(r)
    return g
def family(c):
    return 'clean' if c=='clean' else 'chain' if '_then_' in c else 'single'
def avg(rows,k):
    return float(np.mean([float(r[k]) for r in rows]))
def close(x,y):
    assert abs(float(x)-float(y))<1e-8,(x,y)
def pct(a,b):
    return 100*a/b if b else 'NA'
if not __debug__: raise RuntimeError('Run without -O')
counts='n benefit harm student_wrong teacher_correct_student_wrong both_wrong same_wrong_class'.split()
def sums(rows):
    return {k:sum(int(r[k]) for r in rows) for k in counts}
def summary(rows):
    z=sums(rows)
    return dict(**z,benefit_pct=pct(z['benefit'],z['n']),harm_pct=pct(z['harm'],z['n']),
                net_pp=pct(z['benefit']-z['harm'],z['n']),same_given_both_pct=pct(z['same_wrong_class'],z['both_wrong']))
events=[]; cal=[]; parts=[]; cor=[]; data={}
for variant in ['primary','sensitivity']:
    def get(name): return read(variant+'-results/'+name)
    acc=get('per_seed_accuracy')
    a={(r['seed'],r['condition']):r for r in acc}
    assert len(a)==len(acc)==75
    ev=get('rq3_events')
    units=group(ev,'seed','condition','student')
    assert len(units)==150 and len(ev)==2550
    for (seed,c,s),rows in units.items():
        by=group(rows,'stratum')
        z=sums(by['all',])
        assert z['n']==2000 and s in ['S_A','S_AR']
        for k,rs in by.items():
            assert len(rs)==len(group(rs,'value'))=={'class':10,'all':1}.get(k[0],2)
            assert sums(rs)==z
        for m,wrong in [(s,z['student_wrong']),('S0',z['student_wrong']+z['benefit']-z['harm'])]:
            close((2000-wrong)/20,a[seed,c][m])
        for r in rows:
            r['family']=family(c)
            assert int(r['same_wrong_class'])<=int(r['both_wrong'])
            assert int(r['both_wrong'])+int(r['teacher_correct_student_wrong'])==int(r['student_wrong'])
    for (f,s,t,v),rs in group(ev,'family','student','stratum','value').items():
        for key,rr in list(group(rs,'seed').items())+[(('all',),rs)]:
            events.append(dict(variant=variant,family=f,student=s,stratum=t,value=v,seed=key[0],**summary(rr)))
    ca=get('rq3_calibration')
    assert len(group(ca,'seed','condition','model'))==len(ca)==375
    for r in ca:
        r['family']=family(r['condition'])
        assert int(r['n'])==2000
        close(r['p_error_and_high_conf'],int(r['high_conf_error_count'])/2000)
        if int(r['high_conf_count']): close(r['p_error_given_high_conf'],int(r['high_conf_error_count'])/int(r['high_conf_count']))
    for (f,m),rs in group(ca,'family','model').items():
        n,h,e=[sum(int(r[k]) for r in rs) for k in ['n','high_conf_count','high_conf_error_count']]
        cal.append(dict(variant=variant,family=f,model=m,n=n,high=h,high_errors=e,
                        joint_pct=pct(e,n),conditional_pct=pct(e,h),
                        **{k:avg(rs,k) for k in ['nll','ece','mean_confidence','mean_entropy','mean_top2_margin']}))
    cc=get('condition_contrasts')
    lookup={r['condition']:r for r in cc}
    assert len(lookup)==len(cc)==25
    for c,r in lookup.items():
        r['family']=family(c)
        ss=[a[i,c] for i in ['42','2026','4220']]
        close(avg(ss,'delta_t'),r['delta_t_pp'])
        close(avg(ss,'delta_s'),r['delta_s_mean_pp'])
    orders=get('rq2_order_effects')
    assert len(orders)==len(group(orders,'pair','level'))==6
    for r in orders:
        x,y=r['pair'].split('+')
        l='_l'+r['level']
        for col,out in [('delta_t_pp','teacher_order_effect_pp'),('delta_s_mean_pp','delta_s_order_mean_pp')]:
            close(float(lookup[x+'_then_'+y+l][col])-float(lookup[y+'_then_'+x+l][col]),r[out])
    for r in get('rpr'):
        allowed=set()
        for o in orders:
            if o['common_eligible']=='True':
                x,y=o['pair'].split('+')
                allowed.update(t+'_l'+o['level'] for t in (x,y,x+'_then_'+y,y+'_then_'+x))
        rr=[v for v in cc if v['family']==r['family'].removeprefix('common_') and v['eligible']=='True'
            and (not r['family'].startswith('common_') or v['condition'] in allowed)]
        assert len(rr)==int(r['eligible']) and sum(v['preservation']=='preserved' for v in rr)==int(r['preserved'])
    data[variant]=(cc,ev,orders)
    for f in ['single','chain','both']:
        rs=[r for r in cc if r['family']!='clean' and f in ['both',r['family']]]
        assert len(rs)==(24 if f=='both' else 12)
        for omit in [None]+rs:
            xy=np.array([[float(r[k]) for r in rs if r!=omit] for k in ['delta_t_pp','delta_s_mean_pp']])
            ranks=np.array([[(v<t).sum()+0.5*(v==t).sum() for t in v] for v in xy])
            cor.append(dict(variant=variant,family=f,omitted=omit['condition'] if omit else 'none',
                           n=xy.shape[1],pearson=np.corrcoef(xy)[0,1],spearman=np.corrcoef(ranks)[0,1]))
cc,ev,orders=data['primary']
alt=data['sensitivity'][1]
keys=['seed','condition','student','stratum','value']
assert list(group(ev,*keys))==list(group(alt,*keys))
changes=[{**{k:r[k] for k in keys},'changed':','.join(k for k in r if r[k]!=s[k])} for r,s in zip(ev,alt) if r!=s]
assert len(changes)==60 and all(r['stratum']!='all' or not {'n','benefit','harm','net_pp'}.intersection(r['changed'].split(',')) for r in changes)
main=read('direction-addendum/results/family_contrasts')
for r in main:
    fam,metric=r['family'],r['metric']
    rr=[v for v in events if v['variant']==r['variant'] and v['family']==fam and v['seed']=='all' and v['stratum']=='all']
    net={v['student']:v['net_pp'] for v in rr}
    if metric!='delta_t':
        close(dict(g_a=net['S_A'],g_ar=net['S_AR'],delta_s=net['S_AR']-net['S_A'])[metric],r['mean_pp'])
for name,rows in [('events',events),('calibration',cal),('correlation',cor),('sensitivity',changes),('conditions',cc),('order_effects',orders),('family',main)]:
    save('analysis/'+name,rows)
Path('validation.json').write_text(json.dumps(dict(commit=rev,python=sys.version,numpy=np.__version__,inputs=hashes,
    status='PASS B1/B2',variants=2,per_variant=dict(unique_overall=150,events=2550,calibration=375,corruptions=24,order_pairs=6),
    changed_strata=len(changes),checks='Integer partitions, accuracy identities, order contrasts, RPR counts, family net differences, calibration rates. See scripts/analyze.py.'),indent=2))
